"""Local STAIR adaptation: ToC-conditioned training and exact valid-leaf ranking.

Exhaustive conditional sequence scoring substitutes for constrained beam search.
It reuses a single cached ToC forward pass for every valid address, so it is
appropriate for a small reviewed address space without silently shortening the
table of contents.  It is not a reproduction of the paper's constrained decoder.
"""

import json
from pathlib import Path
from .core import digest, dump_json, dump_jsonl, load_jsonl, scan
from .structure import build_index, leaves, label, retrieval_label, retrieval_messages, leaf_codes


def export_training(bundle, pairs_path, output, prompt_format="json_v1"):
    bundle, output = Path(bundle), Path(output)
    if output.exists():
        raise ValueError("Retriever dataset output exists")
    docs = load_jsonl(bundle / "knowledge.jsonl")
    index = build_index(docs)
    lookup = {n["node_id"]: n for n in leaves(index)}
    pairs = load_jsonl(pairs_path)
    split_rows = {s: [] for s in ("train", "valid", "test")}
    seen_ids, groups, seen_queries = set(), {}, {}
    benchmark = load_jsonl(bundle / "benchmark.jsonl")
    from .data import similar

    for row in pairs:
        if (
            row.get("reviewed") is not True
            or row.get("corpus_sha256") != index["corpus_sha256"]
            or row.get("split") not in split_rows
            or row.get("leaf_id") not in lookup
            or not row.get("pair_id")
            or not row.get("group_id")
            or not row.get("query")
        ):
            raise ValueError(
                "Reviewed pairs need current corpus hash, split, group, query and valid leaf address"
            )
        if scan(row["query"]):
            raise ValueError("Retriever queries contain sensitive-pattern findings")
        if row["pair_id"] in seen_ids:
            raise ValueError("Duplicate retrieval pair ID")
        seen_ids.add(row["pair_id"])
        if groups.setdefault(row["group_id"], row["split"]) != row["split"]:
            raise ValueError("Retrieval group crosses splits")
        for query, split in seen_queries.items():
            if similar(query, row["query"]) and split != row["split"]:
                raise ValueError("Retrieval query near-duplicate crosses splits")
        if any(similar(row["query"], case["customer_query"]) for case in benchmark):
            raise ValueError("Retrieval supervision overlaps final benchmark")
        seen_queries[row["query"]] = row["split"]
        split_rows[row["split"]].append(
            {
                "messages": retrieval_messages(row["query"], index, prompt_format)
                + [{"role": "assistant", "content":
                    retrieval_label(lookup[row["leaf_id"]], index, prompt_format)}]
            }
        )
    if not all(split_rows.values()):
        raise ValueError("Nonempty train/valid/test retrieval splits required")
    output.mkdir(parents=True)
    for split, rows in split_rows.items():
        dump_jsonl(output / f"{split}.jsonl", rows)
    dump_json(
        output / "retriever_manifest.json",
        {
            "method": "stair_local_adaptation",
            "prompt_format": prompt_format,
            "corpus_sha256": index["corpus_sha256"],
            "pairs_sha256": digest(pairs_path),
            "benchmark_sha256": digest(bundle / "benchmark.jsonl"),
            "counts": {s: len(rows) for s, rows in split_rows.items()},
            "split_hashes": {s + ".jsonl": digest(output / (s + ".jsonl")) for s in split_rows},
        },
    )
    dump_json(output / "structure.json", index)
    return {s: len(rows) for s, rows in split_rows.items()}


class LearnedRetriever:
    def __init__(self, config, index):
        self.config, self.index = config, index
        self.loaded = None
        adapter = Path(config.get("adapter") or "__unset__")
        model = Path(config.get("model") or "__unset__")
        if not model.is_dir() or not (adapter / "adapters.safetensors").is_file():
            raise ValueError(
                "STAIR requires a local retriever model and separately trained adapter"
            )
        manifest = json.loads((adapter / "retriever_manifest.json").read_text())
        self.format_version = manifest.get("prompt_format", "json_v1")
        if manifest["corpus_sha256"] != index["corpus_sha256"]:
            raise ValueError(
                "Stale retriever adapter: corpus changed; retrain/revalidate retrieval"
            )
        self.candidates = leaves(index)
        if not self.candidates or len(self.candidates) > config.get("max_leaves", 128):
            raise ValueError(
                "Address space exceeds exhaustive scorer limit; review corpus partitioning"
            )

    def rank(self, query):
        from .runtime import offline

        offline()
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import BatchKVCache, make_prompt_cache

        if self.loaded is None:
            self.loaded = load(
                self.config["model"],
                adapter_path=self.config["adapter"],
                tokenizer_config={"trust_remote_code": False},
            )
        model, tokenizer = self.loaded
        chat = retrieval_messages(query, self.index, self.format_version)
        prefix = tokenizer.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        if len(prefix) >= self.config.get("max_input_tokens", 2048):
            raise ValueError("Full ToC + query exceeds token budget; no silent truncation")

        if self.format_version in ("leaf_code_v1", "leaf_code_outline_v1"):
            # Direct classification over finite ToC addresses. The answer token
            # carries the section decision; repeated title/EOS tokens cannot
            # dominate either the objective or the inference ranking.
            codes = leaf_codes(self.index)
            encoded = [
                tokenizer.encode(codes[n["node_id"]], add_special_tokens=False)
                for n in self.candidates
            ]
            if any(len(ids) != 1 for ids in encoded) or len({ids[0] for ids in encoded}) != len(
                encoded
            ):
                raise ValueError("Leaf codes must be unique single tokens for this tokenizer")
            logits = model(mx.array([prefix]))[0, -1, :].astype(mx.float32)
            values = logits[mx.array([ids[0] for ids in encoded])]
            values = values - mx.logsumexp(values)
            ranked = [(float(score), node) for score, node in zip(values.tolist(), self.candidates)]
            self.loaded = None
            mx.clear_cache()
            return sorted(ranked, key=lambda pair: (-pair[0], pair[1]["node_id"]))

        # The prompt is identical for every candidate.  Build its KV cache once,
        # then reset only the cache offsets while scoring each short address.  The
        # next candidate overwrites the suffix after the shared prefix.  This
        # preserves the exact finite-address likelihood while avoiding one full
        # ToC forward pass per leaf.
        cache = make_prompt_cache(model)
        prefix_logits = model(mx.array([prefix]), cache=cache)[:, -1:, :].astype(mx.float32)
        mx.eval(prefix_logits, [c.state for c in cache])
        prefix_tokens = len(prefix)
        ranked = []
        by_length = {}
        for node in self.candidates:
            completion = tokenizer.encode(label(node), add_special_tokens=False)
            eos = tokenizer.eos_token_id
            if eos is not None:
                completion.append(eos)
            if prefix_tokens + len(completion) > self.config.get("max_input_tokens", 2048):
                raise ValueError(
                    "Full ToC + query + address exceeds token budget; no silent truncation"
                )
            by_length.setdefault(len(completion), []).append((node, completion))

        # Address strings of equal token length can share a small batch.  The
        # cache is repeated after the common prefix; it is never padded or used
        # as evidence, so every score still conditions on the complete ToC.
        batch_size = self.config.get("candidate_batch_size", 4)
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("candidate_batch_size must be a positive integer")
        for entries in by_length.values():
            for start in range(0, len(entries), batch_size):
                batch = entries[start : start + batch_size]
                size = len(batch)
                batch_cache = []
                for layer_cache in cache:
                    keys, values = layer_cache.state
                    repeated = BatchKVCache([0] * size)
                    repeated.state = (
                        mx.repeat(keys, size, axis=0),
                        mx.repeat(values, size, axis=0),
                        mx.array([prefix_tokens] * size),
                        mx.array([0] * size),
                    )
                    batch_cache.append(repeated)
                # Sequence log-probability over the finite address set, including EOS.
                # No title text is executed and arbitrary model outputs are never accepted.
                completions = [completion for _, completion in batch]
                logits = mx.repeat(prefix_logits[:, -1:, :], size, axis=0)
                if len(completions[0]) > 1:
                    suffix_logits = model(
                        mx.array([completion[:-1] for completion in completions]),
                        cache=batch_cache,
                    ).astype(mx.float32)
                    logits = mx.concatenate([logits, suffix_logits], axis=1)
                log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                targets = mx.array(completions)[:, :, None]
                scores = mx.take_along_axis(log_probs, targets, axis=-1).sum(axis=(1, 2))
                ranked.extend(
                    (float(score), node) for score, (node, _) in zip(scores.tolist(), batch)
                )
                del batch_cache, logits, log_probs, targets, scores
        del prefix_logits, cache
        mx.clear_cache()
        self.loaded = None  # Release the retriever before loading the answer generator.
        return sorted(ranked, key=lambda pair: (-pair[0], pair[1]["node_id"]))
