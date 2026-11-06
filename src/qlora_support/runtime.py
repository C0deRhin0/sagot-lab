"""Explicit local backends; no model download or remote API fallback."""

import json
import os
import time
import urllib.request
from pathlib import Path
from .core import digest, load_jsonl, messages, retrieve, trusted_documents
from .structure import build_index, evidence, lexical_rank
from .stair import LearnedRetriever
from .baseline import FrozenPrompt, original_retrieve
from .lexical import bm25


def offline():
    for key, value in {
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "WANDB_DISABLED": "true",
        "DO_NOT_TRACK": "1",
    }.items():
        os.environ[key] = value


class Engine:
    def __init__(self, config):
        self.config = config
        self.bundle = Path(config["bundle"])
        self.docs = trusted_documents(load_jsonl(self.bundle / "knowledge.jsonl"))
        self.policy = json.loads((self.bundle / "policy.json").read_text())["instructions"]
        self.loaded = None
        self.loaded_identity = None
        self.index = build_index(self.docs)
        self.stair = None
        self.frozen_prompt = (
            FrozenPrompt(config["prompt"])
            if config.get("prompt", {}).get("backend") == "frozen_python"
            else None
        )

    def generate(self, query, mode, history=None, *, oracle_document_ids=None):
        if mode not in "ABCDEF" or len(mode) != 1:
            raise ValueError("Mode must be A, B, C, D, E, or F")
        if not isinstance(query, str) or not query.strip() or len(query) > 12000:
            raise ValueError("Query must contain 1–12000 characters")
        history = history or []
        if not isinstance(history, list) or len(history) > 8:
            raise ValueError("At most eight prior conversation messages are accepted")
        if any(
            not isinstance(m, dict)
            or m.get("role") not in ("user", "assistant")
            or not isinstance(m.get("content"), str)
            or len(m["content"]) > 6000
            for m in history
        ):
            raise ValueError("Invalid conversation history")
        retrieval_query = "\n".join(
            [m["content"] for m in history[-4:] if m["role"] == "user"] + [query]
        )
        start = time.perf_counter()
        retrieval_start = time.perf_counter()
        sources = []
        retriever = "none"
        if oracle_document_ids is not None:
            if mode not in "BD":
                raise ValueError("Oracle evidence is an evaluation-only B/D control")
            lookup = {d["document_id"]: d for d in self.docs}
            if not set(oracle_document_ids) <= lookup.keys():
                raise ValueError("Unknown oracle document")
            sources = [lookup[doc_id] for doc_id in oracle_document_ids]
            retriever = "oracle_evidence_control"
        elif mode in "BD":
            original = self.config.get("baseline_retrieval", {"backend": "fixture_lexical"})
            retriever = original["backend"]
            if retriever == "frozen_original":
                sources = original_retrieve(retrieval_query, original, self.docs)
            elif retriever == "bm25":
                sources = bm25(retrieval_query, self.docs, self.config.get("top_k", 3))
            elif retriever == "fixture_lexical":
                sources = retrieve(retrieval_query, self.docs, self.config.get("top_k", 3))
            else:
                raise ValueError("Unknown baseline retrieval backend")
        if mode in "EF":
            settings = self.config.get("structured_retrieval", {})
            retriever = settings.get("backend")
            if retriever == "toc_lexical":
                ranked = lexical_rank(retrieval_query, self.index)
            elif retriever == "toc_hybrid":
                # Route by the reviewed FAQ concern, then retrieve the explicit
                # Source response address from the versioned ToC.
                routed = retrieve(retrieval_query, self.docs, self.config.get("top_k", 3))
                ranked = [
                    (item["retrieval_score"], node)
                    for item in routed
                    for node in self.index["nodes"]
                    if node["document_id"] == item["document_id"]
                    and node["is_leaf"]
                    and node["title"] == "Source response"
                    and node["text"].strip()
                ]
            elif retriever == "stair":
                # Avoid retaining the answer model while running the retriever.
                self.loaded = None
                if self.stair is None:
                    self.stair = LearnedRetriever(settings, self.index)
                ranked = self.stair.rank(retrieval_query)
            else:
                raise ValueError(
                    "Configure structured_retrieval as toc_lexical, toc_hybrid, or stair"
                )
            sources = evidence(
                ranked,
                self.config.get("top_k", 3),
                settings.get("max_evidence_chars", 12000),
                settings.get("evidence_format", "section_text_v1"),
            )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
        chat = (
            self.frozen_prompt.messages(query, sources)
            if self.frozen_prompt
            else messages(query, self.policy, sources)
        )
        chat = [chat[0], *history, chat[1]]
        backend = self.config["base" if mode in "ABE" else "finetuned"]
        kind = backend["backend"]
        finish_reason, generated_tokens, model_identity = None, None, None
        if kind == "mock":
            answer = "[SYNTHETIC PLUMBING TEST — NO MODEL] " + (
                f"[{sources[0].get('source_id', sources[0]['document_id'])}] {sources[0]['text']}"
                if sources
                else "Insufficient evidence. Please clarify your request."
            )
        elif kind == "ollama_generate":
            if not backend.get("model"):
                raise ValueError("Set the verified baseline Ollama model")
            payload = {
                "model": backend["model"],
                "system": chat[0]["content"],
                "prompt": "\n".join(f"{m['role']}: {m['content']}" for m in chat[1:])
                if history
                else chat[-1]["content"],
                "stream": False,
                "options": backend["options"],
            }
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/generate",
                json.dumps(payload).encode(),
                {"Content-Type": "application/json"},
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=180) as response:
                data = json.load(response)
                answer = data["response"]
                finish_reason = data.get("done_reason")
                generated_tokens = data.get("eval_count")
        elif kind == "ollama":
            if not backend.get("model"):
                raise ValueError("Set the verified baseline Ollama model in local config")
            body = json.dumps(
                {
                    "model": backend["model"],
                    "messages": chat,
                    "stream": False,
                    "options": {
                        "temperature": self.config["temperature"],
                        "top_p": self.config["top_p"],
                        "seed": self.config["seed"],
                        "num_predict": self.config["max_tokens"],
                    },
                }
            ).encode()
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat", body, {"Content-Type": "application/json"}
            )
            # Ignore environment proxy settings to keep requests on loopback.
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=180) as response:
                data = json.load(response)
                answer = data["message"]["content"]
                finish_reason = data.get("done_reason")
                generated_tokens = data.get("eval_count")
        elif kind == "mlx":
            model_path = Path(backend.get("model") or "__unconfigured__")
            adapter_value = backend.get("adapter")
            adapter_path = Path(adapter_value) if adapter_value else None
            if not model_path.is_dir():
                raise ValueError("A verified local MLX model is required")
            if mode in "CDF" and (
                adapter_path is None or not (adapter_path / "adapters.safetensors").is_file()
            ):
                raise ValueError("A verified trained MLX adapter is required for adapted modes")
            offline()
            import mlx.core as mx
            from mlx_lm import stream_generate
            from mlx_lm.sample_utils import make_sampler, make_logits_processors

            model, tokenizer = self.load_mlx(model_path, adapter_path)
            model_identity = self.loaded_identity
            prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            mx.random.seed(self.config["seed"])
            chunks = stream_generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=self.config["max_tokens"],
                sampler=make_sampler(
                    temp=self.config["temperature"],
                    top_p=self.config["top_p"],
                    top_k=self.config.get("sampling_top_k", 0),
                    min_p=self.config.get("min_p", 0.0),
                ),
                logits_processors=make_logits_processors(
                    repetition_penalty=self.config.get("repetition_penalty"),
                    repetition_context_size=self.config.get("repetition_context_size", 64),
                ),
            )
            parts = []
            for chunk in chunks:
                parts.append(chunk.text)
                finish_reason = chunk.finish_reason
                generated_tokens = chunk.generation_tokens
            answer = "".join(parts)
        else:
            raise ValueError("Unknown backend")
        return {
            "mode": mode,
            "response_text": answer,
            "raw_response_text": answer,
            "response_strategy": "model_generated",
            "finish_reason": finish_reason,
            "generated_tokens": generated_tokens,
            "truncated": finish_reason == "length",
            "model_identity": model_identity,
            "latency_ms": (time.perf_counter() - start) * 1000,
            "retrieved_source_ids": [d["document_id"] for d in sources],
            "retrieved_leaf_ids": [d["node_id"] for d in sources if "node_id" in d],
            "retriever": retriever,
            "prompt_variant": "frozen_original" if self.frozen_prompt else "support_scaffold",
            "prompt_sha256": self.frozen_prompt.sha256 if self.frozen_prompt else None,
            "corpus_sha256": self.index["corpus_sha256"],
            "retrieval_latency_ms": retrieval_ms,
            "sources": sources,
            "synthetic": kind == "mock",
            "escalation_decision": None,
            "warning": "Policy/security behavior requires evaluation; escalation is unscored.",
        }

    def load_mlx(self, model_path, adapter_path):
        """A cached baseline must never stand in for an adapted model (or vice versa)."""
        from mlx_lm import load

        identity = (
            str(model_path.resolve()),
            str(adapter_path.resolve()) if adapter_path else None,
            digest(adapter_path / "adapters.safetensors") if adapter_path else None,
        )
        if self.loaded is None or self.loaded_identity != identity:
            self.loaded = None
            self.loaded_identity = None
            self.loaded = load(
                str(model_path),
                adapter_path=str(adapter_path) if adapter_path else None,
                tokenizer_config={"trust_remote_code": False},
            )
            self.loaded_identity = identity
        return self.loaded
