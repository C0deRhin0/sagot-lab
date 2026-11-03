# STAIR research and local implementation

## Verified paper findings

Kumar et al.'s **STAIR (STructure Aware Information Retriever)** trains a corpus-specific generative retriever using a query and complete table of contents to predict a leaf section. It is more than heading-aware chunking. The answer generator remains a separate component. SearchTome contains 18 books across six domains. The paper reports Recall@1 of 82.6% versus DSI's 76.9%; its hallucination definition concerns invalid/non-leaf retrieval identifiers, not false chatbot answers. The reported setup uses Mistral-7B-Instruct-v0.2 with LoRA, rank 16, and up to 14k input tokens. [Primary paper, sections 3–6](https://arxiv.org/html/2609.03874v1).

The paper links [an anonymous code/data repository](https://anonymous.4open.science/r/s_331/README.md). Access failed during this review (the direct API returned HTTP 403). No upstream code, dataset license or checkpoint was verified or imported. This is an independently implemented local adaptation; no paper result is a result of this project.

## Project implementation choices

Two separate learned components have different purposes:

- The support QLoRA adapter learns response behavior from approved conversations/policy.
- The STAIR retriever adapter learns query-to-section addressing from approved corpus-specific pairs. It may encode corpus knowledge, so it needs private artifact controls, versioning and retraining when source content changes.

`structure.py` creates versioned addresses, parent links, heading paths and section bodies from Markdown ATX headings. Fenced code does not create false headings. Plain text is a single content leaf. Prose under an internal heading becomes an explicit Introduction leaf; duplicate titles remain distinct through their addresses. Addresses are deterministic within a frozen snapshot, not guaranteed stable after editing/reordering. The corpus hash includes metadata and text, so old adapters cannot silently resolve against a changed index.

`toc_lexical` ranks addressed sections by title/body term overlap. It is a structural control that runs without weights. It is not learned STAIR and must never be reported as such.

`stair` uses a separately trained local MLX adapter. It scores the conditional log-probability of each valid address/title completion, including EOS, under the complete ToC + query prompt. It ranks only those candidates and then reads their approved text from the local index. This exhaustive finite-candidate method replaces beam decoding and limits the initial corpus to 128 nonempty leaves. It is slower than an optimized trie/beam implementation and may prefer shorter labels; evaluate that bias. There is no untrained or lexical fallback when a configured learned model is missing.

ToC, query and address tokens must fit the configured tokenizer budget. Oversized full section evidence fails explicitly rather than being silently truncated. The character cap is only an evidence payload cap, not a guarantee of generator context fit; verify the selected answer tokenizer/context before real experiments. Larger corpora require a separately evaluated partition/router design. PDF/DOCX/HTML structure extraction is pending actual source formats.

Returning a valid address by construction is not proof that the model chose the right evidence or resists injection. Do not report a forced zero invalid-address rate as a learned reduction in hallucinations. The constrained scorer always ranks some leaf; answerability, abstention thresholds and multi-hop retrieval remain evaluation concerns. There is no calibrated confidence score.

The October `compact_v3` prompt stores each document root once and uses child address suffixes relative to that root. Every node, title and parent edge remains present. A reconstruction test checks equivalence to the canonical index, including introduction leaves that precede their parents in serialization. On the private 26-topic corpus, the longest complete supervised example decreases from 1,748 to 1,484 tokens. This is lossless serialization compression, not removal of source sections. The retriever manifest selects the prompt format explicitly.

`leaf_code_v1` is the next local variant. It preserves the complete compact ToC and gives each content leaf a unique single-token code. The model learns the constrained next-token distribution over these codes, and inference resolves the selected code to the canonical section. The objective measures the section decision directly instead of averaging it with a long, predictable title suffix. The limit is 62 leaves; token uniqueness is checked for the actual tokenizer. This is a STAIR-inspired classification adaptation, not the paper's title-generation implementation. Selection is learned; valid-address enforcement is deterministic and must not be advertised as learned hallucination suppression.

## Experimental matrix

| Mode | Answer generator | Retriever |
|---|---|---|
| A | Base | None |
| B | Base | Flat BM25 control |
| C | Support QLoRA | None |
| D | Support QLoRA | Flat BM25 control |
| E | Base | STAIR local adaptation |
| F | Support QLoRA | STAIR local adaptation |

The current controlled B/D use flat BM25 with training-only query expansion. Historical original-app and mock lexical configurations remain separate. E/F use `structured_retrieval.backend`; the mock demo defaults to `toc_lexical` and records that name in every response. Run real E/F with `stair` after retriever training. Full-address scoring caches the complete ToC and scores short candidate completions in batches; `leaf_code_v1` instead performs one complete-ToC forward pass and ranks the valid code logits. Neither truncates the ToC or accepts arbitrary addresses. Report the structural control as an additional ablation rather than relabeling it as STAIR.

The current FAQ corpus has 26 topic documents with one content leaf each. It exercises corpus addressing and relevance selection, not deep book hierarchies or the paper's benchmark scale. Keep that distinction in presentations.

Compare D–B and F–E for support adaptation; compare E–B and F–D for retrieval changes. Use identical corpus snapshots, frozen final questions and answer-generation settings. Version any training-context change as a separate experiment. Do not compare original document-level IDs directly with leaf-level metrics: map original evidence spans to the same gold sections first.

## Run the structural fixture now

From the repository root:

```bash
qlora-support prepare --raw examples/structured --output data/stair-demo
qlora-support chat --config configs/stair-demo.yaml --mode E --query 'How do I download notes?'
qlora-support evaluate --config configs/stair-demo.yaml --modes ABCDEF --output reports/experiment_runs/structure001
qlora-support serve --config configs/stair-demo.yaml
```

Answers use the mock backend and retrieval uses the structural lexical control. These commands verify the new path without claiming learned performance.

## Train the separate retriever after handoff

Reviewed pairs include `pair_id`, `group_id`, `split`, `query`, `leaf_id`, `corpus_sha256`, and `reviewed: true`. Keep semantic groups together, inspect sensitive data, exclude final benchmark queries/paraphrases, and independently review labels. Splits are explicitly supplied; the exporter checks group and lexical overlap but cannot establish semantic independence.

```bash
qlora-support export-retriever --bundle data/stair-demo --pairs examples/structured/retrieval_pairs.jsonl --output data/retriever/demo
```

For real data, substitute the reviewed bundle and pair paths. Copy the retriever smoke YAML and gates example to ignored `*.local.*` files, verify model/license/revision, and measure the original A/B baseline before training. The source-corpus ingestion approval is explicit because this retriever is a parametric index.

```bash
python scripts/train_stair.py --config configs/training/retriever-smoke.local.yaml --gates configs/retriever-gates.local.json --bundle data/prepared/run001 --run reports/experiment_runs/retriever001
```

This performs a checked dry run including complete token-length checks; add `--execute` to train. A successful training exit still requires adapter generation, retrieval validation and memory measurements. The launcher attaches `retriever_manifest.json` to the adapter. Switch `structured_retrieval.backend` to `stair` using `configs/rag/stair.example.yaml` after validation. Keep retriever and support adapters in separate directories.

## Evaluation and remaining evidence

Gold cases optionally contain `gold_leaf_ids` plus `gold_corpus_sha256`. Freeze those annotations before evaluation. The runner computes binary-relevance Recall@1/3, MRR and nDCG@3 for E/F where nonempty leaf gold exists. Missing/no-answer gold remains unscored; report scored-case count, coverage and separate no-answer behavior. It records retrieval latency, addresses and corpus identity. Answer quality/security scores remain unmeasured until the approved policy rubric exists.

Tests cover structural integrity, deterministic addresses, repeated headings, fenced code, introduction preservation, complete evidence budgets, stale adapters, independent retrieval splits and metric math. Historical learned retrieval failed its quality check; the October repair reruns training and relevance evaluation with a compact complete ToC. Test indirect injection in both headings and section text, and include changed/deleted-source cases in the eventual security suite.

## Readable code outline development variant

`leaf_code_outline_v1` renders every node as an indented, JSON-quoted heading and places a unique code beside each content leaf. Indentation explicitly preserves the parent relationship, including Introduction leaves; no heading or body is selected by lexical fallback. Codes resolve through the frozen canonical index. Unlike the compact row format, the model does not need to reconstruct parent links from integer row references. The private corpus retains all 78 nodes, with longest supervision reduced to 816 tokens. This variant still needs measured learned-retrieval validation.
