# Model card

Selected research candidate: Qwen3-4B-Instruct-2507, pinned in `configs/models/qwen3-4b-instruct.yaml`. Earlier Llama 3.2 3B candidates failed relevance checks and remain historical controls. Local experiments use the pinned MLX 4-bit artifact; model weights and adapters are excluded from this public repository. MLX LoRA on a quantized base is the QLoRA method used here, without a claim of bitsandbytes NF4 equivalence.

The support adapter learns response behavior from source-linked synthetic FAQ examples and capability boundaries. A separately trained STAIR-inspired adapter learns ToC-conditioned query-to-section retrieval. Neither can establish that policies remain current or that account actions were performed. Adapters can encode private knowledge and must remain private unless explicitly reviewed for release.

The current Qwen support candidate uses rank 16, prompt masking, batch 1 and checkpointing. It adapts query/value projections in the last 12 layers with a 1024-token limit. The latest continuation completed 480 optimizer updates from the previously trained 400-update support adapter; the selected earlier 360-step checkpoint has completed the final pilot and application review. Its full answer tokens have equal loss weights. Earlier prefix-weighted objectives are historical experiments, not the current objective.

The separately trained retriever adapts query/key/value/output projections in 12 layers. Its readable-outline run completed 320 microbatches with accumulation two (160 optimizer updates). The complete 78-node outline fits within 1024 training tokens; inference permits 2048. The finite leaf-code objective is unchanged. These are recorded local experiment settings, not universal recommendations.

Each private run records base revision and file hashes, data and corpus hashes, configuration, environment, training logs and adapter identity. The final answer model is the frozen base plus its trained adapter. Loading those two artifacts is a real fine-tuned model; a merged export is optional and needs separate verification.

Intended use: local research and demonstrations. Current limitations: small synthetic corpus, agent-authored review, topic overlap between training and development, no independent human evaluation, and no live account or delivery system access. Source conflicts require clarification. A valid ToC address is not proof of relevance.

Earlier combined-mode results are withdrawn because the model cache could reuse the baseline, and answer substitution could hide the model output. See [the repair audit](docs/REPAIR_AUDIT.md). The October 13 final pilot replaces those invalid comparisons: B=13/30, D=18/30, F=18/30, with agent scoring and no statistically significant B/F difference. The public mock backend only tests plumbing.

The retriever's `leaf_code_v1` objective is next-token classification over the finite leaf codes shown in the complete ToC, using the `leaf_code_outline_v1` prompt. Training and inference use the same restricted code distribution; canonical source addresses remain available in retrieval records. The generator's optional `heading_path_v1` evidence rendering preserves section headings and source bodies. The public repository does not distribute private adapters.

Foundation reference: [official Qwen3-4B-Instruct model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). Its multilingual/non-thinking design motivated a candidate evaluation; upstream benchmark numbers are not results of this support experiment.

The final experiment selects the 360-step checkpoint from the completed 480-step continuation using development answer review: 36/52 combined D/F passes versus 34/52. This yields 400 parent updates plus 360 continuation updates. Final benchmark outputs are not used for selection. The unchanged base plus this adapter is the serving model; no merged weight export is required.

The selected model serves the F app on port 8767. HTTP semantic checks passed 4/6 turns; a separate overlapping browser conversation passed 2/2. The original late-order message now receives a complete clarification/handoff reply; another Tagalog delivery sequence still fails. These limits are part of the release record, not claims of production readiness.
<!-- Clarify implementation notes for model card documentation -->
