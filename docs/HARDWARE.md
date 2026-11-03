# M2 / 16 GB execution profile

Official target: Apple Silicon M2, **16 GB unified memory**. This replaces the earlier 8 GB planning assumption. Memory is shared by macOS, CPU and GPU. These are proposed starting settings, not measured model-fit guarantees.

The current candidate is Qwen3-4B-Instruct-2507 with the pinned MLX 4-bit artifact in `configs/models/qwen3-4b-instruct.yaml`. The download and tokenizer length audit are complete. The answer generator and STAIR-inspired retriever use separate adapters on that same base. Earlier Llama 3.2 3B runs remain historical experiments. A 7B/8B upgrade requires a separate baseline and memory/latency validation.

The current Qwen support continuation uses batch 1, rank 16, 12 adapted layers, gradient checkpointing, a 1024-token limit and one microbatch per update. The separate retriever uses 320 microbatches with accumulation 2 (160 updates), a 1024-token training limit and complete readable ToC inputs. The longest continuation example is 782 tokens; the readable ToC is at most 816 tokens. The completed support continuation peaked at 3.719 GB of MLX allocation; this excludes total system memory. The table below preserves the earlier conservative Llama smoke profiles.

| Setting | Support smoke | Retriever smoke |
|---|---:|---:|
| Quantized base | Verified baseline, planned ~3B | Separate compatible ~1B–3B |
| Batch | 1 | 1 |
| Accumulation | 4 | 4 |
| Adapted layers | 8 | 4 |
| LoRA rank | 8 | 8 |
| Sequence limit | 1024 | 2048, full ToC must fit |
| Checkpointing | Enabled | Enabled |
| Smoke iterations | 20 | 20 |

Use `configs/training/smoke.yaml`, `full.yaml`, and `retriever-smoke.yaml`. The full template increases to 400 iterations while retaining the smoke shape; retune only after measurements. Do not run the two training jobs concurrently. The runtime releases its MLX retriever reference before answer generation; unload idle Ollama models separately and monitor actual process memory.

Plan 4–6 GiB of system headroom, then measure peak MLX/process memory, pressure/swap and wall time. If pressure is excessive, step support training down to 768 tokens/4 layers/rank 8, then 512 tokens/2 layers/rank 4. Keep batch 1 and checkpointing. A 1B fallback is pipeline validation, not a fine-tuned 3B comparison.

For retrieval, do not reduce the sequence length below the full ToC requirement. Review corpus partitions or use a separately tested larger context; never silently truncate. Initial exhaustive ranking is limited to 128 content leaves and must be benchmarked for latency.

The profiles follow [MLX-LM's documented memory controls](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md). They do not claim that a particular model or the paper's setup fits this machine. Record exact model revisions, tokenizer, runtime versions and licenses for each role.

## Baseline hardware provenance

The original baseline application ran on Apple M1 with 8 GB unified memory. The current research machine is M2 with 16 GB. Re-run the frozen baseline and all six experiment cells on the M2, keeping runtime parameters controlled and recording backend differences. Historical M1 timings, if supplied, belong in a separately labeled hardware comparison; they cannot establish a QLoRA or STAIR speedup. No historical hardware benchmark is currently recorded.
