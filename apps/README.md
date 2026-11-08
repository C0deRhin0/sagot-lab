# Local comparison applications

Each app is a separate loopback-only process. Supply your own reviewed bundle and compatible model artifacts; the research corpus and adapters are not distributed in this repository. The local runtime does not send questions, sources, or model output to a remote service.

Before launching, copy each `config.example.yaml` to `config.local.yaml` and configure your local bundle, base model, and (for the adapted app) support and retriever adapters.

```bash
# Terminal 1
.venv/bin/python apps/baseline_rag/run.py

# Terminal 2
.venv/bin/python apps/qlora_stair/run.py
```

Open `http://127.0.0.1:8766` for **Baseline model + simple RAG** and `http://127.0.0.1:8767` for **QLoRA model + learned STAIR-inspired retrieval**.

Copy each `config.example.yaml` to `config.local.yaml` on a new machine and set local model, adapter, and bundle paths. Local configurations are ignored by Git.

The October repair replaces the invalid earlier comparison. Current status and validation evidence are recorded in [the repair audit](../docs/REPAIR_AUDIT.md). `GET /health` reports the actual configured retrieval method and whether the answer model uses an adapter; interface labels follow the configuration.

Both processes can remain open. They serialize GPU requests with a local process lock and release model memory afterward, so a second request may wait. Conversation history stays in browser memory and is sent only to its own loopback server. Clear/reload the page to start a fresh conversation. A visible notice identifies generation-limit stops; text is never silently shortened or replaced with a canned source answer.

After selecting the serving artifacts, capture real application replies with:

```bash
.venv/bin/python scripts/check_local_apps.py --cases data/application_acceptance_cases.jsonl --output reports/experiment_runs/app-check001
```

Supply your own private JSONL cases with `case_id` and `turns` fields. The check verifies the fixed modes, real adapter identity and unchanged model output, and preserves multi-turn replies for semantic review. It does not manufacture an answer-quality score.

## Selected research release

In the recorded private research run, local configurations served the selected Qwen support/retriever artifacts. Real HTTP and Chromium desktop/mobile tests verify adapter identity, unchanged reply text, conversation history and expandable retrieved references. Answer review remains mixed: the adapted app passed 4/6 HTTP turns, including the original late-order test, explicit English and code-entry follow-up; two Tagalog delivery turns failed. A separate overlapping two-turn browser chat passed 2/2. See `STATUS.md` for the frozen pilot and limitations.
<!-- Review follow-up details for project documentation -->
