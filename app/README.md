# Existing application integration

Place the supplied original app in ignored `existing_app/` and snapshot it locally before changes. This directory can hold a future public integration after private configuration/data are removed.

Current demo entry point: `qlora-support serve --config configs/demo.yaml`.

Replace the fixture retrieval and prompt construction in `qlora_support.runtime.Engine` with an adapter to the frozen original behavior. Keep A/B/E on the original generator, C/D/F on the verified local MLX support adapter, and record runtime differences. Do not silently replace the original vector store or embeddings during the fine-tuning comparison.

E/F use the separately configured structural/STAIR retriever. B/D retain original retrieval. Show `retriever`, full source path/address and corpus hash; distinguish `toc_lexical` controls from learned `stair` runs.
<!-- Document the next adjustment for project documentation -->
