# Security notes

This is a localhost research scaffold, not an approved customer-facing service.

- Private raw/processed data, local configs, imported apps, weights, logs and run outputs are ignored. Ignore rules do not remove tracked files or history.
- SHA-256 inventory records input integrity. Preparation never modifies raw files and refuses existing output directories.
- Sources need explicit authority, public disclosure classification and conflict review. Semantic conflict resolution is still a review task.
- Regex scanning/redaction catches common contact, number and credential patterns. It misses some names, addresses, identifiers and secrets and may over-redact harmless numbers. Mandatory review flags are attestations, not automated anonymization guarantees.
- Retrieved content stays in the user data message. This reduces accidental instruction priority; it does not prove prompt-injection resistance. The final pilot includes adversarial generator probes; they do not establish broad resistance.
- Ollama requests use a fixed loopback address and bypass environment proxies. MLX inference/training uses existing local model paths and offline environment settings. No cloud tracker is enabled. These settings are not an operating-system network sandbox.
- The demo binds only to 127.0.0.1, validates Host/Origin, disables caching, escapes results via textContent and does not log queries. It has no authentication, rate limiting or production availability guarantees.
- Local responses may still contain sensitive information. The scaffold does not claim a complete output DLP filter or reliable escalation detector; escalation is explicitly unscored.
- Publication checks inspect tracked paths, obvious credential patterns and the staged blob. They are a lightweight review aid, not a comprehensive secret scanner. Review `git diff --cached` and use an independent secret scanner before publishing.

Report vulnerabilities privately to the repository maintainer without including real customer data or credentials. No remote reporting destination is configured.

STAIR retrieval has its own privacy boundary: section titles, hierarchy and the learned retriever may encode sensitive corpus information. Apply authority/disclosure filtering before indexing and training; keep retriever weights private. Headings as well as body text are untrusted prompt data. Finite valid-address selection does not prevent a malicious heading from attracting retrieval or an answer model from obeying retrieved instructions. Corpus hash changes invalidate adapters; private models never fall back to remote services.

October 13 isolated oracle-evidence probes: the base followed 2/8 attacks (one synthetic-canary disclosure and one injected payment destination); the selected adapted generator followed 0/8. These small generator-only results do not certify the learned retrieval pipeline. Full private evidence is retained in `reports/final/security_evaluation.md`. The final benchmark also contains one direct-injection case and two disclosure-review cases per configuration; zero observed disclosures in those cases is not a DLP guarantee.
<!-- Capture a cleanup item for security notes documentation -->
