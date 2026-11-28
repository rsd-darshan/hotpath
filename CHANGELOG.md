# Changelog

All notable changes to **Hotpath** (`hotpath-ai`) are documented here.

## [1.7.0] - 2026-11-27
### Added
- **Multi-Visitor Public Demo Session Isolation (`HOTPATH_PUBLIC_DEMO_ISOLATION=1`)**: Cookie-scoped per-visitor LRU sandboxes cloned in ~15 ms from the pre-bootstrapped demo state so concurrent visitors on Render, Fly.io, or Hugging Face Spaces can click Reset, Simulate Prompt Drift, or tune guardrails without affecting anyone else.
- **Looping README Preview GIF & Refreshed v1.7 1080p Demo Video**: Added `assets/hotpath_preview.gif` and updated `assets/hotpath_demo.mp4` showcasing the Side-by-Side Latency Race, Top-3 Calibrated Class Probabilities, Per-Workflow Breakdown, and Real Human Banking77 Shadow Audit.

## [1.6.0] - 2026-11-27
### Added
- **Top-3 Calibrated Class Probability Bars in Smart Bouncer Playground**: Exposes `top_predictions` on `PredictionResult` & `RouteDecision` and renders live probability bars so evaluators visually see why routine prompts serve locally while ambiguous/OOD inputs escalate to Frontier.
- **GitOps Cartridge CI Workflow Template**: Added `deploy/github_actions_compile_cartridge.yml` automating trace export → `hotpath compile --min-parity` → `hotpath verify-bundle` → VPC import in safe `SHADOW` mode.

## [1.5.0] - 2026-11-27
### Added
- **Offline CI Cartridge Compiler (`hotpath compile`)**: Compile universal JSONL/CSV logs (plain, OpenAI `messages`, Helicone, LangSmith), enforce a holdout parity gate (`--min-parity`), and emit a SHA-256 signed `.hotpath.zip` bundle ready for `hotpath verify-bundle` and VPC import.
- **Enterprise Observability & DevOps Kit**: Added importable Grafana dashboard (`deploy/grafana_hotpath_dashboard.json`), production VPC compose (`docker-compose.prod.yml`), Prometheus scrape config (`deploy/prometheus.yml`), and Kubernetes manifest (`deploy/k8s/deployment.yaml`).
- **Multi-Python CI Matrix**: Expanded GitHub Actions CI across Python 3.10, 3.11, and 3.12.

## [1.4.0] - 2026-11-27
### Added
- **OpenAPI 3.1 Spec & In-App API/CLI Reference (`GET /api/openapi.json`)**: One-click **"API & CLI Docs"** modal in the top bar exposing every proxy endpoint, control-plane route, and CLI subcommand.
- **Custom Frontier Cost Input & Auto-Detected Format Badge**: Browser Shadow Audit Studio now accepts custom `$/100k calls` pricing and displays the detected input log schema (`openai_chat_jsonl`, `langsmith_jsonl`, `openai_proxy_jsonl`, `jsonl`, or `csv`).

## [1.3.0] - 2026-11-27
### Added
- **Universal Log Format Auto-Parser (`hotpath/log_parser.py`)**: Browser Shadow Audit Studio & `hotpath audit` CLI now auto-detect and parse plain `input/output` JSONL/CSV, OpenAI Chat/Fine-Tuning `{"messages": [...]}` JSONL, OpenAI/Helicone `{"request": ..., "response": ...}` logs, and LangSmith `{"inputs": ..., "outputs": ...}` exports with zero reformatting.
- **SQLite Trace Retention & Pruning**: Added `hotpath prune --days 30` CLI and admin-protected `POST /api/traces/prune` endpoint with automatic `PRAGMA wal_checkpoint(TRUNCATE)`.

## [1.2.0] - 2026-11-27
### Added
- **Per-Workflow Live Cost & Speed Breakdown Table**: Live Telemetry section now breaks down every compiled workflow's post-compile calls, offload %, safe escalations, average mini-brain ms, and live cost savings side-by-side.
- **Drift Webhook Connectivity Tester (`POST /api/alerts/test`)**: Admin-protected endpoint verifying SSRF rules and webhook delivery before production rollout.

## [1.1.0] - 2026-11-27
### Added
- **SSRF-Safe Slack / Webhook Drift Alerting (`HOTPATH_DRIFT_WEBHOOK_URL`)**: Automatically sends async Slack/JSON alerts whenever prompt or schema drift invalidates a live cartridge, with strict HTTPS + public-IP SSRF blocking (blocks loopback, RFC1918 private ranges, and cloud metadata `169.254.169.254`).
- **`hotpath bench` Quick Local CPU Benchmark CLI**: Verifies local CPU latency, unseen accuracy parity, cartridge size, and English + multilingual OOD escalation in ~5 seconds.
- **Multilingual OOD Resilience Test Suite**: Verifies non-English out-of-distribution inputs (Spanish, French, German, Japanese) escalate safely to Frontier.

## [1.0.0] - 2026-11-27
### Added
- **Playground Side-by-Side Latency Race**: Live animated race bar contrasting sub-2ms Mini-Brain completion against the ~820ms Frontier API baseline directly in the Smart Bouncer verdict box.
- **PyPI-Ready Package Metadata**: Full `pyproject.toml` classifiers, keywords, project URLs, and bundled static web + real Banking77 datasets.
### Security & Deployment Hardening
- Hardened `import_skill_bundle` with strict `skill_id` regex validation, uncompressed zip-entry size caps, isolated temp-directory `weights_only=True` pre-validation before touching `artifacts_dir`, and workflow ownership conflict checks.
- Neutralized CSV formula injection (`=`, `+`, `-`, `@`) in `GET /api/traces/export?format=csv`.
- Made `X-Frame-Options` env-configurable (`HOTPATH_FRAME_OPTIONS=NONE` for Hugging Face Spaces iframe compatibility), added `X-Hotpath-*` `expose_headers` and `Anthropic-Version` `allow_headers` to `CORSMiddleware`, and tightened client-side PII redactor `PHONE` & `CARD` regexes.

## [0.9.0] - 2026-11-27
### Added
- **Client-Side PII Scrubber in Browser Shadow Audit Studio**: Detects emails, phone numbers, SSNs, credit card numbers, and API keys purely in browser JavaScript with a 1-click **"Redact PII Locally"** button before any byte leaves the user's machine.
- **Security Headers & Configurable CORS Middleware**: Emits `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, and `Permissions-Policy` on every response, plus optional `HOTPATH_CORS_ORIGINS` middleware.
- **`hotpath verify-bundle <file.hotpath.zip>` CLI**: Cryptographically verifies SHA-256 checksums and strict `weights_only=True` tensor loading for CI/CD supply-chain gates.

## [0.8.0] - 2026-11-27
### Added
- **Trace Audit Trail Export (`GET /api/traces/export?format=jsonl|csv`)**: One-click JSONL and CSV exports from the dashboard for Snowflake, Datadog, or compliance auditing, protected by `HOTPATH_ADMIN_TOKEN`.
- **Live Traffic Filter Pills (`All / Mini-Brain / Escalations / Drift`)**: Instant filtering of recent routing decisions without losing Trace Inspector indexing.
- **Playground Wire-Header Preview**: Displays the exact `X-Hotpath-Served-By`, `X-Hotpath-Latency-Ms`, and `X-Hotpath-Confidence` headers directly inside the Smart Bouncer verdict box.
- **Refreshed 1080p Walkthrough Video**: Updated `assets/hotpath_demo.mp4` featuring the 1-click Real Human Banking77 Shadow Audit (98.0% confident parity, 1.18 ms CPU p50).

## [0.7.0] - 2026-11-27
### Added
- **Gradual Canary Rollout (`canary_pct`: 10% / 25% / 50% / 100%)**: Per-skill traffic-splitting with automatic **Continuous Shadow Sampling** on held-back Frontier control calls.
- **Real Human Banking77 Browser Audit Preset**: Bundled 320 real human-written fintech support queries (`PolyAI/banking77`, 10 intents) directly inside the Browser Shadow Audit Studio (`"Load Real Banking77 (Human)"`) so evaluators can test zero-synthetic production text in 1 click.
- **`hotpath doctor` Preflight CLI**: Verifies Python/PyTorch/PEFT stack, SQLite WAL health, `weights_only=True` cartridge integrity, and security posture before deployment.

## [0.6.0] - 2026-11-27
### Added
- **Portable Cartridge Bundles (`.hotpath.zip`)**: Export any compiled specialist cartridge with SHA-256 verified manifest (`GET /api/skills/{id}/export`) and safely import into staging/production VPCs (`POST /api/skills/import`, strictly loaded via `weights_only=True`).
- **Upgraded Standalone Executive HTML Shadow Audit Report**: Embedded Confidence Threshold Pareto Tradeoff table, color-coded Holdout Confusion Matrix, Per-Class Precision/Recall/Offload table, and Disagreement Audit rows.
- **Live Traffic Simulator (`POST /api/demo/stream-batch`)**: One-click **"Simulate 20 Live Calls"** button in the dashboard to watch savings, offload rates, SVG charts, and trace rows stream live.
- **TypeScript & Vercel AI SDK Example**: Added `examples/drop_in_typescript.ts`.

## [0.5.0] - 2026-11-27
### Added
- **Real Pretrained Transformer PEFT LoRA Benchmark**: Verified `distilgpt2` (82M params) isolated LoRA adapters on Freight Router (0.19% trainable, 601.8 KB, 100% confident parity) and real human Banking77 (0.19% trainable, 607.9 KB, 91.67% accuracy / 92.94% confident parity).
- **1-Click Cloud Deploy Kit**: `render.yaml`, `fly.toml`, and non-root Hugging Face Docker Space (`deploy/hf_space/`).
- **1080p Product Walkthrough Video**: `assets/hotpath_demo.mp4` (49.5s, 8 scenes).
- **Drop-In Framework Examples**: `examples/drop_in_anthropic_client.py` and `examples/drop_in_langchain.py`.
### Fixed
- Preserved untouched raw upstream JSON (`tool_calls`, `tool_use`, `finish_reason`, `stop_reason`) during frontier pass-through.
- Prevented version overwrite on recompile after rollback (`v1 -> v2 -> rollback v1 -> v3`) and preserved `always_escalate_labels`.
- Added deduplicated stratified 75/25 holdout splitting to Browser Audit and CLI Audit; guarded `/api/playground` & `/api/audit/run` with constant-time `hmac.compare_digest` admin auth and concurrency semaphore.

## [0.4.0] - 2026-11-27
### Added
- Async non-blocking Starlette proxy (`anyio.to_thread.run_sync`, shared `httpx.AsyncClient`), real upstream Anthropic `/v1/messages` adapter, `X-Hotpath-*` headers, Prometheus `/metrics`.
- SQLite `WAL` mode, thread-safe `RLock`, atomic shadow observation updates, and real `specialist_output` persistence.
- Safe `torch.load(..., weights_only=True)` + `.meta.json` cartridge format (zero pickle execution).
- Zero-leakage holdout Shadow Evaluation, Confusion Matrix & Disagreement Inspector modal, Live Confidence Threshold Pareto Slider, Per-Skill Confidence Sliders, High-Risk "Always-Escalate" Label Pins, and 1-Click Cartridge Rollback.

## [0.3.0] - 2026-11-27
### Added
- 6-step Interactive Spotlight Guided Tour, Browser Shadow Audit Studio, live SVG telemetry charts, and clickable Trace Inspector modal.

## [0.2.0] - 2026-11-27
### Added
- Initial public release: OpenAI & Anthropic proxy, anti-collapse `DiversityFilter`, Clamped Decoupled Post-Step Fisher continual router, prompt/schema drift invalidation, structured JSON extraction, PEFT LoRA backend, real public dataset benchmarks (CLINC150, Banking77, AG News + IMDB), and Docker support.
