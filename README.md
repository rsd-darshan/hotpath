# Hotpath

[![CI](https://github.com/rsd-darshan/hotpath/actions/workflows/ci.yml/badge.svg)](https://github.com/rsd-darshan/hotpath/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/rsd-darshan/hotpath?color=22c55e)](https://github.com/rsd-darshan/hotpath/releases/latest)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-38bdf8.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-a855f7.svg)](LICENSE)
[![Website](https://img.shields.io/badge/Live%20Site-rsd--darshan.github.io%2Fhotpath-22c55e)](https://rsd-darshan.github.io/hotpath/)

**The JIT compiler and continual-routing proxy for production AI agents.** · **[Product Overview & ROI Calculator →](https://rsd-darshan.github.io/hotpath/)**

Stop paying a frontier model (GPT-4o / Claude Sonnet) for repetitive, narrow agent steps — classifying support tickets, routing freight broker emails, or handling routine clinic booking turns.

Point your existing OpenAI client at Hotpath (`base_url="http://localhost:8000/v1"`). Hotpath watches live traffic, spots repetitive high-spend workflows, compiles each one into a **physically isolated ~1.1 MB specialist cartridge**, shadow-tests it before going live, and **escalates safely back to GPT/Claude** whenever a weird or out-of-distribution input appears.

<p align="center">
  <img src="assets/hotpath_preview.gif" width="95%" alt="Hotpath v1.7 Live Control Plane, Smart Bouncer, Canary Cartridges & Banking77 Shadow Audit Studio" />
</p>

<p align="center">
  <img src="benchmarks/results/hotpath_benchmark.png" width="95%" alt="Hotpath Reproducible Benchmark Results" />
</p>

---

## Real Public Dataset Benchmarks (Zero Synthetic Templates)

Evaluated on 100% real human-written public customer-support and intent benchmarks (zero pretraining, CPU-only, 4.3–6.8 MB isolated cartridges):

<p align="center">
  <img src="benchmarks/results/real_dataset_benchmark.png" width="92%" alt="Hotpath Real Public Dataset Benchmarks" />
</p>

| Real Public Benchmark | Classes | Offload Rate | Parity on Offloaded | Full System Parity (w/ Fallback) | Net Cost Cut (incl. Fallback) | Real OOD Safe Escalation | CPU p50 | Cartridge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CLINC150** (`clinc/clinc_oos`, `plus`) | 150 + real OOS | **88.29%** | **96.45%** | **96.87%** | **-86.52%** | **87.60%** (876/1,000) | **1.81 ms** | 6.77 MB |
| **Banking77** (`PolyAI/banking77`, 15 unseen OOD) | 62 + 15 unseen | **85.52%** | **95.85%** | **96.45%** | **-83.81%** | **75.33%** (452/600) | **1.52 ms** | 5.31 MB |
| **AG News** (`fancyzhx/ag_news` + IMDB OOD) | 4 + IMDB OOD | **51.83%** | **90.35%** | **95.00%** | **-50.80%** | **76.75%** (307/400) | **2.68 ms** | 4.34 MB |

Reproduce all real public dataset benchmarks:
```bash
python benchmarks/run_real_dataset_benchmark.py
```

---

## Pretrained Transformer PEFT LoRA Scaling Benchmark (`distilgpt2`)

For workflows requiring pretrained Transformer representations on GPU/cloud, `hotpath/lora_backend.py` compiles physically isolated PEFT LoRA adapters (`adapter_model.safetensors`, `r=8`, `alpha=16`) on a frozen backbone. Verified on `distilgpt2` (82M params, CPU-reproducible via `python benchmarks/run_lora_benchmark.py`):

| Benchmark Task | Trainable Params | Isolated Adapter Size | Overall Unseen Accuracy | Confident Offload | Confident Parity | CPU p50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Freight Broker Email Router** (6 classes, unseen templates) | **0.19%** (152k / 82M) | **601.8 KB** | **97.92%** | 85.42% | **100.00%** | 62.12 ms |
| **Banking77 Top-8 Real Human Intents** (`PolyAI/banking77`) | **0.19%** (153k / 82M) | **607.9 KB** | **91.67%** | 88.54% | **92.94%** | 51.60 ms |

---

## Enterprise Workflow & Continual Router Benchmarks

Evaluated on strictly unseen test phrasings across 3 enterprise agent workloads (with 50% injected skewed duplicate noise stripped automatically by Hotpath's anti-collapse diversity filter) on CPU:

| Workload | Frontier Baseline | Agreement on Confident Calls | Auto-Offload Rate | Specialist p50 Latency | Cost / 100k Steps (incl. Fallback) | Cartridge Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **E-Commerce Support Triage** | `gpt-4o` (790ms) | **95.8%** | 79.2% | **1.22 ms** (645x) | $148 → **$32 (-78.3%)** | 1,155 KB |
| **Freight Broker Email Router** | `claude-sonnet` (920ms) | **97.3%** | 60.8% | **1.33 ms** (693x) | $234 → **$93 (-60.3%)** | 1,155 KB |
| **Dental Voice Receptionist** | `gpt-4o` (710ms) | **100.0%** | 95.8% | **1.43 ms** (496x) | $131 → **$7 (-94.8%)** | 1,155 KB |
| **Aggregate (3 Workloads)** | — | **97.68%** | **78.61%** | **1.33 ms** | **-77.76% avg cost** | ~1.1 MB |

- **Out-of-Distribution (OOD) Safety Escalation:** **100.0% (12/12)** off-topic/tricky inputs safely escalated back to Frontier (zero confident hallucinations).
- **Continual Router Non-Forgetting (3 sequential tasks, 5 seeds, zero replay):**
  - Naive Sequential AdamW: `60.07 ± 3.41%` avg acc · `44.00%` Task-1 retention · `26.10 ± 3.81%` forgetting
  - Coupled Loss-Fisher (AdamW): `59.87 ± 1.94%` avg acc · `75.20%` Task-1 retention · `0.30 ± 1.08%` forgetting *(over-rigid)*
  - **Hotpath Clamped Decoupled Post-Step Fisher:** **`63.87 ± 2.21%` avg acc** · **`72.40%` Task-1 retention (+28.4 pp)** · **`3.20 ± 2.80%` forgetting (8x less forgetting)**

- **HTTP Concurrency Stress Test (`benchmarks/stress_test.py`):** **400/400 (100%)** concurrent requests under 8 threads with full SQLite trace logging → **114.2 RPS**, **59.0 ms** full HTTP p50 on a single laptop CPU.
- **Production Hardening & Interactive Control Plane (v1.7):**
  - **Drop-In OpenAI + Real Anthropic Proxy:** Async non-blocking `/v1/chat/completions` (`stream=True` SSE, `response_format`, raw `tools`/multimodal pass-through), real upstream `/v1/messages` (Anthropic), caller key forwarding, standard `X-Hotpath-*` headers, JSONL/CSV trace export (`/api/traces/export`), OpenAPI 3.1 (`/api/openapi.json`), and Prometheus `/metrics`
  - **Portable Signed Cartridges & Security:** Export/import SHA-256 verified `.hotpath.zip` bundles (`hotpath compile`, `hotpath verify-bundle`, `weights_only=True` tensors + `.meta.json`), optional `HOTPATH_ADMIN_TOKEN` Bearer auth (`hmac.compare_digest`), SSRF-safe Slack/webhook drift alerts (`HOTPATH_DRIFT_WEBHOOK_URL`), security response headers + `HOTPATH_CORS_ORIGINS` middleware, SQLite WAL + thread-safe locking + trace retention pruning (`hotpath prune`), `hotpath doctor` / `hotpath bench` CLIs, and zero-XSS delegated UI
  - **Gradual Canary Rollout & Live Telemetry:** Per-skill **Canary Rollout (`10% → 25% → 50% → 100%`)** with continuous shadow sampling on Frontier holdbacks, **Per-Workflow Live Savings Breakdown**, **Playground Side-by-Side Latency Race + Top-3 Calibrated Class Probabilities**, strictly held-out shadow verification, interactive **Confusion Matrix & Disagreement Inspector**, **Per-Skill Confidence Sliders**, **High-Risk "Always-Escalate" Label Pins**, **Monotonic Versioned 1-Click Rollback**, and **Live 20-Call Traffic Simulator**
  - **Browser Shadow Audit Studio + Client-Side PII Redactor + Real Banking77:** Load **320 real human Banking77 queries** in 1 click (or upload your own JSONL/CSV — plain, OpenAI `messages`, Helicone, or LangSmith — with **1-click local browser PII redaction**), drag the live **Confidence Threshold Pareto Slider (`0.50 → 0.98`)**, and download a standalone executive HTML report with Pareto tradeoff table, color-coded confusion matrix, per-class recall, and disagreement audit
  - **Multi-Visitor Public Demo Isolation (`HOTPATH_PUBLIC_DEMO_ISOLATION=1`):** Cookie-scoped per-visitor LRU sandboxes cloned in ~15ms so concurrent visitors on Render, Fly.io, or Hugging Face Spaces can click Reset, Simulate Drift, or toggle Canaries without colliding with each other, plus a **6-Step Interactive Guided Tour**, PEFT LoRA backend (`hotpath/lora_backend.py`), and Kubernetes / Docker / Grafana deployment kits.

Reproduce everything locally in ~25 seconds:

```bash
python benchmarks/run_benchmark.py
```

---

## How It Works

1. **1-Line Drop-In Proxy (`/v1/chat/completions`):** Change `base_url` in your OpenAI client. Zero SDK rewrite.
2. **Hotpath Detection:** Groups repetitive steps by workflow signature and ranks them by projected monthly USD savings.
3. **Anti-Collapse Diversity Filter (`unique_ratio`):** Strips exact/near-duplicate traffic and balances extreme class skew so majority traffic never collapses rare edge cases.
4. **Physically Isolated Specialist Cartridges:** Each repetitive step compiles into its own standalone artifact (`torch_fast` CPU backend for <2ms classification/routing, plus `peft` LoRA config helper for scaling to 1.5B–7B GPU models). Teaching Chore #10 can never corrupt Chore #1.
5. **Shadow Promotion Gate:** Candidate cartridges run silently alongside Frontier and stay in `SHADOW` until calibrated agreement clears your threshold (default `>= 96%`).
6. **Smart Bouncer (Confidence + Entropy + OOD Gate):** Uses a continually-updated discriminative router protected by **Clamped Decoupled Post-Step Fisher** (`alpha = clamp(lr * lam * F, max=max_pull)` applied *after* `AdamW.step()`). High-confidence in-distribution traffic hits the <2ms specialist; uncertain or out-of-distribution traffic escalates immediately to GPT/Claude.

---

## Quickstart

### 1. Run the Live Proxy + Interactive Dashboard

```bash
python -m hotpath.cli serve --demo --port 8000
```

Open `http://127.0.0.1:8000` to inspect live savings, toggle compiled cartridges between `SHADOW` and `LIVE`, and test the **Smart Bouncer Playground** with routine and out-of-distribution inputs.

### 2. Plug In Any OpenAI Client (1 Line)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="your-openai-key",
)
```

See `examples/drop_in_openai_client.py`, `examples/drop_in_anthropic_client.py`, `examples/drop_in_langchain.py`, and `examples/drop_in_typescript.ts` (OpenAI JS SDK + Vercel AI SDK). Full release notes in [`CHANGELOG.md`](CHANGELOG.md).

### 2b. 1-Click Cloud Demo & Enterprise VPC Deployment

Deploy an interactive public HTTPS demo or hardened self-hosted VPC proxy in minutes:
- **Docker Local Demo:** `docker compose up --build`
- **Production VPC + Prometheus + Grafana:** [`docker-compose.prod.yml`](docker-compose.prod.yml) + [`deploy/prometheus.yml`](deploy/prometheus.yml) + [`deploy/grafana_hotpath_dashboard.json`](deploy/grafana_hotpath_dashboard.json) (`docker compose -f docker-compose.prod.yml --profile observability up -d`)
- **Kubernetes (EKS / GKE):** [`deploy/k8s/deployment.yaml`](deploy/k8s/deployment.yaml)
- **Render Blueprint:** [`render.yaml`](render.yaml)
- **Fly.io:** [`fly.toml`](fly.toml) (`fly launch`)
- **Hugging Face Spaces (Free Docker Space):** [`deploy/hf_space/README.md`](deploy/hf_space/README.md)
- **Product Walkthrough Video:** [`assets/hotpath_demo.mp4`](assets/hotpath_demo.mp4) (1080p, 49.5s)

### 3. Run an Offline 48-Hour Shadow Audit on Your Own Anonymized Logs

```bash
python -m hotpath.cli audit my_traces.jsonl \
  --name "Support Ticket Router" \
  --monthly-calls 500000 \
  --cost-per-100k 250 \
  --report-out audit_report.md
```

---

## Where Hotpath Does NOT Apply (Honest Boundaries)

- **Open-ended reasoning, multi-file coding, or creative writing:** High-entropy steps belong on frontier models — Hotpath detects high cardinality and leaves them untouched.
- **Cold-start workflows (`< 25–100` unique traces):** Stays 100% pass-through on Frontier until enough diverse traces accumulate and pass shadow verification.
- **Volatile live facts:** Hotpath compiles *procedural routing and classification behavior* into weights; live account/order facts should always remain in your database or retrieval layer.

---

## Running Tests

```bash
pytest tests/ -v
```

---

## License

MIT License — see `LICENSE`.
