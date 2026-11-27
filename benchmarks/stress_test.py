#!/usr/bin/env python3
"""HTTP throughput and latency stress test for the Hotpath OpenAI-compatible proxy."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hotpath.config import HotpathConfig
from hotpath.proxy import create_app
from hotpath.workloads import WORKLOADS


def main(n_requests: int = 400, workers: int = 8) -> None:
    with tempfile.TemporaryDirectory() as td:
        app = create_app(HotpathConfig(data_dir=Path(td)))
        client = TestClient(app)
        client.post("/api/demo/bootstrap")

        frt = WORKLOADS["freight_router"]
        payload = {
            "model": "claude-sonnet",
            "messages": [
                {"role": "system", "content": frt.system_prompt},
                {"role": "user", "content": "Attached signed POD and Bill of Lading for load #55123 delivered clean."},
            ],
            "hotpath_workflow": "freight_router",
        }

        def send_one(_: int) -> tuple[int, float, str]:
            t0 = time.perf_counter()
            r = client.post("/v1/chat/completions", json=payload)
            ms = (time.perf_counter() - t0) * 1000.0
            served = r.json().get("hotpath", {}).get("served_by", "") if r.status_code == 200 else "err"
            return r.status_code, ms, served

        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            outcomes = list(ex.map(send_one, range(n_requests)))
        elapsed = time.perf_counter() - t_start

        ok = [o for o in outcomes if o[0] == 200 and o[2].startswith("skill:")]
        lats = [o[1] for o in ok]
        report = {
            "total_requests": n_requests,
            "concurrency": workers,
            "success_specialist_count": len(ok),
            "success_rate_pct": round((len(ok) / n_requests) * 100.0, 2),
            "total_seconds": round(elapsed, 3),
            "throughput_rps": round(n_requests / max(elapsed, 1e-6), 1),
            "http_p50_ms": round(float(np.percentile(lats, 50)), 2),
            "http_p95_ms": round(float(np.percentile(lats, 95)), 2),
            "http_p99_ms": round(float(np.percentile(lats, 99)), 2),
        }
        out = ROOT / "benchmarks" / "results" / "stress_test.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        print("=== HOTPATH HTTP STRESS TEST ===")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
