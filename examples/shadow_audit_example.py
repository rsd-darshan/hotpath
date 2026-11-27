"""Generate a sample anonymized JSONL trace file and run Hotpath's 48-Hour Shadow Audit CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hotpath.workloads import generate_dataset


def main() -> None:
    out_jsonl = Path("sample_freight_traces.jsonl")
    xs, ys = generate_dataset("freight_router", n_per_class=45, seed=77, inject_duplicate_ratio=0.5)
    with out_jsonl.open("w") as f:
        for x, y in zip(xs, ys):
            f.write(json.dumps({"input": x, "output": y}) + "\n")

    print(f"Wrote {len(xs)} anonymized freight email traces to {out_jsonl}")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "hotpath.cli",
            "audit",
            str(out_jsonl),
            "--name",
            "Freight Broker Email Router",
            "--monthly-calls",
            "500000",
            "--cost-per-100k",
            "290",
            "--html-out",
            "examples/sample_shadow_audit_report.html",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
