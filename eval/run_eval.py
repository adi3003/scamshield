"""Evaluate ScamShield on the labelled dataset.

    python eval/run_eval.py --mode rules     # no API key needed
    python eval/run_eval.py --mode full      # rules + retrieval + LLM (needs LLM_API_KEY)

"Flagged" means the verdict was scam OR suspicious: for a user, both mean "don't act on this".
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scamshield.config import Settings  # noqa: E402
from scamshield.engine import Engine  # noqa: E402
from scamshield.knowledge import HybridRetriever, load_patterns  # noqa: E402


def load_dataset(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(engine: Engine, rows: list[dict]) -> dict:
    confusion: Counter = Counter()
    misses, type_hits, type_total, latencies = [], 0, 0, []
    for row in rows:
        t0 = time.perf_counter()
        v = engine.check(row["text"])
        latencies.append(time.perf_counter() - t0)
        confusion[(row["label"], v.label)] += 1
        flagged = v.label != "safe"
        if (row["label"] == "scam") != flagged:
            misses.append((row["id"], row["label"], v.label, row["text"][:70]))
        if row["label"] == "scam":
            type_total += 1
            type_hits += int(v.scam_type == row["type"])
    scams = sum(1 for r in rows if r["label"] == "scam")
    safes = len(rows) - scams
    flagged_scams = confusion[("scam", "scam")] + confusion[("scam", "suspicious")]
    false_alarms = confusion[("safe", "scam")] + confusion[("safe", "suspicious")]
    return {
        "n": len(rows), "scams": scams, "safe": safes,
        "recall_flagged": flagged_scams / scams if scams else 0,
        "recall_strict": confusion[("scam", "scam")] / scams if scams else 0,
        "false_alarm_rate": false_alarms / safes if safes else 0,
        "type_accuracy": type_hits / type_total if type_total else 0,
        "p50_ms": sorted(latencies)[len(latencies) // 2] * 1000,
        "confusion": {f"{a}->{b}": c for (a, b), c in sorted(confusion.items())},
        "misses": misses,
    }


def to_markdown(mode: str, r: dict) -> str:
    lines = [f"## Mode: `{mode}`", "", f"{r['n']} messages ({r['scams']} scams, {r['safe']} genuine)", "",
             "| Metric | Value |", "|---|---|",
             f"| Scams flagged (scam or suspicious) | {r['recall_flagged']:.0%} |",
             f"| Scams labelled exactly 'scam' | {r['recall_strict']:.0%} |",
             f"| Genuine messages wrongly flagged | {r['false_alarm_rate']:.0%} |",
             f"| Correct scam type | {r['type_accuracy']:.0%} |",
             f"| Median latency | {r['p50_ms']:.0f} ms |", "",
             "Confusion (truth -> verdict): " + ", ".join(f"{k}: {v}" for k, v in r["confusion"].items())]
    if r["misses"]:
        lines += ["", "Misses:"] + [f"- {m[0]} ({m[1]} -> {m[2]}): {m[3]}" for m in r["misses"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["rules", "full"], default="rules")
    parser.add_argument("--data", type=Path, default=ROOT / "eval" / "dataset.jsonl")
    args = parser.parse_args()

    if args.mode == "rules":
        engine = Engine(HybridRetriever(load_patterns()))
    else:
        engine, llm = Settings().build_engine()
        if llm is None:
            print("full mode needs a language model in .env")
            return 2
    report = evaluate(engine, load_dataset(args.data))
    md = to_markdown(args.mode, report)
    print(md)
    (ROOT / "eval" / f"results_{args.mode}.md").write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
