"""Select preregistered MARULA candidate configurations using validation metrics only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CITIES = ("Alameda", "Contra_Costa", "Orange")
CANDIDATES = {
    "mae_lr005": {"lr": "0.005", "loss_style": "mae"},
    "mae_lr007": {"lr": "0.007", "loss_style": "mae"},
    "mae_lr010": {"lr": "0.010", "loss_style": "mae"},
    "mae_mape_lr007": {"lr": "0.007", "loss_style": "mae_mape"},
}
METRICS = ("mae", "rmse", "mape_percent")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select MARULA candidates from validation-only JSON metrics.")
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--print-city", choices=CITIES)
    return parser.parse_args()


def load_candidate(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("split") != "val" or payload.get("audit_status") != "normal":
        raise ValueError(f"Candidate validation audit failed: {path}")
    average = payload["metrics"]["average"]
    return {metric: float(average[metric]) for metric in METRICS}


def select(root: Path) -> dict[str, object]:
    output: dict[str, object] = {"selection_protocol": "per-city mean rank over validation MAE/RMSE/MAPE", "cities": {}}
    for city in CITIES:
        values = {candidate: load_candidate(root / candidate / f"{city}.json") for candidate in CANDIDATES}
        ranks = {candidate: [] for candidate in CANDIDATES}
        for metric in METRICS:
            ordered = sorted(CANDIDATES, key=lambda candidate: (values[candidate][metric], candidate))
            for position, candidate in enumerate(ordered, start=1):
                ranks[candidate].append(position)
        average_rank = {candidate: sum(ranks[candidate]) / len(METRICS) for candidate in CANDIDATES}
        winner = min(
            CANDIDATES,
            key=lambda candidate: (average_rank[candidate], values[candidate]["mae"], values[candidate]["rmse"], values[candidate]["mape_percent"], candidate),
        )
        output["cities"][city] = {
            "selected_candidate": winner,
            "config": CANDIDATES[winner],
            "average_rank": average_rank[winner],
            "validation_metrics": values[winner],
            "all_candidates": {candidate: {"metrics": values[candidate], "average_rank": average_rank[candidate]} for candidate in CANDIDATES},
        }
    return output


def main() -> int:
    args = parse_args()
    if args.print_city:
        payload = json.loads(args.output.read_text(encoding="utf-8"))
        city = payload["cities"][args.print_city]
        print(f"{city['selected_candidate']} {city['config']['lr']} {city['config']['loss_style']}")
        return 0
    payload = select(args.validation_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


