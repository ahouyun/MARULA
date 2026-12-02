"""Run the dependency-free MARULA archive smoke demo.

This checks the published data contract and writes a deterministic persistence
forecast. It is not a substitute for the PyTorch MARULA training pipeline.
"""

import argparse
import csv
import json
from pathlib import Path


def load_series(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("series.csv is empty")
    columns = [name for name in rows[0] if name != "timestamp"]
    values = [[float(row[name]) for name in columns] for row in rows]
    return columns, values


def main():
    parser = argparse.ArgumentParser(description="Run the MARULA smoke demo")
    parser.add_argument("--data", type=Path, default=Path("data/demo_marula"))
    parser.add_argument("--output", type=Path, default=Path("demo_predictions.csv"))
    args = parser.parse_args()

    metadata = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    columns, values = load_series(args.data / "series.csv")
    horizon = int(metadata["prediction_horizon"])
    last = values[-1]
    predictions = [last for _ in range(horizon)]

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["horizon", *columns])
        for step, row in enumerate(predictions, start=1):
            writer.writerow([step, *row])

    if len(columns) != len(metadata["nodes"]):
        raise ValueError("series columns and metadata nodes disagree")
    print(f"Loaded {len(values)} rows and {len(columns)} nodes")
    print(f"Wrote deterministic smoke predictions to {args.output}")


if __name__ == "__main__":
    main()
