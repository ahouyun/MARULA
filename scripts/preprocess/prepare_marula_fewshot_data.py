from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np


CITIES = ("Alameda", "Contra_Costa", "Orange")
RATIOS = (0.01, 0.05, 0.10, 0.20)
COPY_FILES = ("adj_matrix.npy", "desc_mapping.json", "sensors.csv", "type_mapping.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare leakage-safe chronological MARULA few-shot datasets.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--cities", nargs="+", choices=CITIES, default=list(CITIES))
    parser.add_argument("--ratios", nargs="+", type=float, default=list(RATIOS))
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tag(ratio: float) -> str:
    return f"p{int(round(ratio * 100)):02d}"


def raw_channel(array: np.ndarray, mean: float, std: float) -> np.ndarray:
    return np.asarray(array[..., 0], dtype=np.float64) * std + mean


def subset_stats(samples: np.ndarray, old_mean: float, old_std: float) -> tuple[float, float, int]:
    total = 0.0
    total_square = 0.0
    count = 0
    for raw_sample in samples:
        sample = dict(raw_sample)
        for key in ("x_data", "y_data"):
            values = raw_channel(np.asarray(sample[key]), old_mean, old_std)
            finite = values[np.isfinite(values)]
            total += float(finite.sum(dtype=np.float64))
            total_square += float(np.square(finite, dtype=np.float64).sum(dtype=np.float64))
            count += int(finite.size)
    if count == 0:
        raise ValueError("few-shot subset has no finite traffic values")
    mean = total / count
    variance = max(total_square / count - mean * mean, 0.0)
    std = variance**0.5
    if std == 0.0:
        std = 1.0
    return mean, std, count


def renormalize(samples: np.ndarray, old_mean: float, old_std: float, new_mean: float, new_std: float) -> np.ndarray:
    output = np.empty(len(samples), dtype=object)
    for index, raw_sample in enumerate(samples):
        sample: dict[str, Any] = dict(raw_sample)
        for key in ("x_data", "y_data"):
            value = np.asarray(sample[key], dtype=np.float32).copy()
            raw = value[..., 0].astype(np.float64) * old_std + old_mean
            value[..., 0] = ((raw - new_mean) / new_std).astype(np.float32)
            sample[key] = value
        output[index] = sample
    return output


def main() -> int:
    args = parse_args()
    ratios = sorted(set(float(value) for value in args.ratios))
    if not ratios or ratios[0] <= 0.0 or ratios[-1] > 1.0:
        raise ValueError("ratios must be unique values in (0, 1]")
    if args.output_root.exists():
        raise FileExistsError(f"Refusing to overwrite few-shot root: {args.output_root}")
    args.output_root.mkdir(parents=True)
    suite: dict[str, Any] = {
        "protocol": "chronological earliest target-city train fraction with fraction-only normalization",
        "ratios": ratios,
        "cities": {},
    }
    for city in args.cities:
        source = args.data_root / city
        train = np.load(source / "incident_train.npy", allow_pickle=True)
        val = np.load(source / "incident_val.npy", allow_pickle=True)
        test = np.load(source / "incident_test.npy", allow_pickle=True)
        old_stats = np.load(source / "incident_stats.npz", allow_pickle=True)
        old_mean = float(np.asarray(old_stats["mean"]))
        old_std = float(np.asarray(old_stats["std"]))
        city_report: dict[str, Any] = {"source_train_samples": len(train), "targets": {}}
        for ratio in ratios:
            count = max(1, int(round(len(train) * ratio)))
            target_name = f"{city}_fewshot_{tag(ratio)}"
            target = args.output_root / target_name
            target.mkdir()
            for name in COPY_FILES:
                if (source / name).exists():
                    shutil.copyfile(source / name, target / name)
            selected = train[:count]
            new_mean, new_std, stat_count = subset_stats(selected, old_mean, old_std)
            output_train = renormalize(selected, old_mean, old_std, new_mean, new_std)
            output_val = renormalize(val, old_mean, old_std, new_mean, new_std)
            output_test = renormalize(test, old_mean, old_std, new_mean, new_std)
            np.save(target / "incident_train.npy", output_train)
            np.save(target / "incident_val.npy", output_val)
            np.save(target / "incident_test.npy", output_test)
            np.savez(target / "incident_stats.npz", mean=np.float32(new_mean), std=np.float32(new_std))
            manifest = {
                "city": city,
                "target": target_name,
                "ratio": ratio,
                "selection": "earliest chronological training samples",
                "sample_start": 0,
                "sample_end_exclusive": count,
                "sample_count": count,
                "normalization_source": "selected few-shot train x/y traffic channel only",
                "normalization_value_count": stat_count,
                "old_mean": old_mean,
                "old_std": old_std,
                "new_mean": new_mean,
                "new_std": new_std,
                "source_hashes": {
                    split: sha256_file(source / f"incident_{split}.npy") for split in ("train", "val", "test")
                },
                "output_hashes": {
                    split: sha256_file(target / f"incident_{split}.npy") for split in ("train", "val", "test")
                },
            }
            (target / "fewshot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            city_report["targets"][target_name] = manifest
        suite["cities"][city] = city_report
    (args.output_root / "suite_manifest.json").write_text(json.dumps(suite, indent=2), encoding="utf-8")
    print(args.output_root / "suite_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


