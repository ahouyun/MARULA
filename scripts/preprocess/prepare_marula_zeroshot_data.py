from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np


CITIES = ("Alameda", "Contra_Costa", "Orange")
COPY_FILES = ("adj_matrix.npy", "sensors.csv", "type_mapping.json", "desc_mapping.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare source-normalized, label-free target-city zero-shot data.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--cities", nargs="+", choices=CITIES, default=list(CITIES))
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_stats(city_dir: Path) -> tuple[float, float]:
    payload = np.load(city_dir / "incident_stats.npz", allow_pickle=True)
    mean = float(np.asarray(payload["mean"]))
    std = float(np.asarray(payload["std"]))
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
        raise ValueError(f"Invalid original statistics in {city_dir}")
    return mean, std


def sufficient_statistics(path: Path, mean: float, std: float) -> dict[str, float | int]:
    samples = np.load(path, allow_pickle=True)
    total = 0.0
    total_square = 0.0
    count = 0
    for raw_sample in samples:
        sample = dict(raw_sample)
        for key in ("x_data", "y_data"):
            normalized = np.asarray(sample[key])[..., 0].astype(np.float64)
            values = normalized * std + mean
            finite = values[np.isfinite(values)]
            total += float(finite.sum(dtype=np.float64))
            total_square += float(np.square(finite, dtype=np.float64).sum(dtype=np.float64))
            count += int(finite.size)
    if count == 0:
        raise ValueError(f"No finite source traffic values in {path}")
    return {"sum": total, "sum_square": total_square, "count": count}


def pooled_stats(records: list[dict[str, float | int]]) -> tuple[float, float, int]:
    count = sum(int(record["count"]) for record in records)
    total = sum(float(record["sum"]) for record in records)
    total_square = sum(float(record["sum_square"]) for record in records)
    mean = total / count
    variance = max(total_square / count - mean * mean, 0.0)
    std = variance**0.5
    if std == 0.0:
        std = 1.0
    return mean, std, count


def renormalize_test(samples: np.ndarray, old_mean: float, old_std: float, new_mean: float, new_std: float) -> np.ndarray:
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
    cities = tuple(args.cities)
    if len(cities) < 3:
        raise ValueError("The registered leave-one-city-out protocol requires all three cities")
    if args.output_root.exists():
        raise FileExistsError(f"Refusing to overwrite zero-shot root: {args.output_root}")
    temp_root = args.output_root.with_name(f".{args.output_root.name}.tmp.{os.getpid()}")
    temp_root.mkdir(parents=True)

    city_stats: dict[str, dict[str, Any]] = {}
    for city in cities:
        source = args.data_root / city
        old_mean, old_std = load_stats(source)
        sufficient = sufficient_statistics(source / "incident_train.npy", old_mean, old_std)
        city_stats[city] = {
            "old_mean": old_mean,
            "old_std": old_std,
            "train_hash": sha256_file(source / "incident_train.npy"),
            **sufficient,
        }

    suite: dict[str, Any] = {
        "protocol": "leave-one-city-out zero-shot with source-train-only pooled normalization",
        "target_train_labels_used": False,
        "target_validation_labels_used": False,
        "target_test_targets_role": "evaluation only; never passed to the model",
        "targets": {},
    }
    for target_city in cities:
        source_cities = [city for city in cities if city != target_city]
        new_mean, new_std, stat_count = pooled_stats([city_stats[city] for city in source_cities])
        source = args.data_root / target_city
        target_name = f"{target_city}_zeroshot_source_norm"
        target = temp_root / target_name
        target.mkdir()
        for name in COPY_FILES:
            if (source / name).exists():
                shutil.copyfile(source / name, target / name)
        adjacency = np.load(source / "adj_matrix.npy", mmap_mode="r")
        node_count = int(adjacency.shape[0])
        np.save(target / "incident_train.npy", np.empty(0, dtype=object))
        np.save(target / "incident_val.npy", np.empty(0, dtype=object))
        target_test = np.load(source / "incident_test.npy", allow_pickle=True)
        old_mean, old_std = load_stats(source)
        np.save(target / "incident_test.npy", renormalize_test(target_test, old_mean, old_std, new_mean, new_std))
        np.savez(target / "incident_stats.npz", mean=np.float32(new_mean), std=np.float32(new_std))
        np.save(target / "daily_init.npy", np.zeros((288, node_count), dtype=np.float32))
        np.save(target / "weekly_init.npy", np.zeros((2016, node_count), dtype=np.float32))
        manifest = {
            "target_city": target_city,
            "target_name": target_name,
            "source_cities": source_cities,
            "normalization_source": "traffic channel from source-city train x/y only",
            "source_statistics": {city: city_stats[city] for city in source_cities},
            "pooled_mean": new_mean,
            "pooled_std": new_std,
            "pooled_value_count": stat_count,
            "target_original_mean": old_mean,
            "target_original_std": old_std,
            "target_train_accessed": False,
            "target_validation_accessed": False,
            "model_visible_target_information": [
                "road adjacency",
                "sensor metadata if present",
                "calendar channels",
                "current test-history inputs",
            ],
            "evaluation_only_target_information": ["test forecast targets", "original target statistics for raw-value preservation"],
            "daily_weekly_initialization": "all zeros",
            "source_target_test_hash": sha256_file(source / "incident_test.npy"),
            "output_target_test_hash": sha256_file(target / "incident_test.npy"),
            "copied_file_hashes": {
                name: {"source": sha256_file(source / name), "output": sha256_file(target / name)}
                for name in COPY_FILES
                if (source / name).exists()
            },
        }
        (target / "zeroshot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        suite["targets"][target_city] = manifest
    (temp_root / "suite_manifest.json").write_text(json.dumps(suite, indent=2), encoding="utf-8")
    temp_root.replace(args.output_root)
    print(json.dumps({"status": "normal", "output": str(args.output_root), "targets": len(cities)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


