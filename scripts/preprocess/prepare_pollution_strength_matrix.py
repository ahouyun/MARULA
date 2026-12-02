from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


CITIES = ("Alameda", "Contra_Costa", "Orange")
RATIOS = (0.05, 0.10, 0.20, 0.30)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create nested MARULA pollution-strength datasets.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--cities", nargs="+", choices=CITIES, default=list(CITIES))
    parser.add_argument("--ratios", nargs="+", type=float, default=list(RATIOS))
    parser.add_argument("--noise-scale", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=2025)
    return parser.parse_args()


def ratio_tag(ratio: float) -> str:
    return f"p{int(round(ratio * 100))}"


def copy_immutable_files(source: Path, target: Path) -> dict[str, str]:
    hashes = {}
    for name in (
        "adj_matrix.npy",
        "desc_mapping.json",
        "incident_stats.npz",
        "sensors.csv",
        "type_mapping.json",
        "incident_val.npy",
        "incident_test.npy",
    ):
        path = source / name
        if path.exists():
            shutil.copyfile(path, target / name)
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def sample_noise(shape: tuple[int, ...], seed: int, scale: float) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, scale, size=shape).astype(np.float32)


def main() -> int:
    args = parse_args()
    ratios = sorted(set(args.ratios))
    if not ratios or ratios[0] <= 0.0 or ratios[-1] > 1.0:
        raise ValueError("ratios must be unique values in (0, 1]")
    if args.noise_scale <= 0.0:
        raise ValueError("noise_scale must be positive")

    suite_manifest = {
        "seed": args.seed,
        "ratios": ratios,
        "noise_scale": args.noise_scale,
        "nested_masks": True,
        "cities": {},
    }
    for city_index, city in enumerate(args.cities):
        source = args.data_root / city
        samples = np.load(source / "incident_train.npy", allow_pickle=True)
        num_nodes = int(np.asarray(samples[0]["x_data"]).shape[1])
        rng = np.random.default_rng(args.seed + city_index * 100003)
        node_order = rng.permutation(num_nodes)
        window_center = len(samples) // 2
        city_manifest = {"num_samples": len(samples), "num_nodes": num_nodes, "targets": {}}

        for kind in ("node", "window"):
            for ratio in ratios:
                tag = ratio_tag(ratio)
                target_name = f"{city}_{kind}_{tag}"
                target = args.output_root / target_name
                if target.exists():
                    raise FileExistsError(f"Refusing to overwrite pollution target: {target}")
                target.mkdir(parents=True)
                immutable_hashes = copy_immutable_files(source, target)
                polluted = np.asarray([dict(sample) for sample in samples], dtype=object)

                if kind == "node":
                    count = max(1, int(round(num_nodes * ratio)))
                    node_indices = np.sort(node_order[:count])
                    for sample_index, raw_sample in enumerate(samples):
                        sample = dict(raw_sample)
                        x = np.asarray(sample["x_data"], dtype=np.float32).copy()
                        noise = sample_noise(x[..., :1].shape, args.seed + sample_index * 17 + city_index, args.noise_scale)
                        x[:, node_indices, :1] += noise[:, node_indices, :1]
                        sample["x_data"] = x
                        polluted[sample_index] = sample
                    changed_fields = ["x_data[..., 0]"]
                    selected = {"node_indices": node_indices.tolist()}
                else:
                    count = max(1, int(round(len(samples) * ratio)))
                    start = min(max(window_center - count // 2, 0), len(samples) - count)
                    window_indices = np.arange(start, start + count, dtype=np.int64)
                    for sample_index in window_indices.tolist():
                        sample = dict(samples[sample_index])
                        x = np.asarray(sample["x_data"], dtype=np.float32).copy()
                        y = np.asarray(sample["y_data"], dtype=np.float32).copy()
                        x[..., :1] += sample_noise(x[..., :1].shape, args.seed + sample_index * 17 + city_index, args.noise_scale)
                        y[..., :1] += sample_noise(y[..., :1].shape, args.seed + sample_index * 19 + city_index, args.noise_scale)
                        sample["x_data"] = x
                        sample["y_data"] = y
                        polluted[sample_index] = sample
                    changed_fields = ["x_data[..., 0]", "y_data[..., 0]"]
                    selected = {"sample_indices": window_indices.tolist(), "window_center": window_center}

                np.save(target / "incident_train.npy", polluted)
                manifest = {
                    "suite": "journal_extension_20260716_nested_strength",
                    "city": city,
                    "pollution_type": kind,
                    "ratio": ratio,
                    "noise_scale": args.noise_scale,
                    "seed": args.seed,
                    "changed_fields": changed_fields,
                    "nested_mask": True,
                    "immutable_hashes": immutable_hashes,
                    **selected,
                }
                (target / "pollution_manifest.json").write_text(
                    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                city_manifest["targets"][target_name] = manifest
        suite_manifest["cities"][city] = city_manifest

    args.output_root.mkdir(parents=True, exist_ok=True)
    output = args.output_root / "suite_manifest.json"
    output.write_text(json.dumps(suite_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


