#!/usr/bin/env python3
"""Auditable STFACH checkpoint lifecycle helpers for the PEMS extension.

The adapter deliberately separates model construction, synchronized initial
states, checkpoint validation, and prediction evaluation.  Training remains in
the upstream STFACH entry point so the lifecycle starts from real trained
checkpoints rather than synthetic prediction files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def _load_cfg(stfach_root: Path, dataset: str) -> dict[str, Any]:
    with (stfach_root / "model" / "STFACH.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    try:
        return config[dataset]
    except KeyError as error:
        raise ValueError(f"Dataset {dataset!r} is absent from STFACH.yaml") from error


def _construct_model(stfach_root: Path, dataset: str) -> torch.nn.Module:
    sys.path.insert(0, str(stfach_root))
    sys.path.insert(0, str(stfach_root / "model"))
    from model.STFACH import STFACH  # Imported only after its repository is on sys.path.

    config = _load_cfg(stfach_root, dataset)
    num_nodes = int(config["model_args"]["num_nodes"])
    # The fixed geographic/semantic matrices are not registered state_dict
    # tensors.  Zero matrices therefore suffice when constructing checkpoints.
    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    return STFACH(**config["model_args"], adj_mx=adjacency, adj_semx=adjacency, device=torch.device("cpu"))


def _state_hash(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint payload in {path}")
    return {key: value.detach().cpu() for key, value in state.items() if torch.is_tensor(value)}


def build_synced_init(args: argparse.Namespace) -> int:
    root = Path(args.stfach_root).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    datasets = list(args.datasets)
    if len(datasets) < 3:
        raise ValueError("At least three PEMS datasets are required for a lifecycle initialization.")

    states: dict[str, dict[str, torch.Tensor]] = {}
    for index, dataset in enumerate(datasets):
        torch.manual_seed(args.seed + index)
        states[dataset] = {key: value.detach().cpu().clone() for key, value in _construct_model(root, dataset).state_dict().items()}

    common_keys = sorted(
        key for key in set.intersection(*(set(state) for state in states.values()))
        if all(states[dataset][key].is_floating_point() for dataset in datasets)
        and len({tuple(states[dataset][key].shape) for dataset in datasets}) == 1
    )
    reference = datasets[0]
    for key in common_keys:
        reference_value = states[reference][key]
        for dataset in datasets[1:]:
            states[dataset][key] = reference_value.clone()

    hashes = {key: _state_hash(states[reference][key]) for key in common_keys}
    for dataset, state in states.items():
        torch.save({"state_dict": state, "metadata": {"seed": args.seed, "dataset": dataset}}, output / f"{dataset}_init.pt")
    manifest = {
        "seed": args.seed,
        "datasets": datasets,
        "shared_key_count": len(common_keys),
        "shared_keys": common_keys,
        "shared_hashes": hashes,
    }
    (output / "init_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "normal", "output": str(output), "shared_key_count": len(common_keys)}))
    return 0


def validate_init(args: argparse.Namespace) -> int:
    directory = Path(args.input).resolve()
    manifest = json.loads((directory / "init_manifest.json").read_text(encoding="utf-8"))
    mismatches: list[str] = []
    for key, expected_hash in manifest["shared_hashes"].items():
        for dataset in manifest["datasets"]:
            value = _load_state(directory / f"{dataset}_init.pt").get(key)
            if value is None or _state_hash(value) != expected_hash:
                mismatches.append(f"{dataset}:{key}")
    result = {"status": "normal" if not mismatches else "failed", "shared_key_count": manifest["shared_key_count"], "hash_mismatches": mismatches}
    print(json.dumps(result))
    return 0 if not mismatches else 2


def validate_checkpoint(args: argparse.Namespace) -> int:
    model = _construct_model(Path(args.stfach_root).resolve(), args.dataset)
    state = _load_state(Path(args.checkpoint).resolve())
    model.load_state_dict(state, strict=True)
    print(json.dumps({"status": "normal", "dataset": args.dataset, "checkpoint": str(Path(args.checkpoint).resolve()), "tensor_keys": len(state)}))
    return 0


def evaluate_predictions(args: argparse.Namespace) -> int:
    payload = np.load(args.input)
    prediction = np.asarray(payload["pred"], dtype=np.float64)
    target = np.asarray(payload["true"], dtype=np.float64)
    if prediction.shape != target.shape or prediction.size == 0:
        raise ValueError(f"Invalid prediction/target shapes: {prediction.shape} versus {target.shape}")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("Predictions or targets contain NaN/Inf.")

    error = prediction - target
    valid_mape = np.abs(target) >= 1.0
    if not valid_mape.any():
        raise ValueError("MAPE mask is empty for abs(target) >= 1.")
    axes = tuple(range(prediction.ndim))
    summary = {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(np.square(error)))),
        "MAPE_percent": float(np.mean(np.abs(error)[valid_mape] / np.abs(target)[valid_mape]) * 100.0),
        "shape": list(prediction.shape),
        "mape_mask": "abs(target) >= 1",
    }
    # STFACH prediction layout is [sample, horizon, node, channel].
    if prediction.ndim >= 2:
        horizons = []
        for horizon in range(prediction.shape[1]):
            horizon_error = error[:, horizon]
            horizon_target = target[:, horizon]
            horizon_mask = np.abs(horizon_target) >= 1.0
            horizons.append({
                "horizon": horizon + 1,
                "MAE": float(np.mean(np.abs(horizon_error))),
                "RMSE": float(np.sqrt(np.mean(np.square(horizon_error)))),
                "MAPE_percent": float(np.mean(np.abs(horizon_error)[horizon_mask] / np.abs(horizon_target)[horizon_mask]) * 100.0) if horizon_mask.any() else None,
            })
        summary["horizons"] = horizons
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="STFACH PEMS lifecycle adapter")
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("build-synced-init")
    init.add_argument("--stfach-root", required=True)
    init.add_argument("--output", required=True)
    init.add_argument("--seed", type=int, required=True)
    init.add_argument("--datasets", nargs="+", required=True)
    init.set_defaults(func=build_synced_init)
    check_init = sub.add_parser("validate-init")
    check_init.add_argument("--input", required=True)
    check_init.set_defaults(func=validate_init)
    check = sub.add_parser("validate-checkpoint")
    check.add_argument("--stfach-root", required=True)
    check.add_argument("--dataset", required=True)
    check.add_argument("--checkpoint", required=True)
    check.set_defaults(func=validate_checkpoint)
    evaluate = sub.add_parser("evaluate-predictions")
    evaluate.add_argument("--input", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.set_defaults(func=evaluate_predictions)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())


