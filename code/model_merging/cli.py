from __future__ import annotations

import argparse
import json
from pathlib import Path

from .task_vectors import (
    compose_city_checkpoint,
    reconstruct_city_shared_from_sources,
    fedavg_state_dicts,
    infer_key_partition,
    load_checkpoint_bundle,
    load_partition_file,
    load_state_dict_file,
    merge_task_vectors,
    save_partition_file,
    save_state_dict_file,
    state_dict_task_vector,
    subtract_task_vector,
    task_arithmetic_merge,
    ties_merge,
)


def _load_many(paths: list[str]) -> list[dict[str, object]]:
    return [load_state_dict_file(path) for path in paths]


def _resolve_shared_keys(args: argparse.Namespace) -> list[str] | None:
    if getattr(args, "partition_json", None):
        return load_partition_file(args.partition_json).shared_keys
    return None


def _normalize_path_text(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def _resolve_unlearn_sources(
    merged_metadata: dict[str, object],
    target_path: str,
) -> tuple[str, list[str], list[float], list[float] | None, dict[str, object]]:
    command = str(merged_metadata.get("command", ""))
    inputs = merged_metadata.get("inputs")
    if not command or not isinstance(inputs, list) or not inputs:
        raise ValueError("Merged checkpoint metadata is missing source inputs; cannot run aligned unlearning.")

    normalized_target = _normalize_path_text(target_path)
    indexed_inputs: list[tuple[int, str]] = []
    for idx, raw_path in enumerate(inputs):
        if not isinstance(raw_path, str):
            raise ValueError("Merged checkpoint metadata contains a non-string input path.")
        indexed_inputs.append((idx, raw_path))

    retained_pairs = [
        (idx, path_text)
        for idx, path_text in indexed_inputs
        if _normalize_path_text(path_text) != normalized_target
    ]
    if len(retained_pairs) == len(indexed_inputs):
        raise ValueError(f"Target checkpoint {target_path!r} was not found in merged checkpoint metadata inputs.")

    report = merged_metadata.get("report")
    stats = merged_metadata.get("stats")
    report_dict = report if isinstance(report, dict) else (stats if isinstance(stats, dict) else {})
    alpha_values = report_dict.get("alpha")
    if isinstance(alpha_values, list) and len(alpha_values) == len(indexed_inputs):
        retained_alpha = [float(alpha_values[idx]) for idx, _ in retained_pairs]
    else:
        retained_alpha = [1.0] * len(retained_pairs)

    source_weight_values = report_dict.get("source_weights")
    if isinstance(source_weight_values, list) and len(source_weight_values) == len(indexed_inputs):
        retained_source_weights: list[float] | None = [float(source_weight_values[idx]) for idx, _ in retained_pairs]
    else:
        retained_source_weights = None

    return command, [path_text for _, path_text in retained_pairs], retained_alpha, retained_source_weights, report_dict


def _try_reconstruct_shared_from_metadata(
    merged_shared: dict[str, object],
    merged_metadata: dict[str, object],
    *,
    city_checkpoint_path: str,
    shared_keys: list[str],
) -> tuple[dict[str, object], str]:
    command = str(merged_metadata.get("command", ""))
    report = merged_metadata.get("report")
    report_dict = report if isinstance(report, dict) else {}
    base_path = merged_metadata.get("base")
    if not isinstance(base_path, str):
        return merged_shared, "direct_shared_swap"

    source_paths: list[str] = []
    if command == "merge":
        raw_inputs = merged_metadata.get("inputs")
        if isinstance(raw_inputs, list) and raw_inputs:
            source_paths = [path_text for path_text in raw_inputs if isinstance(path_text, str)]
    elif command == "unlearn":
        source_merge_command = str(merged_metadata.get("source_merge_command", "merge"))
        if source_merge_command != "merge":
            return merged_shared, "direct_shared_swap"
        raw_inputs = merged_metadata.get("retained_inputs")
        if isinstance(raw_inputs, list) and raw_inputs:
            source_paths = [path_text for path_text in raw_inputs if isinstance(path_text, str)]
    else:
        return merged_shared, "direct_shared_swap"

    if not source_paths:
        return merged_shared, "direct_shared_swap"

    normalized_city = _normalize_path_text(city_checkpoint_path)
    normalized_sources = [_normalize_path_text(path_text) for path_text in source_paths]
    if normalized_city not in normalized_sources:
        return merged_shared, "direct_shared_swap"

    rebuilt_shared = reconstruct_city_shared_from_sources(
        load_state_dict_file(base_path),
        _load_many(source_paths),
        source_paths,
        city_checkpoint_path,
        shared_keys=shared_keys,
        common_threshold=float(report_dict.get("common_threshold", 0.67)),
        conflict_threshold=float(report_dict.get("conflict_threshold", 0.34)),
        common_aggregation=str(report_dict.get("common_aggregation", "mean")),
        source_weights=report_dict.get("source_weights") if isinstance(report_dict.get("source_weights"), list) else None,
    )
    if command == "merge":
        return rebuilt_shared, "target_residual_reconstruction"
    return rebuilt_shared, "retained_source_reconstruction"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Traffic model merge / split / unlearning toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="Summarize checkpoints and infer shared/city-specific keys")
    inspect.add_argument("--inputs", nargs="+", required=True)

    partition = sub.add_parser("partition", help="Infer shared/city-specific parameter partition")
    partition.add_argument("--inputs", nargs="+", required=True)
    partition.add_argument("--output", required=True)
    partition.add_argument("--base")
    partition.add_argument("--shared-sim-threshold", type=float)
    partition.add_argument("--min-shared-cities", type=int, default=2)
    partition.add_argument("--task-rms-threshold", type=float, default=0.0)

    fedavg = sub.add_parser("fedavg", help="Average checkpoint weights")
    fedavg.add_argument("--inputs", nargs="+", required=True)
    fedavg.add_argument("--output", required=True)
    fedavg.add_argument("--weights", nargs="*", type=float)
    fedavg.add_argument("--partition-json")

    task_arith = sub.add_parser("task-arithmetic", help="Plain shared-parameter task arithmetic merge")
    task_arith.add_argument("--base", required=True)
    task_arith.add_argument("--inputs", nargs="+", required=True)
    task_arith.add_argument("--output", required=True)
    task_arith.add_argument("--alpha", nargs="*", type=float)
    task_arith.add_argument("--partition-json")

    ties = sub.add_parser("ties", help="TIES or DARE-TIES shared-parameter merge")
    ties.add_argument("--base", required=True)
    ties.add_argument("--inputs", nargs="+", required=True)
    ties.add_argument("--output", required=True)
    ties.add_argument("--partition-json")
    ties.add_argument("--trim-density", type=float, default=0.2)
    ties.add_argument("--scale", type=float, default=1.0)
    ties.add_argument("--dare-drop-rate", type=float, default=0.0)
    ties.add_argument("--seed", type=int, default=2025)

    merge = sub.add_parser("merge", help="Decomposed shared-parameter merge")
    merge.add_argument("--base", required=True)
    merge.add_argument("--inputs", nargs="+", required=True)
    merge.add_argument("--output", required=True)
    merge.add_argument("--alpha", nargs="*", type=float)
    merge.add_argument("--common-threshold", type=float, default=0.67)
    merge.add_argument("--conflict-threshold", type=float, default=0.34)
    merge.add_argument("--common-aggregation", choices=["mean", "median"], default="mean")
    merge.add_argument("--merge-residual-mode", choices=["supported", "unique_only"], default="supported")
    merge.add_argument("--source-weights", nargs="*", type=float)
    merge.add_argument("--partition-json")

    rebuild = sub.add_parser("rebuild-city", help="Compose merged shared checkpoint with one city-specific checkpoint")
    rebuild.add_argument("--merged-shared", required=True)
    rebuild.add_argument("--city-checkpoint", required=True)
    rebuild.add_argument("--partition-json", required=True)
    rebuild.add_argument("--output", required=True)
    rebuild.add_argument(
        "--direct-shared-swap",
        action="store_true",
        help="Use the merged shared tensors directly instead of reconstructing them from merge metadata",
    )

    unlearn = sub.add_parser("unlearn", help="Shared-parameter task-vector unlearning")
    unlearn.add_argument("--merged", required=True)
    unlearn.add_argument("--base", required=True)
    unlearn.add_argument("--target", required=True)
    unlearn.add_argument("--output", required=True)
    unlearn.add_argument("--beta", type=float, default=1.0)
    unlearn.add_argument("--partition-json")

    unlearn_subtract = sub.add_parser("unlearn-subtract", help="Naive shared-parameter task-vector subtraction baseline")
    unlearn_subtract.add_argument("--merged", required=True)
    unlearn_subtract.add_argument("--base", required=True)
    unlearn_subtract.add_argument("--target", required=True)
    unlearn_subtract.add_argument("--output", required=True)
    unlearn_subtract.add_argument("--beta", type=float, default=1.0)
    unlearn_subtract.add_argument("--partition-json")

    diff = sub.add_parser("diff", help="Write shared task vector checkpoint between base and target")
    diff.add_argument("--base", required=True)
    diff.add_argument("--target", required=True)
    diff.add_argument("--output", required=True)
    diff.add_argument("--partition-json")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "inspect":
        checkpoints = _load_many(args.inputs)
        payload = []
        for path, state_dict in zip(args.inputs, checkpoints):
            payload.append(
                {
                    "path": path,
                    "tensor_keys": len(state_dict),
                    "total_params": int(sum(t.numel() for t in state_dict.values())),
                    "float_params": int(sum(t.numel() for t in state_dict.values() if t.is_floating_point())),
                }
            )
        if len(checkpoints) >= 2:
            partition = infer_key_partition(checkpoints)
            payload.append(
                {
                    "partition": {
                        "shared_keys": len(partition.shared_keys),
                        "city_specific_keys": len(partition.city_specific_keys),
                        "non_float_keys": len(partition.non_float_keys),
                        "missing_or_mismatched_keys": len(partition.missing_or_mismatched_keys),
                        "sample_shared_keys": partition.shared_keys[:10],
                        "sample_city_specific_keys": partition.city_specific_keys[:10],
                    }
                }
            )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "partition":
        base_state = load_state_dict_file(args.base) if args.base else None
        partition = infer_key_partition(
            _load_many(args.inputs),
            base_state_dict=base_state,
            shared_similarity_threshold=args.shared_sim_threshold,
            min_shared_cities=args.min_shared_cities,
            task_rms_threshold=args.task_rms_threshold,
        )
        save_partition_file(args.output, partition)
        print(args.output)
        return 0

    if args.command == "fedavg":
        shared_keys = _resolve_shared_keys(args)
        merged = fedavg_state_dicts(_load_many(args.inputs), weights=args.weights, keys=shared_keys, preserve_other=shared_keys is None)
        save_state_dict_file(args.output, merged, metadata={"command": "fedavg", "inputs": args.inputs, "shared_only": shared_keys is not None})
        return 0

    if args.command == "task-arithmetic":
        base = load_state_dict_file(args.base)
        shared_keys = _resolve_shared_keys(args)
        inputs = _load_many(args.inputs)
        vectors = [state_dict_task_vector(base, state_dict, keys=shared_keys) for state_dict in inputs]
        merged = task_arithmetic_merge(base, vectors, alpha=args.alpha, keys=shared_keys, preserve_other=shared_keys is None)
        save_state_dict_file(
            args.output,
            merged,
            metadata={"command": "task-arithmetic", "base": args.base, "inputs": args.inputs, "shared_only": shared_keys is not None},
        )
        return 0

    if args.command == "merge":
        base = load_state_dict_file(args.base)
        shared_keys = _resolve_shared_keys(args)
        inputs = _load_many(args.inputs)
        vectors = [state_dict_task_vector(base, state_dict, keys=shared_keys) for state_dict in inputs]
        merged, report = merge_task_vectors(
            base,
            vectors,
            alpha=args.alpha,
            common_threshold=args.common_threshold,
            conflict_threshold=args.conflict_threshold,
            common_aggregation=args.common_aggregation,
            merge_residual_mode=args.merge_residual_mode,
            source_weights=args.source_weights,
            keys=shared_keys,
            preserve_other=shared_keys is None,
        )
        save_state_dict_file(
            args.output,
            merged,
            metadata={
                "command": "merge",
                "base": args.base,
                "inputs": args.inputs,
                "shared_only": shared_keys is not None,
                "report": report.__dict__,
            },
        )
        return 0

    if args.command == "rebuild-city":
        merged_shared, merged_metadata = load_checkpoint_bundle(args.merged_shared)
        city_checkpoint = load_state_dict_file(args.city_checkpoint)
        partition = load_partition_file(args.partition_json)
        if args.direct_shared_swap:
            rebuilt_shared, rebuild_operator = merged_shared, "direct_shared_swap"
        else:
            rebuilt_shared, rebuild_operator = _try_reconstruct_shared_from_metadata(
                merged_shared,
                merged_metadata,
                city_checkpoint_path=args.city_checkpoint,
                shared_keys=partition.shared_keys,
            )
        rebuilt = compose_city_checkpoint(rebuilt_shared, city_checkpoint, partition.shared_keys)
        save_state_dict_file(
            args.output,
            rebuilt,
            metadata={
                "command": "rebuild-city",
                "merged_shared": args.merged_shared,
                "city_checkpoint": args.city_checkpoint,
                "partition_json": args.partition_json,
                "rebuild_operator": rebuild_operator,
            },
        )
        return 0

    if args.command == "ties":
        base = load_state_dict_file(args.base)
        shared_keys = _resolve_shared_keys(args)
        inputs = _load_many(args.inputs)
        vectors = [state_dict_task_vector(base, state_dict, keys=shared_keys) for state_dict in inputs]
        merged, stats = ties_merge(
            base,
            vectors,
            keys=shared_keys,
            trim_density=args.trim_density,
            scale=args.scale,
            dare_drop_rate=args.dare_drop_rate,
            seed=args.seed,
            preserve_other=shared_keys is None,
        )
        save_state_dict_file(
            args.output,
            merged,
            metadata={
                "command": "ties",
                "base": args.base,
                "inputs": args.inputs,
                "shared_only": shared_keys is not None,
                "stats": stats,
            },
        )
        return 0

    if args.command == "unlearn":
        merged, merged_metadata = load_checkpoint_bundle(args.merged)
        base = load_state_dict_file(args.base)
        shared_keys = _resolve_shared_keys(args)
        command, retained_inputs, retained_alpha, retained_source_weights, report_dict = _resolve_unlearn_sources(merged_metadata, args.target)
        retained_states = _load_many(retained_inputs)

        if command == "merge":
            retained_vectors = [state_dict_task_vector(base, state_dict, keys=shared_keys) for state_dict in retained_states]
            restored, report = merge_task_vectors(
                base,
                retained_vectors,
                alpha=retained_alpha,
                common_threshold=float(report_dict.get("common_threshold", 0.67)),
                conflict_threshold=float(report_dict.get("conflict_threshold", 0.34)),
                common_aggregation=str(report_dict.get("common_aggregation", "mean")),
                merge_residual_mode=str(report_dict.get("merge_residual_mode", "supported")),
                source_weights=retained_source_weights,
                keys=shared_keys,
                preserve_other=shared_keys is None,
            )
            extra_metadata: dict[str, object] = {"report": report.__dict__}
        elif command == "task-arithmetic":
            retained_vectors = [state_dict_task_vector(base, state_dict, keys=shared_keys) for state_dict in retained_states]
            restored = task_arithmetic_merge(
                base,
                retained_vectors,
                alpha=retained_alpha,
                keys=shared_keys,
                preserve_other=shared_keys is None,
            )
            extra_metadata = {}
        elif command == "fedavg":
            restored = fedavg_state_dicts(
                retained_states,
                weights=retained_alpha,
                keys=shared_keys,
                preserve_other=shared_keys is None,
            )
            extra_metadata = {}
        elif command == "ties":
            retained_vectors = [state_dict_task_vector(base, state_dict, keys=shared_keys) for state_dict in retained_states]
            restored, stats = ties_merge(
                base,
                retained_vectors,
                keys=shared_keys,
                trim_density=float(report_dict.get("trim_density", 0.2)),
                scale=float(report_dict.get("scale", 1.0)),
                dare_drop_rate=float(report_dict.get("dare_drop_rate", 0.0)),
                seed=int(report_dict.get("seed", 2025)),
                preserve_other=shared_keys is None,
            )
            extra_metadata = {"stats": stats}
        else:
            raise ValueError(f"Unsupported merged checkpoint command for aligned unlearning: {command!r}")

        save_state_dict_file(
            args.output,
            restored,
            metadata={
                "command": "unlearn",
                "merged": args.merged,
                "base": args.base,
                "target": args.target,
                "unlearn_operator": "recompute_from_retained_sources",
                "source_merge_command": command,
                "retained_inputs": retained_inputs,
                "shared_only": shared_keys is not None,
                **extra_metadata,
            },
        )
        return 0

    if args.command == "unlearn-subtract":
        merged, _merged_metadata = load_checkpoint_bundle(args.merged)
        base = load_state_dict_file(args.base)
        target = load_state_dict_file(args.target)
        shared_keys = _resolve_shared_keys(args)
        restored = subtract_task_vector(
            merged,
            base,
            target,
            beta=args.beta,
            keys=shared_keys,
            preserve_other=shared_keys is None,
        )
        save_state_dict_file(
            args.output,
            restored,
            metadata={
                "command": "unlearn-subtract",
                "merged": args.merged,
                "base": args.base,
                "target": args.target,
                "beta": float(args.beta),
                "shared_only": shared_keys is not None,
            },
        )
        return 0

    if args.command == "diff":
        base = load_state_dict_file(args.base)
        target = load_state_dict_file(args.target)
        shared_keys = _resolve_shared_keys(args)
        vector = state_dict_task_vector(base, target, keys=shared_keys)
        save_state_dict_file(
            args.output,
            vector,
            metadata={"command": "diff", "base": args.base, "target": args.target, "shared_only": shared_keys is not None},
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())


