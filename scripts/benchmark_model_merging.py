from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from model_merging.task_vectors import (
    compose_city_checkpoint,
    infer_key_partition,
    load_state_dict_file,
    merge_task_vectors,
    state_dict_task_vector,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark MARULA checkpoint operations on frozen states.")
    parser.add_argument("--base", required=True)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--share-threshold", type=float, default=0.90)
    parser.add_argument("--common-threshold", type=float, default=2.0 / 3.0)
    return parser.parse_args()


def benchmark(operation: Callable[[], object], warmup: int, repeats: int) -> dict[str, float | int]:
    for _ in range(warmup):
        operation()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        operation()
        samples.append((time.perf_counter() - started) * 1000.0)
    ordered = sorted(samples)
    p95_index = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return {
        "repeats": repeats,
        "mean_ms": statistics.mean(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "p50_ms": statistics.median(samples),
        "p95_ms": ordered[p95_index],
    }


def tensor_bytes(state: dict[str, torch.Tensor]) -> int:
    return int(sum(value.numel() * value.element_size() for value in state.values()))


def main() -> int:
    args = parse_args()
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("warmup must be non-negative and repeats must be positive")

    base = load_state_dict_file(args.base)
    sources = [load_state_dict_file(path) for path in args.inputs]

    def partition_operation():
        return infer_key_partition(
            sources,
            base_state_dict=base,
            shared_similarity_threshold=args.share_threshold,
            min_shared_cities=2,
            task_rms_threshold=0.0,
        )

    partition = partition_operation()
    vectors = [state_dict_task_vector(base, source, keys=partition.shared_keys) for source in sources]

    def merge_operation(source_vectors=vectors):
        return merge_task_vectors(
            base,
            source_vectors,
            keys=partition.shared_keys,
            common_threshold=args.common_threshold,
            conflict_threshold=0.34,
        )[0]

    merged = merge_operation()

    def rebuild_operation():
        return compose_city_checkpoint(merged, sources[0], partition.shared_keys)

    retained_vectors = vectors[1:]

    def unlearn_operation():
        return merge_task_vectors(
            base,
            retained_vectors,
            keys=partition.shared_keys,
            common_threshold=args.common_threshold,
            conflict_threshold=0.34,
        )[0]

    payload = {
        "base": str(Path(args.base).resolve()),
        "inputs": [str(Path(path).resolve()) for path in args.inputs],
        "protocol": {"warmup": args.warmup, "repeats": args.repeats},
        "partition": {
            "shared_keys": len(partition.shared_keys),
            "shared_parameters": int(sum(base[key].numel() for key in partition.shared_keys)),
            "total_parameters": int(sum(value.numel() for value in base.values())),
            "base_tensor_bytes": tensor_bytes(base),
            "source_tensor_bytes": [tensor_bytes(source) for source in sources],
        },
        "timings": {
            "partition": benchmark(partition_operation, args.warmup, args.repeats),
            "merge": benchmark(merge_operation, args.warmup, args.repeats),
            "rebuild": benchmark(rebuild_operation, args.warmup, args.repeats),
            "aligned_unlearn": benchmark(unlearn_operation, args.warmup, args.repeats),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


