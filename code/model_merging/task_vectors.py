from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json

try:  # pragma: no cover - exercised in environments without torch.
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


StateDict = dict[str, Any]


def _is_stateful_buffer_key(key: str) -> bool:
    return key.endswith(("running_mean", "running_var", "num_batches_tracked"))


@dataclass
class KeyPartition:
    shared_keys: list[str]
    city_specific_keys: list[str]
    non_float_keys: list[str]
    missing_or_mismatched_keys: list[str]


@dataclass
class ModelMergeReport:
    base_path: str
    source_paths: list[str]
    shared_keys: int
    city_specific_keys: int
    merged_keys: int
    skipped_keys: int
    conflict_ratio: float
    alpha: list[float]
    common_threshold: float
    conflict_threshold: float
    common_aggregation: str
    merge_residual_mode: str
    source_weights: list[float]


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "model_merging checkpoint operations require PyTorch. "
            "Run them in the MARULA training environment where `torch` is installed."
        )


def _clone_value(value: Any) -> Any:
    _require_torch()
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    return value


def load_state_dict_file(path: str | Path, *, map_location: str = "cpu") -> StateDict:
    _require_torch()
    payload = torch.load(Path(path), map_location=map_location)
    if isinstance(payload, dict) and "state_dict" in payload and isinstance(payload["state_dict"], dict):
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported checkpoint payload type: {type(payload)!r}")
    result: StateDict = {}
    for key, value in payload.items():
        if torch.is_tensor(value):
            result[key] = value.detach().cpu()
    if not result:
        raise ValueError(f"No tensor state found in checkpoint: {path}")
    return result


def load_checkpoint_bundle(path: str | Path, *, map_location: str = "cpu") -> tuple[StateDict, dict[str, Any]]:
    _require_torch()
    payload = torch.load(Path(path), map_location=map_location)
    metadata: dict[str, Any] = {}
    if isinstance(payload, dict):
        raw_metadata = payload.get("metadata")
        if isinstance(raw_metadata, dict):
            metadata = dict(raw_metadata)
        state_dict = payload.get("state_dict", payload)
    else:
        state_dict = payload
    if not isinstance(state_dict, dict):
        raise TypeError(f"Unsupported checkpoint payload type: {type(payload)!r}")
    result: StateDict = {}
    for key, value in state_dict.items():
        if torch.is_tensor(value):
            result[key] = value.detach().cpu()
    if not result:
        raise ValueError(f"No tensor state found in checkpoint: {path}")
    return result, metadata


def save_state_dict_file(path: str | Path, state_dict: StateDict, *, metadata: dict[str, Any] | None = None) -> None:
    _require_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"state_dict": state_dict}
    if metadata is not None:
        payload["metadata"] = metadata
    torch.save(payload, path)


def save_partition_file(path: str | Path, partition: KeyPartition) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(partition), indent=2, ensure_ascii=False), encoding="utf-8")


def load_partition_file(path: str | Path) -> KeyPartition:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return KeyPartition(
        shared_keys=list(payload.get("shared_keys", [])),
        city_specific_keys=list(payload.get("city_specific_keys", [])),
        non_float_keys=list(payload.get("non_float_keys", [])),
        missing_or_mismatched_keys=list(payload.get("missing_or_mismatched_keys", [])),
    )


def _is_mergeable_tensor(base: torch.Tensor, other: torch.Tensor) -> bool:
    _require_torch()
    return (
        torch.is_tensor(base)
        and torch.is_tensor(other)
        and base.shape == other.shape
        and torch.is_floating_point(base)
        and torch.is_floating_point(other)
    )


def _pairwise_mean_cosine(vectors: list[torch.Tensor]) -> float | None:
    _require_torch()
    if len(vectors) < 2:
        return None
    scores: list[float] = []
    for idx, left in enumerate(vectors[:-1]):
        left_norm = left.norm()
        if left_norm.item() == 0.0:
            continue
        for right in vectors[idx + 1 :]:
            right_norm = right.norm()
            if right_norm.item() == 0.0:
                continue
            scores.append(float(torch.dot(left, right) / (left_norm * right_norm)))
    if not scores:
        return None
    return float(sum(scores) / len(scores))


def _is_similarity_shared_key(
    key: str,
    *,
    base_state_dict: StateDict,
    state_dicts: list[StateDict],
    shared_similarity_threshold: float,
    min_shared_cities: int,
    task_rms_threshold: float,
) -> bool:
    _require_torch()
    base_tensor = base_state_dict.get(key)
    if base_tensor is None or not torch.is_tensor(base_tensor) or not torch.is_floating_point(base_tensor):
        return False

    active_vectors: list[torch.Tensor] = []
    for state_dict in state_dicts:
        tensor = state_dict.get(key)
        if tensor is None or not _is_mergeable_tensor(base_tensor, tensor):
            return False
        delta = (tensor.to(torch.float32) - base_tensor.to(torch.float32)).reshape(-1)
        rms = float(delta.norm() / max(delta.numel() ** 0.5, 1.0))
        if rms > task_rms_threshold:
            active_vectors.append(delta)

    if not active_vectors:
        return True
    if len(active_vectors) < min_shared_cities:
        return False

    mean_cosine = _pairwise_mean_cosine(active_vectors)
    if mean_cosine is None:
        return False
    return mean_cosine >= shared_similarity_threshold


def infer_key_partition(
    state_dicts: list[StateDict],
    *,
    base_state_dict: StateDict | None = None,
    shared_similarity_threshold: float | None = None,
    min_shared_cities: int = 2,
    task_rms_threshold: float = 0.0,
) -> KeyPartition:
    _require_torch()
    if not state_dicts:
        raise ValueError("state_dicts must not be empty")
    if shared_similarity_threshold is not None:
        if base_state_dict is None:
            raise ValueError("base_state_dict is required when shared_similarity_threshold is set")
        if min_shared_cities < 2:
            raise ValueError("min_shared_cities must be at least 2")
        if task_rms_threshold < 0.0:
            raise ValueError("task_rms_threshold must be non-negative")

    all_keys = sorted(set().union(*(set(state_dict.keys()) for state_dict in state_dicts)))
    shared_keys: list[str] = []
    city_specific_keys: list[str] = []
    non_float_keys: list[str] = []
    missing_or_mismatched_keys: list[str] = []

    for key in all_keys:
        if _is_stateful_buffer_key(key):
            city_specific_keys.append(key)
            continue
        values = [state_dict.get(key) for state_dict in state_dicts]
        present = [value for value in values if value is not None]
        if len(present) != len(state_dicts):
            city_specific_keys.append(key)
            missing_or_mismatched_keys.append(key)
            continue
        if not all(torch.is_tensor(value) for value in present):
            city_specific_keys.append(key)
            non_float_keys.append(key)
            continue
        if not all(torch.is_floating_point(value) for value in present):
            city_specific_keys.append(key)
            non_float_keys.append(key)
            continue
        shapes = {tuple(value.shape) for value in present}
        if len(shapes) == 1:
            if (
                shared_similarity_threshold is not None
                and not _is_similarity_shared_key(
                    key,
                    base_state_dict=base_state_dict,
                    state_dicts=state_dicts,
                    shared_similarity_threshold=shared_similarity_threshold,
                    min_shared_cities=min_shared_cities,
                    task_rms_threshold=task_rms_threshold,
                )
            ):
                city_specific_keys.append(key)
            else:
                shared_keys.append(key)
        else:
            city_specific_keys.append(key)
            missing_or_mismatched_keys.append(key)

    return KeyPartition(
        shared_keys=shared_keys,
        city_specific_keys=city_specific_keys,
        non_float_keys=non_float_keys,
        missing_or_mismatched_keys=missing_or_mismatched_keys,
    )


def select_state_dict_keys(state_dict: StateDict, keys: list[str] | set[str]) -> StateDict:
    selected: StateDict = {}
    keyset = set(keys)
    for key, value in state_dict.items():
        if key in keyset:
            selected[key] = _clone_value(value)
    return selected


def compose_city_checkpoint(shared_state: StateDict, city_state: StateDict, shared_keys: list[str] | set[str]) -> StateDict:
    _require_torch()
    shared_keyset = set(shared_keys)
    composed: StateDict = {key: _clone_value(value) for key, value in city_state.items()}
    for key in shared_keyset:
        if key not in shared_state:
            raise KeyError(f"Shared state is missing required key: {key}")
        shared_value = shared_state[key]
        city_value = city_state.get(key)
        if city_value is not None and not _is_mergeable_tensor(city_value, shared_value):
            raise ValueError(f"Shape mismatch when rebuilding city checkpoint for key {key!r}")
        composed[key] = _clone_value(shared_value)
    return composed


def reconstruct_city_shared_from_sources(
    base: StateDict,
    source_states: list[StateDict],
    source_paths: list[str],
    target_path: str,
    *,
    shared_keys: list[str],
    common_threshold: float = 0.67,
    conflict_threshold: float = 0.34,
    common_aggregation: str = "mean",
    source_weights: list[float] | None = None,
) -> StateDict:
    _require_torch()
    if len(source_states) != len(source_paths):
        raise ValueError("source_states and source_paths must have the same length")

    vectors = [state_dict_task_vector(base, state_dict, keys=shared_keys) for state_dict in source_states]
    common, residuals, _ = decompose_task_vectors(
        vectors,
        common_threshold=common_threshold,
        conflict_threshold=conflict_threshold,
        common_aggregation=common_aggregation,
        source_weights=source_weights,
    )

    try:
        target_index = [str(Path(path).expanduser().resolve()) for path in source_paths].index(str(Path(target_path).expanduser().resolve()))
    except ValueError as exc:
        raise ValueError(f"Target checkpoint {target_path!r} not found in merge sources.") from exc

    reconstructed: StateDict = {}
    shared_keyset = set(shared_keys)
    for key in shared_keyset:
        base_tensor = base.get(key)
        if base_tensor is None or not torch.is_tensor(base_tensor) or not torch.is_floating_point(base_tensor):
            continue
        common_tensor = common.get(key, torch.zeros_like(base_tensor))
        residual_tensor = residuals[target_index].get(key, torch.zeros_like(base_tensor))
        reconstructed[key] = (base_tensor.to(torch.float32) + common_tensor.to(torch.float32) + residual_tensor.to(torch.float32)).to(
            base_tensor.dtype
        )
    return reconstructed


def fedavg_state_dicts(
    state_dicts: list[StateDict],
    weights: list[float] | None = None,
    *,
    keys: list[str] | None = None,
    preserve_other: bool = True,
) -> StateDict:
    _require_torch()
    if not state_dicts:
        raise ValueError("state_dicts must not be empty")
    if weights is None:
        weights = [1.0] * len(state_dicts)
    if len(weights) != len(state_dicts):
        raise ValueError("weights length must match state_dicts length")
    total = float(sum(weights))
    if total == 0.0:
        raise ValueError("weights sum must be non-zero")

    if keys is None:
        base_keys = set(state_dicts[0].keys())
        for state_dict in state_dicts[1:]:
            base_keys &= set(state_dict.keys())
    else:
        base_keys = set(keys)

    merged: StateDict = {}
    if preserve_other:
        merged = {key: _clone_value(value) for key, value in state_dicts[0].items()}
    for key in sorted(base_keys):
        if _is_stateful_buffer_key(key):
            continue
        if not all(key in state_dict for state_dict in state_dicts):
            continue
        tensors = [state_dict[key] for state_dict in state_dicts]
        if not all(_is_mergeable_tensor(tensors[0], tensor) for tensor in tensors[1:]):
            continue
        stacked = torch.stack(
            [tensor.to(torch.float32) * (weight / total) for tensor, weight in zip(tensors, weights)],
            dim=0,
        )
        merged[key] = stacked.sum(dim=0).to(dtype=tensors[0].dtype)
    return merged


def state_dict_task_vector(base: StateDict, target: StateDict, *, keys: list[str] | None = None) -> StateDict:
    _require_torch()
    vector: StateDict = {}
    keyset = set(keys) if keys is not None else None
    for key, base_tensor in base.items():
        if _is_stateful_buffer_key(key):
            continue
        if keyset is not None and key not in keyset:
            continue
        target_tensor = target.get(key)
        if target_tensor is None:
            continue
        if not _is_mergeable_tensor(base_tensor, target_tensor):
            continue
        vector[key] = (target_tensor.to(torch.float32) - base_tensor.to(torch.float32)).to(base_tensor.dtype)
    return vector


def task_arithmetic_merge(
    base: StateDict,
    task_vectors: list[StateDict],
    *,
    alpha: list[float] | None = None,
    keys: list[str] | None = None,
    preserve_other: bool = False,
) -> StateDict:
    _require_torch()
    if not task_vectors:
        raise ValueError("task_vectors must not be empty")
    if alpha is None:
        alpha = [1.0] * len(task_vectors)
    if len(alpha) != len(task_vectors):
        raise ValueError("alpha length must match task_vectors length")

    merged: StateDict = {}
    if preserve_other:
        merged = {key: _clone_value(value) for key, value in base.items()}
    keyspace = sorted(set(keys) if keys is not None else set().union(*(set(vec.keys()) for vec in task_vectors)))
    for key in keyspace:
        if _is_stateful_buffer_key(key):
            continue
        base_tensor = base.get(key)
        if base_tensor is None or not torch.is_tensor(base_tensor) or not torch.is_floating_point(base_tensor):
            continue
        update = torch.zeros_like(base_tensor, dtype=torch.float32)
        found = False
        for idx, vector in enumerate(task_vectors):
            if key not in vector:
                continue
            if not _is_mergeable_tensor(base_tensor, vector[key]):
                continue
            update = update + float(alpha[idx]) * vector[key].to(torch.float32)
            found = True
        if found:
            merged[key] = (base_tensor.to(torch.float32) + update).to(base_tensor.dtype)
    return merged


def ties_merge(
    base: StateDict,
    task_vectors: list[StateDict],
    *,
    keys: list[str] | None = None,
    trim_density: float = 0.2,
    scale: float = 1.0,
    dare_drop_rate: float = 0.0,
    seed: int = 2025,
    preserve_other: bool = False,
) -> tuple[StateDict, dict[str, float | int]]:
    """Merge task vectors with the TIES trim-elect-disjoint procedure.

    DARE is enabled by setting ``dare_drop_rate`` above zero. Dropped updates
    are rescaled before TIES so the expected task-vector magnitude is retained.
    """

    _require_torch()
    if not task_vectors:
        raise ValueError("task_vectors must not be empty")
    if not 0.0 < trim_density <= 1.0:
        raise ValueError("trim_density must be in (0, 1]")
    if not 0.0 <= dare_drop_rate < 1.0:
        raise ValueError("dare_drop_rate must be in [0, 1)")

    requested_keys = set(keys) if keys is not None else set.intersection(*(set(vector) for vector in task_vectors))
    mergeable_keys = [
        key
        for key in sorted(requested_keys)
        if not _is_stateful_buffer_key(key)
        and key in base
        and all(key in vector and _is_mergeable_tensor(base[key], vector[key]) for vector in task_vectors)
    ]
    if not mergeable_keys:
        raise ValueError("No mergeable task-vector keys were found for TIES")

    shapes = [base[key].shape for key in mergeable_keys]
    sizes = [base[key].numel() for key in mergeable_keys]
    flattened = torch.stack(
        [torch.cat([vector[key].to(torch.float32).reshape(-1) for key in mergeable_keys]) for vector in task_vectors],
        dim=0,
    )

    if dare_drop_rate > 0.0:
        generator = torch.Generator(device=flattened.device)
        generator.manual_seed(seed)
        keep_probability = 1.0 - dare_drop_rate
        keep_mask = torch.rand(flattened.shape, generator=generator, device=flattened.device) < keep_probability
        flattened = torch.where(keep_mask, flattened / keep_probability, torch.zeros_like(flattened))

    keep_count = max(1, int(round(flattened.shape[1] * trim_density)))
    if keep_count < flattened.shape[1]:
        thresholds = torch.topk(flattened.abs(), k=keep_count, dim=1).values[:, -1:]
        flattened = torch.where(flattened.abs() >= thresholds, flattened, torch.zeros_like(flattened))

    elected_sign = torch.sign(flattened.sum(dim=0))
    sign_matches = (torch.sign(flattened) == elected_sign.unsqueeze(0)) & (flattened != 0)
    matching_count = sign_matches.sum(dim=0)
    disjoint_sum = torch.where(sign_matches, flattened, torch.zeros_like(flattened)).sum(dim=0)
    merged_vector = torch.where(
        matching_count > 0,
        disjoint_sum / matching_count.clamp_min(1).to(torch.float32),
        torch.zeros_like(disjoint_sum),
    )

    merged: StateDict = {}
    if preserve_other:
        merged = {key: _clone_value(value) for key, value in base.items()}
    offset = 0
    for key, shape, size in zip(mergeable_keys, shapes, sizes):
        update = merged_vector[offset : offset + size].reshape(shape)
        merged[key] = (base[key].to(torch.float32) + float(scale) * update).to(base[key].dtype)
        offset += size

    stats: dict[str, float | int] = {
        "merged_keys": len(mergeable_keys),
        "merged_coordinates": int(merged_vector.numel()),
        "nonzero_coordinates": int((merged_vector != 0).sum().item()),
        "trim_density": float(trim_density),
        "scale": float(scale),
        "dare_drop_rate": float(dare_drop_rate),
        "seed": int(seed),
    }
    return merged, stats


def _vector_stack(task_vectors: list[StateDict], key: str) -> torch.Tensor | None:
    _require_torch()
    tensors = [vector[key] for vector in task_vectors if key in vector]
    if not tensors:
        return None
    return torch.stack([tensor.to(torch.float32) for tensor in tensors], dim=0)


def _resolve_source_weights(source_weights: list[float] | None, expected: int) -> list[float]:
    if source_weights is None:
        return [1.0] * expected
    if len(source_weights) != expected:
        raise ValueError("source_weights length must match task_vectors length")
    normalized = [float(value) for value in source_weights]
    if any(value < 0.0 for value in normalized):
        raise ValueError("source_weights must be non-negative")
    if sum(normalized) == 0.0:
        raise ValueError("source_weights sum must be non-zero")
    return normalized


def _masked_support_midpoint(stacked: torch.Tensor, support_mask: torch.Tensor) -> torch.Tensor:
    _require_torch()
    fill = torch.full_like(stacked, float("inf"))
    supported = torch.where(support_mask, stacked, fill)
    sorted_vals, _ = torch.sort(supported, dim=0)
    counts = support_mask.sum(dim=0, dtype=torch.long)
    lo_index = ((counts - 1).clamp_min(0) // 2).unsqueeze(0)
    hi_index = (counts // 2).unsqueeze(0)
    lo = torch.gather(sorted_vals, 0, lo_index).squeeze(0)
    hi = torch.gather(sorted_vals, 0, hi_index).squeeze(0)
    return 0.5 * (lo + hi)


def decompose_task_vectors(
    task_vectors: list[StateDict],
    *,
    common_threshold: float = 0.67,
    conflict_threshold: float = 0.34,
    common_aggregation: str = "mean",
    source_weights: list[float] | None = None,
    zero_eps: float = 1e-8,
) -> tuple[StateDict, list[StateDict], dict[str, float]]:
    _require_torch()
    if not task_vectors:
        raise ValueError("task_vectors must not be empty")
    resolved_source_weights = _resolve_source_weights(source_weights, len(task_vectors))

    all_keys = sorted(set.intersection(*(set(vector.keys()) for vector in task_vectors)))
    common: StateDict = {}
    residuals: list[StateDict] = [{} for _ in task_vectors]
    conflict_counts = 0
    common_counts = 0
    unique_counts = 0
    total_counts = 0

    for key in all_keys:
        stacked = _vector_stack(task_vectors, key)
        if stacked is None:
            continue
        weight_tensor = torch.tensor(
            resolved_source_weights,
            dtype=torch.float32,
            device=stacked.device,
        ).view(len(task_vectors), *([1] * (stacked.dim() - 1)))
        active_mask = stacked.abs() > zero_eps
        positive_mask = stacked > zero_eps
        negative_mask = stacked < -zero_eps
        active_counts = active_mask.sum(dim=0)
        positive_weight = (positive_mask.to(torch.float32) * weight_tensor).sum(dim=0)
        negative_weight = (negative_mask.to(torch.float32) * weight_tensor).sum(dim=0)
        active_weight = (active_mask.to(torch.float32) * weight_tensor).sum(dim=0)
        majority_is_positive = positive_weight >= negative_weight
        majority_weight = torch.where(majority_is_positive, positive_weight, negative_weight)
        agreement = torch.zeros_like(active_counts, dtype=torch.float32)
        nonzero_locations = active_weight > 0
        agreement = torch.where(
            nonzero_locations,
            majority_weight / active_weight.clamp_min(zero_eps),
            agreement,
        )

        common_mask = (active_counts >= 2) & (majority_weight > 0.0) & (agreement >= common_threshold)
        unique_mask = active_counts == 1
        conflict_mask = (active_counts >= 2) & (~common_mask)

        majority_support = torch.where(
            majority_is_positive.unsqueeze(0),
            positive_mask,
            negative_mask,
        )
        support_count = majority_support.sum(dim=0).clamp_min(1)
        if common_aggregation == "mean":
            weighted_support = majority_support.to(stacked.dtype) * weight_tensor
            support_weight = weighted_support.sum(dim=0).clamp_min(zero_eps)
            common_sum = (stacked * weighted_support).sum(dim=0)
            common_value = common_sum / support_weight
        elif common_aggregation == "median":
            common_value = _masked_support_midpoint(stacked, majority_support)
        else:
            raise ValueError(f"Unsupported common aggregation: {common_aggregation!r}")
        common_tensor = torch.where(common_mask, common_value, torch.zeros_like(common_value))
        common[key] = common_tensor.to(task_vectors[0][key].dtype)

        for idx, vector in enumerate(stacked):
            residual = torch.zeros_like(vector)
            supported_common = common_mask & majority_support[idx]
            residual = torch.where(supported_common, vector - common_tensor, residual)
            residual = torch.where(unique_mask & active_mask[idx], vector, residual)
            residuals[idx][key] = residual.to(task_vectors[0][key].dtype)

        conflict_counts += int(conflict_mask.sum().item())
        common_counts += int(common_mask.sum().item())
        unique_counts += int(unique_mask.sum().item())
        total_counts += int(conflict_mask.numel())

    stats = {
        "conflict_ratio": float(conflict_counts / total_counts) if total_counts else 0.0,
        "common_ratio": float(common_counts / total_counts) if total_counts else 0.0,
        "unique_ratio": float(unique_counts / total_counts) if total_counts else 0.0,
        "common_threshold": float(common_threshold),
        "conflict_threshold": float(conflict_threshold),
        "common_aggregation": common_aggregation,
        "source_weights": [float(value) for value in resolved_source_weights],
        "zero_eps": float(zero_eps),
    }
    return common, residuals, stats


def merge_task_vectors(
    base: StateDict,
    task_vectors: list[StateDict],
    *,
    alpha: list[float] | None = None,
    common_threshold: float = 0.67,
    conflict_threshold: float = 0.34,
    common_aggregation: str = "mean",
    merge_residual_mode: str = "supported",
    source_weights: list[float] | None = None,
    keys: list[str] | None = None,
    preserve_other: bool = False,
) -> tuple[StateDict, ModelMergeReport]:
    _require_torch()
    if not task_vectors:
        raise ValueError("task_vectors must not be empty")
    if alpha is None:
        alpha = [1.0] * len(task_vectors)
    if len(alpha) != len(task_vectors):
        raise ValueError("alpha length must match task_vectors length")
    resolved_source_weights = _resolve_source_weights(source_weights, len(task_vectors))

    common, residuals, stats = decompose_task_vectors(
        task_vectors,
        common_threshold=common_threshold,
        conflict_threshold=conflict_threshold,
        common_aggregation=common_aggregation,
        source_weights=resolved_source_weights,
    )

    merged: StateDict = {}
    if preserve_other:
        merged = {key: _clone_value(value) for key, value in base.items()}
    keys_to_process = sorted(set(keys) if keys is not None else set(base.keys()))
    merged_keys = 0
    skipped_keys = 0
    for key in keys_to_process:
        if _is_stateful_buffer_key(key):
            skipped_keys += 1
            continue
        base_tensor = base.get(key)
        if base_tensor is None or not torch.is_tensor(base_tensor) or not torch.is_floating_point(base_tensor):
            skipped_keys += 1
            continue
        if key not in common:
            skipped_keys += 1
            continue
        update = common[key].to(torch.float32)
        stacked = None
        unique_coordinate_mask = None
        if merge_residual_mode == "unique_only":
            stacked = _vector_stack(task_vectors, key)
            if stacked is not None:
                unique_coordinate_mask = (stacked.abs() > 1e-8).sum(dim=0) == 1
        for idx, residual in enumerate(residuals):
            if key in residual:
                residual_value = residual[key].to(torch.float32)
                residual_scale = float(alpha[idx]) * float(resolved_source_weights[idx])
                if merge_residual_mode == "supported":
                    update = update + residual_scale * residual_value
                elif merge_residual_mode == "unique_only":
                    if unique_coordinate_mask is None:
                        continue
                    if unique_coordinate_mask.any():
                        update = update + residual_scale * torch.where(
                            unique_coordinate_mask,
                            residual_value,
                            torch.zeros_like(residual_value),
                        )
                else:
                    raise ValueError(f"Unsupported merge residual mode: {merge_residual_mode!r}")
        merged[key] = (base_tensor.to(torch.float32) + update).to(base_tensor.dtype)
        merged_keys += 1

    shared_count = len(keys_to_process)
    city_specific_count = max(len(base.keys()) - shared_count, 0)
    report = ModelMergeReport(
        base_path="",
        source_paths=[],
        shared_keys=shared_count,
        city_specific_keys=city_specific_count,
        merged_keys=merged_keys,
        skipped_keys=skipped_keys,
        conflict_ratio=stats["conflict_ratio"],
        alpha=[float(value) for value in alpha],
        common_threshold=common_threshold,
        conflict_threshold=conflict_threshold,
        common_aggregation=common_aggregation,
        merge_residual_mode=merge_residual_mode,
        source_weights=[float(value) for value in resolved_source_weights],
    )
    return merged, report


def subtract_task_vector(
    merged: StateDict,
    base: StateDict,
    target: StateDict,
    *,
    beta: float = 1.0,
    keys: list[str] | None = None,
    preserve_other: bool = False,
) -> StateDict:
    _require_torch()
    removal = state_dict_task_vector(base, target, keys=keys)
    restored: StateDict = {}
    if preserve_other:
        restored = {key: _clone_value(value) for key, value in merged.items()}
    for key, merged_tensor in merged.items():
        if _is_stateful_buffer_key(key):
            continue
        if keys is not None and key not in set(keys):
            continue
        if key in removal and _is_mergeable_tensor(merged_tensor, removal[key]):
            restored[key] = (merged_tensor.to(torch.float32) - float(beta) * removal[key].to(torch.float32)).to(merged_tensor.dtype)
    return restored


