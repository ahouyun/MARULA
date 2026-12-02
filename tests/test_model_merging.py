from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import torch
except ModuleNotFoundError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from model_merging.task_vectors import (
    compose_city_checkpoint,
    reconstruct_city_shared_from_sources,
    decompose_task_vectors,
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


@unittest.skipIf(torch is None, "torch is required for checkpoint merge tests")
class ModelMergingTests(unittest.TestCase):
    def test_infer_partition_separates_city_specific_shapes(self) -> None:
        a = {"shared": torch.ones(2), "city": torch.ones(3)}
        b = {"shared": torch.zeros(2), "city": torch.zeros(5)}
        partition = infer_key_partition([a, b])
        self.assertIn("shared", partition.shared_keys)
        self.assertIn("city", partition.city_specific_keys)

    def test_infer_partition_can_demote_low_similarity_keys_with_base_reference(self) -> None:
        base = {
            "shared_like": torch.tensor([0.0, 0.0]),
            "city_like": torch.tensor([0.0, 0.0]),
            "near_zero": torch.tensor([0.0, 0.0]),
        }
        a = {
            "shared_like": torch.tensor([1.0, 1.0]),
            "city_like": torch.tensor([1.0, 0.0]),
            "near_zero": torch.tensor([0.0, 0.0]),
        }
        b = {
            "shared_like": torch.tensor([2.0, 2.0]),
            "city_like": torch.tensor([0.0, 1.0]),
            "near_zero": torch.tensor([0.0, 0.0]),
        }
        c = {
            "shared_like": torch.tensor([3.0, 3.0]),
            "city_like": torch.tensor([-1.0, 0.0]),
            "near_zero": torch.tensor([0.0, 0.0]),
        }
        partition = infer_key_partition(
            [a, b, c],
            base_state_dict=base,
            shared_similarity_threshold=0.6,
            min_shared_cities=2,
            task_rms_threshold=1e-8,
        )
        self.assertIn("shared_like", partition.shared_keys)
        self.assertIn("near_zero", partition.shared_keys)
        self.assertIn("city_like", partition.city_specific_keys)

    def test_fedavg_state_dicts_averages_selected_shared_keys(self) -> None:
        a = {"shared": torch.tensor([1.0, 3.0]), "city": torch.tensor([2.0, 4.0, 6.0])}
        b = {"shared": torch.tensor([3.0, 5.0]), "city": torch.tensor([9.0, 9.0, 9.0])}
        merged = fedavg_state_dicts([a, b], keys=["shared"], preserve_other=False)
        self.assertTrue(torch.allclose(merged["shared"], torch.tensor([2.0, 4.0])))
        self.assertNotIn("city", merged)

    def test_task_arithmetic_and_unlearning_round_trip_on_shared_keys(self) -> None:
        base = {"shared": torch.tensor([1.0, 2.0]), "city": torch.tensor([5.0, 6.0, 7.0])}
        city = {"shared": torch.tensor([2.5, 1.0]), "city": torch.tensor([1.0, 1.0, 1.0])}

        vector = state_dict_task_vector(base, city, keys=["shared"])
        merged = task_arithmetic_merge(base, [vector], alpha=[1.0], keys=["shared"], preserve_other=False)
        restored = subtract_task_vector(merged, base, city, beta=1.0, keys=["shared"], preserve_other=False)
        self.assertTrue(torch.allclose(merged["shared"], city["shared"]))
        self.assertTrue(torch.allclose(restored["shared"], base["shared"]))

    def test_ties_merge_elects_aggregate_sign(self) -> None:
        base = {"shared": torch.zeros(4)}
        vectors = [
            {"shared": torch.tensor([1.0, -2.0, 0.5, 0.0])},
            {"shared": torch.tensor([3.0, 4.0, 0.5, 0.0])},
            {"shared": torch.tensor([-8.0, 6.0, -0.5, 0.0])},
        ]
        merged, stats = ties_merge(base, vectors, keys=["shared"], trim_density=1.0)
        self.assertTrue(torch.allclose(merged["shared"], torch.tensor([-8.0, 5.0, 0.5, 0.0])))
        self.assertEqual(stats["merged_keys"], 1)

    def test_dare_ties_is_deterministic_for_a_fixed_seed(self) -> None:
        base = {"shared": torch.zeros(20)}
        vectors = [{"shared": torch.arange(20, dtype=torch.float32)} for _ in range(3)]
        left, _ = ties_merge(base, vectors, keys=["shared"], trim_density=0.5, dare_drop_rate=0.5, seed=7)
        right, _ = ties_merge(base, vectors, keys=["shared"], trim_density=0.5, dare_drop_rate=0.5, seed=7)
        self.assertTrue(torch.equal(left["shared"], right["shared"]))

    def test_decompose_filters_conflicting_coordinates(self) -> None:
        v1 = {"shared": torch.tensor([1.0, 2.0, -1.0])}
        v2 = {"shared": torch.tensor([1.1, 1.9, 1.0])}
        v3 = {"shared": torch.tensor([0.9, 2.1, 1.0])}

        common, residuals, stats = decompose_task_vectors([v1, v2, v3], common_threshold=0.66, conflict_threshold=0.34)
        self.assertIn("shared", common)
        self.assertEqual(len(residuals), 3)
        self.assertIn("conflict_ratio", stats)

    def test_decompose_preserves_single_city_update_with_zero_reference_vectors(self) -> None:
        base = {"shared": torch.tensor([0.0])}
        vectors = [
            {"shared": torch.tensor([0.0])},
            {"shared": torch.tensor([0.0])},
            {"shared": torch.tensor([5.0])},
        ]
        merged, _ = merge_task_vectors(base, vectors, keys=["shared"], common_threshold=0.67, conflict_threshold=0.34)
        self.assertTrue(torch.allclose(merged["shared"], torch.tensor([5.0])))

    def test_decompose_does_not_cancel_two_city_shared_signal_when_first_vector_is_zero(self) -> None:
        base = {"shared": torch.tensor([0.0])}
        vectors = [
            {"shared": torch.tensor([0.0])},
            {"shared": torch.tensor([2.0])},
            {"shared": torch.tensor([4.0])},
        ]
        merged, _ = merge_task_vectors(base, vectors, keys=["shared"], common_threshold=0.67, conflict_threshold=0.34)
        self.assertTrue(torch.allclose(merged["shared"], torch.tensor([3.0])))

    def test_robust_merge_dampens_same_sign_outlier_without_losing_unique_signal(self) -> None:
        base = {"shared": torch.tensor([0.0, 0.0])}
        vectors = [
            {"shared": torch.tensor([1.0, 0.0])},
            {"shared": torch.tensor([2.0, 0.0])},
            {"shared": torch.tensor([10.0, 5.0])},
        ]
        merged_default, _ = merge_task_vectors(base, vectors, keys=["shared"])
        merged_robust, _ = merge_task_vectors(
            base,
            vectors,
            keys=["shared"],
            common_aggregation="median",
            merge_residual_mode="unique_only",
        )
        self.assertTrue(torch.allclose(merged_default["shared"], torch.tensor([13.0 / 3.0, 5.0]), atol=1e-6))
        self.assertTrue(torch.allclose(merged_robust["shared"], torch.tensor([2.0, 5.0]), atol=1e-6))

    def test_merge_task_vectors_returns_shared_report(self) -> None:
        base = {"shared": torch.tensor([1.0, 2.0]), "city": torch.tensor([1.0, 1.0, 1.0])}
        task1 = {"shared": torch.tensor([1.0, 1.0])}
        task2 = {"shared": torch.tensor([-0.5, 3.0])}
        merged, report = merge_task_vectors(base, [task1, task2], keys=["shared"])
        self.assertIn("shared", merged)
        self.assertEqual(report.shared_keys, 1)
        self.assertGreaterEqual(report.merged_keys, 1)

    def test_compose_city_checkpoint_restores_city_specific_weights(self) -> None:
        shared = {"shared": torch.tensor([9.0, 8.0])}
        city = {"shared": torch.tensor([1.0, 2.0]), "city": torch.tensor([3.0, 4.0, 5.0])}
        rebuilt = compose_city_checkpoint(shared, city, ["shared"])
        self.assertTrue(torch.allclose(rebuilt["shared"], shared["shared"]))
        self.assertTrue(torch.allclose(rebuilt["city"], city["city"]))

    def test_reconstruct_city_shared_from_sources_restores_target_shared_when_signs_agree(self) -> None:
        base = {"shared": torch.tensor([0.0, 0.0])}
        city_a = {"shared": torch.tensor([1.0, 2.0])}
        city_b = {"shared": torch.tensor([2.0, 3.0])}
        city_c = {"shared": torch.tensor([4.0, 5.0])}
        rebuilt_shared = reconstruct_city_shared_from_sources(
            base,
            [city_a, city_b, city_c],
            ["a.pt", "b.pt", "c.pt"],
            "a.pt",
            shared_keys=["shared"],
        )
        self.assertTrue(torch.allclose(rebuilt_shared["shared"], city_a["shared"]))

    def test_reconstruct_city_shared_from_sources_restores_target_with_median_common_aggregation(self) -> None:
        base = {"shared": torch.tensor([0.0])}
        city_a = {"shared": torch.tensor([1.0])}
        city_b = {"shared": torch.tensor([2.0])}
        city_c = {"shared": torch.tensor([10.0])}
        rebuilt_shared = reconstruct_city_shared_from_sources(
            base,
            [city_a, city_b, city_c],
            ["a.pt", "b.pt", "c.pt"],
            "c.pt",
            shared_keys=["shared"],
            common_aggregation="median",
        )
        self.assertTrue(torch.allclose(rebuilt_shared["shared"], city_c["shared"]))

    def test_partition_file_round_trip(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "partition.json"
            partition = infer_key_partition([
                {"shared": torch.ones(2), "city": torch.ones(3)},
                {"shared": torch.zeros(2), "city": torch.zeros(5)},
            ])
            save_partition_file(path, partition)
            loaded = load_partition_file(path)
            self.assertEqual(partition.shared_keys, loaded.shared_keys)
            self.assertEqual(partition.city_specific_keys, loaded.city_specific_keys)

    def test_checkpoint_round_trip(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.pt"
            state = {"shared": torch.tensor([1.0, 2.0]), "city": torch.tensor([3.0, 4.0, 5.0])}
            save_state_dict_file(path, state, metadata={"kind": "test"})
            loaded = load_state_dict_file(path)
            self.assertTrue(torch.allclose(loaded["shared"], state["shared"]))
            self.assertTrue(torch.allclose(loaded["city"], state["city"]))
            _, metadata = load_checkpoint_bundle(path)
            self.assertEqual(metadata["kind"], "test")

    def test_cli_unlearn_recomputes_from_retained_sources_for_merge_operator(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            code_root = Path(__file__).resolve().parents[1] / "code"
            base_path = root / "base.pt"
            city_a_path = root / "city_a.pt"
            city_b_path = root / "city_b.pt"
            city_c_path = root / "city_c.pt"
            partition_path = root / "partition.json"
            merged_path = root / "merged.pt"
            output_path = root / "unlearned.pt"

            base = {"shared": torch.tensor([0.0]), "city": torch.tensor([9.0])}
            city_a = {"shared": torch.tensor([0.0]), "city": torch.tensor([1.0])}
            city_b = {"shared": torch.tensor([2.0]), "city": torch.tensor([2.0])}
            city_c = {"shared": torch.tensor([4.0]), "city": torch.tensor([3.0])}
            partition = infer_key_partition([city_a, city_b, city_c])

            save_state_dict_file(base_path, base)
            save_state_dict_file(city_a_path, city_a)
            save_state_dict_file(city_b_path, city_b)
            save_state_dict_file(city_c_path, city_c)
            save_partition_file(partition_path, partition)

            merged, report = merge_task_vectors(
                base,
                [
                    state_dict_task_vector(base, city_a, keys=partition.shared_keys),
                    state_dict_task_vector(base, city_b, keys=partition.shared_keys),
                    state_dict_task_vector(base, city_c, keys=partition.shared_keys),
                ],
                keys=partition.shared_keys,
            )
            save_state_dict_file(
                merged_path,
                merged,
                metadata={
                    "command": "merge",
                    "base": str(base_path),
                    "inputs": [str(city_a_path), str(city_b_path), str(city_c_path)],
                    "shared_only": True,
                    "report": report.__dict__,
                },
            )

            env = dict(os.environ)
            env["PYTHONPATH"] = str(code_root)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "model_merging.cli",
                    "unlearn",
                    "--merged",
                    str(merged_path),
                    "--base",
                    str(base_path),
                    "--target",
                    str(city_c_path),
                    "--partition-json",
                    str(partition_path),
                    "--output",
                    str(output_path),
                ],
                check=True,
                cwd=code_root.parent,
                env=env,
            )

            restored = load_state_dict_file(output_path)
            expected, _ = merge_task_vectors(
                base,
                [
                    state_dict_task_vector(base, city_a, keys=partition.shared_keys),
                    state_dict_task_vector(base, city_b, keys=partition.shared_keys),
                ],
                keys=partition.shared_keys,
            )
            self.assertTrue(torch.allclose(restored["shared"], expected["shared"]))

    def test_cli_rebuild_city_reconstructs_retained_shared_after_unlearn(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            code_root = Path(__file__).resolve().parents[1] / "code"
            base_path = root / "base.pt"
            city_a_path = root / "city_a.pt"
            city_b_path = root / "city_b.pt"
            city_c_path = root / "city_c.pt"
            partition_path = root / "partition.json"
            unlearned_path = root / "unlearned.pt"
            rebuilt_path = root / "rebuilt_a.pt"

            base = {"shared": torch.tensor([0.0, 0.0]), "city": torch.tensor([9.0])}
            city_a = {"shared": torch.tensor([1.0, 3.0]), "city": torch.tensor([1.0])}
            city_b = {"shared": torch.tensor([3.0, 5.0]), "city": torch.tensor([2.0])}
            city_c = {"shared": torch.tensor([10.0, 10.0]), "city": torch.tensor([3.0])}
            partition = infer_key_partition([city_a, city_b, city_c])

            save_state_dict_file(base_path, base)
            save_state_dict_file(city_a_path, city_a)
            save_state_dict_file(city_b_path, city_b)
            save_state_dict_file(city_c_path, city_c)
            save_partition_file(partition_path, partition)

            retained_merge, report = merge_task_vectors(
                base,
                [
                    state_dict_task_vector(base, city_a, keys=partition.shared_keys),
                    state_dict_task_vector(base, city_b, keys=partition.shared_keys),
                ],
                keys=partition.shared_keys,
            )
            save_state_dict_file(
                unlearned_path,
                retained_merge,
                metadata={
                    "command": "unlearn",
                    "base": str(base_path),
                    "target": str(city_c_path),
                    "retained_inputs": [str(city_a_path), str(city_b_path)],
                    "shared_only": True,
                    "report": report.__dict__,
                },
            )

            env = dict(os.environ)
            env["PYTHONPATH"] = str(code_root)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "model_merging.cli",
                    "rebuild-city",
                    "--merged-shared",
                    str(unlearned_path),
                    "--city-checkpoint",
                    str(city_a_path),
                    "--partition-json",
                    str(partition_path),
                    "--output",
                    str(rebuilt_path),
                ],
                check=True,
                cwd=code_root.parent,
                env=env,
            )

            rebuilt = load_state_dict_file(rebuilt_path)
            self.assertTrue(torch.allclose(rebuilt["shared"], city_a["shared"]))
            self.assertTrue(torch.allclose(rebuilt["city"], city_a["city"]))

    def test_cli_rebuild_city_does_not_reintroduce_decomposition_after_task_arithmetic_unlearn(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            code_root = Path(__file__).resolve().parents[1] / "code"
            city_path = root / "city.pt"
            partition_path = root / "partition.json"
            unlearned_path = root / "unlearned.pt"
            rebuilt_path = root / "rebuilt.pt"

            city = {"shared": torch.tensor([9.0]), "city": torch.tensor([3.0])}
            other_city = {"shared": torch.tensor([8.0]), "city": torch.tensor([4.0, 5.0])}
            unlearned = {"shared": torch.tensor([2.0])}
            partition = infer_key_partition([city, other_city])

            save_state_dict_file(city_path, city)
            save_partition_file(partition_path, partition)
            save_state_dict_file(
                unlearned_path,
                unlearned,
                metadata={
                    "command": "unlearn",
                    "source_merge_command": "task-arithmetic",
                    "base": str(root / "base.pt"),
                    "retained_inputs": [str(city_path)],
                    "shared_only": True,
                },
            )

            env = dict(os.environ)
            env["PYTHONPATH"] = str(code_root)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "model_merging.cli",
                    "rebuild-city",
                    "--merged-shared",
                    str(unlearned_path),
                    "--city-checkpoint",
                    str(city_path),
                    "--partition-json",
                    str(partition_path),
                    "--output",
                    str(rebuilt_path),
                ],
                check=True,
                cwd=code_root.parent,
                env=env,
            )

            rebuilt, metadata = load_checkpoint_bundle(rebuilt_path)
            self.assertTrue(torch.allclose(rebuilt["shared"], unlearned["shared"]))
            self.assertTrue(torch.allclose(rebuilt["city"], city["city"]))
            self.assertEqual(metadata["rebuild_operator"], "direct_shared_swap")


if __name__ == "__main__":
    unittest.main()


