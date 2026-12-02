from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an isolated STFACH workspace for PEMS07 component sources.")
    parser.add_argument("--source-repo", required=True, type=Path)
    parser.add_argument("--component-data-root", required=True, type=Path)
    parser.add_argument("--component-manifest", required=True, type=Path)
    parser.add_argument("--output-repo", required=True, type=Path)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    if args.output_repo.exists():
        raise FileExistsError(f"Refusing to overwrite STFACH component workspace: {args.output_repo}")
    temp = args.output_repo.with_name(f".{args.output_repo.name}.tmp.{os.getpid()}")
    temp.mkdir(parents=True)
    for directory in ("controldiffeq", "lib", "model"):
        shutil.copytree(args.source_repo / directory, temp / directory)
    data_prepare = temp / "lib" / "data_prepare.py"
    data_prepare_text = data_prepare.read_text(encoding="utf-8")
    old_lazy = 'lazy_coeff_datasets = {"PEMS07"}\n\n    if dataset in lazy_coeff_datasets:'
    new_lazy = 'lazy_coeff_dataset = dataset == "PEMS07" or dataset.startswith("PEMS07C")\n\n    if lazy_coeff_dataset:'
    if old_lazy not in data_prepare_text:
        raise ValueError("Could not register lazy CDE coefficients for PEMS07 component datasets")
    data_prepare.write_text(data_prepare_text.replace(old_lazy, new_lazy, 1), encoding="utf-8")
    for name in ("README.md", "LICENSE", "req.txt"):
        if (args.source_repo / name).exists():
            shutil.copyfile(args.source_repo / name, temp / name)
    (temp / "data").mkdir()
    (temp / "runs").mkdir()
    (temp / "finetune_his").mkdir()
    suite = json.loads(args.component_manifest.read_text(encoding="utf-8"))
    with (args.source_repo / "model" / "STFACH.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    base = config["PEMS07"]
    source_records = []
    for source in suite["unique_sources"]:
        name = source["source_name"]
        dataset_dir = args.component_data_root / name
        if not (dataset_dir / f"{name}.dyna").is_file():
            raise FileNotFoundError(dataset_dir / f"{name}.dyna")
        (temp / "data" / name).symlink_to(dataset_dir, target_is_directory=True)
        entry = json.loads(json.dumps(base))
        entry["num_nodes"] = int(source["node_count"])
        entry["batch_size"] = 8
        entry["model_args"]["num_nodes"] = int(source["node_count"])
        config[name] = entry
        history_source = args.source_repo / "finetune_his" / "PEMS07_final_best_hisweight.npy"
        history_target = temp / "finetune_his" / f"{name}_final_best_hisweight.npy"
        shutil.copyfile(history_source, history_target)
        source_records.append(
            {
                "source_name": name,
                "node_count": source["node_count"],
                "data_dir": str(dataset_dir.resolve()),
                "history_weight_source": str(history_source.resolve()),
                "history_weight_sha256": sha256_file(history_target),
                "batch_size": 8,
                "max_epochs": entry["max_epochs"],
                "early_stop": entry["early_stop"],
            }
        )
    with (temp / "model" / "STFACH.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    manifest = {
        "status": "normal",
        "source_repo": str(args.source_repo.resolve()),
        "component_data_root": str(args.component_data_root.resolve()),
        "component_manifest": str(args.component_manifest.resolve()),
        "protocol": "PEMS07 architecture and training schedule; batch_size=8 resource setting; source-specific node count",
        "lazy_cde_coefficients": "enabled for PEMS07 and PEMS07C* datasets to bound memory",
        "sources": source_records,
        "yaml_sha256": sha256_file(temp / "model" / "STFACH.yaml"),
    }
    (temp / "workspace_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temp.replace(args.output_repo)
    print(json.dumps({"status": "normal", "output": str(args.output_repo), "sources": len(source_records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


