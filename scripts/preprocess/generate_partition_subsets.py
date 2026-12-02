from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all non-empty shared-key subsets from one partition.")
    parser.add_argument("--partition", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.partition.read_text(encoding="utf-8"))
    shared = sorted(payload.get("shared_keys", []))
    if not shared:
        raise ValueError("partition has no shared keys")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for size in range(1, len(shared) + 1):
        for index, subset in enumerate(itertools.combinations(shared, size), start=1):
            tag = f"shared_{size}_{index}"
            selected = set(subset)
            output = {
                "shared_keys": list(subset),
                "city_specific_keys": sorted(set(payload.get("city_specific_keys", [])).union(set(shared).difference(selected))),
                "non_float_keys": list(payload.get("non_float_keys", [])),
                "missing_or_mismatched_keys": list(payload.get("missing_or_mismatched_keys", [])),
            }
            path = args.output_dir / f"{tag}.json"
            path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
            manifest.append({"tag": tag, "shared_keys": list(subset), "partition": str(path)})
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(args.output_dir / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


