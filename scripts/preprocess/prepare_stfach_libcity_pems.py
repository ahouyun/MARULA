from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


DATASETS = ("PEMS03", "PEMS04", "PEMS07", "PEMS08")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert local PEMS arrays into LibCity-style STFACH inputs.")
    parser.add_argument("--source-root", required=True, help="Root directory containing raw PEMS03/04/07/08 folders.")
    parser.add_argument("--output-root", required=True, help="Output directory for LibCity-style STFACH datasets.")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument(
        "--start-timestamp",
        default="2018-01-01 00:00:00",
        help="Synthetic regular timeline start used for .dyna generation.",
    )
    parser.add_argument("--freq-minutes", type=int, default=5, help="Sampling interval in minutes.")
    parser.add_argument("--node-chunk-size", type=int, default=16, help="How many sensors to stream per .dyna write chunk.")
    return parser


def load_values(source_dir: Path, dataset: str) -> tuple[np.ndarray, dict[str, object]]:
    if dataset == "PEMS03":
        flow = np.load(source_dir / "flow.npy")
        if flow.ndim == 3:
            values = flow[..., 0]
        elif flow.ndim == 2:
            values = flow
        else:
            raise ValueError(f"Unsupported PEMS03 flow shape: {flow.shape}")
        return values.astype(np.float32), {"source": "flow.npy", "selected_channel": 0}

    npz_path = source_dir / f"{dataset}.npz"
    payload = np.load(npz_path)
    if "data" not in payload.files:
        raise ValueError(f"{npz_path} does not contain 'data'")
    data = payload["data"]
    if data.ndim != 3:
        raise ValueError(f"Unsupported {dataset} data shape: {data.shape}")
    selected_channel = 0
    values = data[..., selected_channel]
    return values.astype(np.float32), {
        "source": npz_path.name,
        "selected_channel": selected_channel,
        "raw_shape": list(data.shape),
    }


def load_edges(source_dir: Path, dataset: str, num_nodes: int) -> tuple[pd.DataFrame, dict[str, object]]:
    if dataset == "PEMS03":
        adj = np.load(source_dir / "adj.npy")
        if adj.shape != (num_nodes, num_nodes):
            raise ValueError(f"PEMS03 adj shape {adj.shape} does not match node count {num_nodes}")
        origin, destination = np.nonzero(adj > 0)
        costs = adj[origin, destination].astype(np.float32)
        edge_df = pd.DataFrame(
            {
                "origin_id": origin.astype(int),
                "destination_id": destination.astype(int),
                "cost": costs,
            }
        )
        return edge_df, {"source": "adj.npy", "directed": True}

    if dataset == "PEMS04":
        csv_path = source_dir / "adj_PEMS04.csv"
        raw = pd.read_csv(csv_path)
        edge_df = raw.rename(columns={"from": "origin_id", "to": "destination_id"}).copy()
        edge_df = edge_df[["origin_id", "destination_id", "cost"]]
        edge_df["origin_id"] = edge_df["origin_id"].astype(int)
        edge_df["destination_id"] = edge_df["destination_id"].astype(int)
        edge_df["cost"] = edge_df["cost"].astype(np.float32)
        return edge_df, {"source": csv_path.name, "directed": True}

    pkl_path = source_dir / f"adj_{dataset}.pkl"
    with pkl_path.open("rb") as handle:
        adj = pickle.load(handle)
    if not isinstance(adj, np.ndarray):
        raise TypeError(f"{pkl_path} did not contain an ndarray adjacency matrix")
    if adj.shape != (num_nodes, num_nodes):
        raise ValueError(f"{dataset} adj shape {adj.shape} does not match node count {num_nodes}")
    origin, destination = np.nonzero(adj > 0)
    costs = adj[origin, destination].astype(np.float32)
    edge_df = pd.DataFrame(
        {
            "origin_id": origin.astype(int),
            "destination_id": destination.astype(int),
            "cost": costs,
        }
    )
    return edge_df, {"source": pkl_path.name, "directed": not np.allclose(adj, adj.T)}


def write_geo(dataset_dir: Path, dataset: str, num_nodes: int) -> Path:
    geo_path = dataset_dir / f"{dataset}.geo"
    geo_df = pd.DataFrame({"geo_id": np.arange(num_nodes, dtype=int)})
    geo_df.to_csv(geo_path, index=False)
    return geo_path


def write_rel(dataset_dir: Path, dataset: str, edge_df: pd.DataFrame) -> Path:
    rel_path = dataset_dir / f"{dataset}.rel"
    rel_payload = edge_df.copy()
    rel_payload.insert(0, "type", "geo")
    rel_payload.insert(0, "rel_id", np.arange(len(rel_payload), dtype=int))
    rel_payload.to_csv(rel_path, index=False)
    return rel_path


def write_dyna(
    dataset_dir: Path,
    dataset: str,
    values: np.ndarray,
    *,
    start_timestamp: str,
    freq_minutes: int,
    node_chunk_size: int,
) -> Path:
    num_steps, num_nodes = values.shape
    dyna_path = dataset_dir / f"{dataset}.dyna"
    timestamps = pd.date_range(start=start_timestamp, periods=num_steps, freq=f"{freq_minutes}min")
    times_text = timestamps.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()

    header = pd.DataFrame(
        columns=["dyna_id", "type", "time", "entity_id", "traffic_flow"],
    )
    header.to_csv(dyna_path, index=False)

    dyna_id = 0
    for node_start in range(0, num_nodes, node_chunk_size):
        node_end = min(node_start + node_chunk_size, num_nodes)
        node_ids = np.arange(node_start, node_end, dtype=int)
        chunk = values[:, node_start:node_end].T.reshape(-1)
        rows = len(chunk)
        chunk_df = pd.DataFrame(
            {
                "dyna_id": np.arange(dyna_id, dyna_id + rows, dtype=int),
                "type": "state",
                "time": np.tile(times_text, len(node_ids)),
                "entity_id": np.repeat(node_ids, num_steps),
                "traffic_flow": chunk.astype(np.float32),
            }
        )
        chunk_df.to_csv(dyna_path, mode="a", header=False, index=False)
        dyna_id += rows
    return dyna_path


def convert_dataset(
    dataset: str,
    *,
    source_root: Path,
    output_root: Path,
    start_timestamp: str,
    freq_minutes: int,
    node_chunk_size: int,
) -> dict[str, object]:
    source_dir = source_root / dataset
    dataset_dir = output_root / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)

    values, value_meta = load_values(source_dir, dataset)
    num_steps, num_nodes = values.shape
    edge_df, edge_meta = load_edges(source_dir, dataset, num_nodes)

    geo_path = write_geo(dataset_dir, dataset, num_nodes)
    rel_path = write_rel(dataset_dir, dataset, edge_df)
    dyna_path = write_dyna(
        dataset_dir,
        dataset,
        values,
        start_timestamp=start_timestamp,
        freq_minutes=freq_minutes,
        node_chunk_size=node_chunk_size,
    )

    manifest = {
        "dataset": dataset,
        "num_steps": int(num_steps),
        "num_nodes": int(num_nodes),
        "value_source": value_meta,
        "edge_source": edge_meta,
        "start_timestamp": start_timestamp,
        "freq_minutes": int(freq_minutes),
        "node_chunk_size": int(node_chunk_size),
        "outputs": {
            "geo": str(geo_path),
            "rel": str(rel_path),
            "dyna": str(dyna_path),
        },
    }
    (dataset_dir / "conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    args = build_parser().parse_args()
    source_root = Path(args.source_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    manifests = []
    for dataset in args.datasets:
        manifests.append(
            convert_dataset(
                dataset,
                source_root=source_root,
                output_root=output_root,
                start_timestamp=args.start_timestamp,
                freq_minutes=args.freq_minutes,
                node_chunk_size=args.node_chunk_size,
            )
        )

    summary_path = output_root / "stfach_pems_conversion_summary.json"
    summary_path.write_text(json.dumps(manifests, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


