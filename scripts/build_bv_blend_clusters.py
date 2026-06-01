from __future__ import annotations

import argparse
from pathlib import Path


def _import_dependencies():
    try:
        import numpy as np
        import pandas as pd
        from sentence_transformers import SentenceTransformer
        from sklearn.cluster import MiniBatchKMeans
    except ImportError as exc:
        raise SystemExit(
            "Missing clustering dependencies. Install them with:\n"
            "  pip install -r requirements-clustering.txt"
        ) from exc
    return np, pd, SentenceTransformer, MiniBatchKMeans


def _read_table(path: Path, pd):
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".jsonl", ".json"}:
        return pd.read_json(path, lines=suffix == ".jsonl")
    raise ValueError(f"Unsupported input format: {path.suffix}")


def _write_table(df, path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif suffix == ".csv":
        df.to_csv(path, index=False)
    elif suffix in {".jsonl", ".json"}:
        df.to_json(path, orient="records", lines=suffix == ".jsonl", force_ascii=False)
    else:
        raise ValueError(f"Unsupported output format: {path.suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build BV-Blend semantic prompt clusters.")
    parser.add_argument("--input", required=True, type=Path, help="Input train table: parquet, csv, jsonl, or json.")
    parser.add_argument("--output", required=True, type=Path, help="Output table with bv_blend_cluster_id.")
    parser.add_argument("--prompt-column", default="prompt", help="Column containing prompt text.")
    parser.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2", help="Frozen prompt encoder.")
    parser.add_argument("--num-clusters", type=int, default=1024, help="K in the BV-Blend K-means codebook.")
    parser.add_argument("--batch-size", type=int, default=256, help="Embedding batch size.")
    parser.add_argument("--seed", type=int, default=2026, help="K-means random seed.")
    parser.add_argument("--max-iter", type=int, default=200, help="MiniBatchKMeans max iterations.")
    parser.add_argument("--codebook", type=Path, default=None, help="Optional .npz path for centroids and metadata.")
    return parser.parse_args()


def main() -> None:
    np, pd, SentenceTransformer, MiniBatchKMeans = _import_dependencies()
    args = parse_args()
    if args.num_clusters <= 0:
        raise ValueError("--num-clusters must be positive")

    df = _read_table(args.input, pd)
    if args.prompt_column not in df.columns:
        raise KeyError(f"Prompt column not found: {args.prompt_column}")

    prompts = df[args.prompt_column].astype(str).tolist()
    if len(prompts) < args.num_clusters:
        raise ValueError("Number of prompts must be at least --num-clusters")

    encoder = SentenceTransformer(args.encoder)
    embeddings = encoder.encode(
        prompts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    kmeans = MiniBatchKMeans(
        n_clusters=args.num_clusters,
        random_state=args.seed,
        batch_size=max(args.batch_size, args.num_clusters),
        max_iter=args.max_iter,
        n_init="auto",
    )
    cluster_ids = kmeans.fit_predict(embeddings).astype("int64")

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    df["bv_blend_cluster_id"] = cluster_ids
    _write_table(df, output)

    if args.codebook is not None:
        args.codebook.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.codebook,
            centroids=kmeans.cluster_centers_.astype("float32"),
            encoder=np.array(args.encoder),
            prompt_column=np.array(args.prompt_column),
            num_clusters=np.array(args.num_clusters),
            seed=np.array(args.seed),
        )


if __name__ == "__main__":
    main()
