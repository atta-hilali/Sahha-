

import os, glob, argparse
import pandas as pd

def pick_best(files):
    # priorité: parquet > csv > jsonl/ndjson > json
    def score(p):
        p = p.lower()
        if p.endswith(".parquet"): return 0
        if p.endswith(".csv"): return 1
        if p.endswith(".jsonl") or p.endswith(".ndjson"): return 2
        if p.endswith(".json"): return 3
        return 9
    return sorted(files, key=score)[0]

def load_any(path):
    lp = path.lower()
    if lp.endswith(".parquet"):
        return pd.read_parquet(path)
    if lp.endswith(".csv"):
        return pd.read_csv(path, engine="python")
    if lp.endswith(".jsonl") or lp.endswith(".ndjson"):
        return pd.read_json(path, lines=True)
    if lp.endswith(".json"):
        return pd.read_json(path)
    # fallback tries
    try:
        return pd.read_parquet(path)
    except Exception:
        pass
    try:
        return pd.read_json(path, lines=True)
    except Exception:
        pass
    return pd.read_csv(path, engine="python")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/extracted_raw", help="Directory where tar.gz was extracted")
    ap.add_argument("--out", default="outputs/mednutri_raw_extracted.csv", help="Output CSV path")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    files = []
    for pat in ("**/*.parquet", "**/*.csv", "**/*.jsonl", "**/*.ndjson", "**/*.json", "**/*"):
        files.extend(glob.glob(os.path.join(args.dir, pat), recursive=True))
    files = [f for f in files if os.path.isfile(f)]

    if not files:
        raise RuntimeError(f"No files found under {args.dir}. Did extraction work?")

    chosen = pick_best(files)
    print(f"[INFO] Selected file: {chosen}")

    df = load_any(chosen)
    df.to_csv(args.out, index=False)

    print(f"[OK] Saved CSV: {args.out} | shape={df.shape}")
    print(f"[OK] Columns head: {list(df.columns)[:30]}")

if __name__ == "__main__":
    main()
