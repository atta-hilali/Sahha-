#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import io
import gzip
import zipfile
import tarfile
import json
import numpy as np
import pandas as pd


def ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def detect_magic(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read(8)


def is_tar_bytes(data: bytes) -> bool:
    # tar "ustar" magic at offset 257
    return len(data) > 262 and data[257:262] == b"ustar"


def looks_like_jsonl(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    first = lines[0]
    if not (first.startswith("{") or first.startswith("[")):
        return False
    try:
        json.loads(first)
        return True
    except Exception:
        return False


def read_from_bytes(data: bytes) -> pd.DataFrame:
    # Decode for detection; parse with robust fallbacks
    text = data.decode("utf-8", errors="replace")

    # JSONL
    if looks_like_jsonl(text):
        return pd.read_json(io.BytesIO(data), lines=True)

    # CSV separators (robust)
    seps = [",", ";", "\t", "|"]
    last_err = None

    for sep in seps:
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep, engine="python")
            if df.shape[1] <= 1 and sep != seps[-1]:
                continue
            return df
        except Exception as e:
            last_err = e

    for sep in seps:
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep, engine="python", on_bad_lines="skip")
            if df.shape[1] <= 1 and sep != seps[-1]:
                continue
            return df
        except Exception as e:
            last_err = e

    raise RuntimeError(f"Unable to parse as JSONL or CSV. Last error: {last_err}")


def extract_from_tar_bytes(tar_data: bytes) -> bytes:
    """
    Return the bytes of the first dataset-like file found in a tar archive.
    Preference: .csv then .jsonl/.ndjson then anything.
    """
    bio = io.BytesIO(tar_data)
    with tarfile.open(fileobj=bio, mode="r:*") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]

        # Prefer csv/jsonl
        preferred = [m for m in members if m.name.lower().endswith(".csv")]
        if not preferred:
            preferred = [m for m in members if m.name.lower().endswith((".jsonl", ".ndjson"))]
        if not preferred and members:
            preferred = [members[0]]

        if not preferred:
            raise RuntimeError("TAR archive contains no files.")

        target = preferred[0]
        f = tf.extractfile(target)
        if f is None:
            raise RuntimeError(f"Could not extract file from TAR: {target.name}")
        return f.read()


def read_tabular(path: str) -> pd.DataFrame:
    magic = detect_magic(path)

    # ZIP
    if magic[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(path, "r") as z:
            names = z.namelist()
            cand = [n for n in names if n.lower().endswith(".csv")]
            if not cand:
                cand = [n for n in names if n.lower().endswith((".jsonl", ".ndjson"))]
            if not cand:
                cand = names[:1]
            name = cand[0]
            with z.open(name) as f:
                data = f.read()
        return read_from_bytes(data)

    # GZIP (may be gzip of CSV/JSONL OR tar.gz)
    if len(magic) >= 2 and magic[0] == 0x1F and magic[1] == 0x8B:
        with gzip.open(path, "rb") as f:
            data = f.read()

        # If inner payload is TAR => extract first csv/jsonl
        if is_tar_bytes(data):
            inner = extract_from_tar_bytes(data)
            return read_from_bytes(inner)

        return read_from_bytes(data)

    # Plain TAR (rare, but handle)
    with open(path, "rb") as f:
        raw = f.read()

    if is_tar_bytes(raw):
        inner = extract_from_tar_bytes(raw)
        return read_from_bytes(inner)

    # Plain CSV/JSONL bytes
    return read_from_bytes(raw)


def compute_bmi(weight_kg: pd.Series, height_cm: pd.Series) -> pd.Series:
    h_m = height_cm / 100.0
    return weight_kg / (h_m * h_m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="outputs/raw_dataset.csv")
    ap.add_argument("--out", dest="out", default="outputs/mednutri_dataset_v1.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not os.path.exists(args.inp):
        raise FileNotFoundError(f"Input file not found: {args.inp}")

    ensure_dir(args.out)

    df = read_tabular(args.inp)
    df.columns = [str(c).strip() for c in df.columns]

    required = ["weight_kg", "height_cm", "disease_main", "sbp", "hba1c", "egfr", "salt_intake_self", "sugary_drinks"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}\nAvailable columns: {list(df.columns)}")

    # numeric coercions
    for c in ["weight_kg", "height_cm", "sbp", "hba1c", "egfr"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["weight_kg", "height_cm", "sbp", "hba1c", "egfr"]).reset_index(drop=True)

    rng = np.random.default_rng(args.seed)

    # BMI
    df["bmi"] = compute_bmi(df["weight_kg"], df["height_cm"]).round(1)

    # Targets
    sodium = np.full(len(df), 2300.0)
    sugars = np.full(len(df), 50.0)
    water  = np.full(len(df), 2000.0)

    disease = df["disease_main"].astype(str)
    is_htn = disease.eq("hypertension")
    is_dm  = disease.eq("diabetes")
    is_ckd = disease.eq("ckd")
    is_hf  = disease.eq("heart_failure")

    sodium[is_htn | is_hf | is_ckd] = 1500.0
    sodium[(df["sbp"] >= 160) | (df["egfr"] < 45)] = 1200.0

    sugars[is_dm | (df["hba1c"] >= 6.5)] = 25.0
    sugars[df["sugary_drinks"].astype(str).eq("daily")] += 10.0

    water += (df["weight_kg"] - 70).clip(-25, 25).to_numpy() * 10.0
    water[is_hf | (df["egfr"] < 30)] = 1500.0
    water[(df["egfr"] < 20)] = 1200.0

    sodium[df["salt_intake_self"].astype(str).eq("high") & ~(is_htn | is_hf | is_ckd)] = 2000.0

    sodium = sodium + rng.normal(0, 80, len(df))
    sugars = sugars + rng.normal(0, 3, len(df))
    water  = water  + rng.normal(0, 120, len(df))

    df["target_sodium_mg_per_day"] = np.clip(sodium, 800, 2600).round().astype(int)
    df["target_added_sugars_g_per_day"] = np.clip(sugars, 5, 80).round(1)
    df["target_water_ml_per_day"] = np.clip(water, 900, 3500).round().astype(int)

    high = (df["sbp"] >= 160) | (df["hba1c"] >= 8.0) | (df["egfr"] < 45) | is_hf
    med  = (df["sbp"].between(140, 159)) | (df["hba1c"].between(6.5, 7.9)) | is_htn | is_ckd
    df["target_risk_level"] = np.select([high, med], ["high", "medium"], default="low")
    df["target_need_fluid_restriction"] = ((is_hf) | (df["egfr"] < 30)).astype(int)

    df.to_csv(args.out, index=False)
    print(f"[OK] Saved: {args.out} (rows={len(df)}, cols={len(df.columns)})")
    print(f"[OK] Columns preview: {list(df.columns)[:20]}")


if __name__ == "__main__":
    main()
