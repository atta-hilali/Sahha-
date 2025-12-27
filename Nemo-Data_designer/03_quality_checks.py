#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import pandas as pd


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="outputs/mednutri_dataset_v1.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.inp)

    sodium_col = pick_col(df, ["sodium_mg_per_day", "target_sodium_mg_per_day"])
    sugars_col = pick_col(df, ["added_sugars_g_per_day", "target_added_sugars_g_per_day"])
    water_col  = pick_col(df, ["water_ml_per_day", "target_water_ml_per_day"])
    risk_col   = pick_col(df, ["risk_level", "target_risk_level"])

    missing = [("sodium", sodium_col), ("sugars", sugars_col), ("water", water_col), ("risk", risk_col)]
    missing = [name for name, col in missing if col is None]
    if missing:
        raise KeyError(
            f"Missing required columns for checks: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    report = {
        "rows": len(df),
        "sodium_col": sodium_col,
        "sugars_col": sugars_col,
        "water_col": water_col,
        "risk_col": risk_col,
        "sodium_range_ok": df[sodium_col].between(800, 2600).mean(),
        "sugars_range_ok": df[sugars_col].between(5, 80).mean(),
        "water_range_ok": df[water_col].between(900, 3500).mean(),
        "risk_values_ok": df[risk_col].isin(["low", "medium", "high"]).mean(),
        "null_rate": df.isna().mean().sort_values(ascending=False).head(10).to_dict(),
    }

    print(report)


if __name__ == "__main__":
    main()
