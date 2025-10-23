import argparse, json, pathlib
import pandas as pd
import numpy as np

REQ = ["patient_id","age_years","center","outcome_name","value"]

def main():
    ap = argparse.ArgumentParser(description="Minimal Cleaning (validiert, keine Imputation der Outcomes)")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--metrics", required=True)
    args = ap.parse_args()

    p_in  = pathlib.Path(args.inp)
    p_out = pathlib.Path(args.out)
    p_out.parent.mkdir(parents=True, exist_ok=True)

    if p_in.suffix.lower() == ".csv":
        df = pd.read_csv(p_in)
    elif p_in.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(p_in)
    else:
        raise SystemExit(f"Unbekanntes Format: {p_in.suffix}")

    n0 = len(df)
    missing = [c for c in REQ if c not in df.columns]
    if missing:
        raise SystemExit(f"Fehlende Spalten: {missing}")

    df["age_years"]   = pd.to_numeric(df["age_years"], errors="coerce").clip(0, 18)
    df["patient_id"]  = df["patient_id"].astype(str).str.strip()
    df["center"]      = df["center"].astype(str).str.strip()
    df["outcome_name"]= df["outcome_name"].astype(str).str.strip()

    if "steroid_use" in df.columns:
        df["steroid_use"] = (
            df["steroid_use"]
            .map({True:1, False:0, "yes":1, "no":0, "1":1, "0":0})
            .fillna(0).astype(int)
        )
    if "genotype" in df.columns:
        df["genotype"] = (
            df["genotype"].astype(str).str.strip()
            .replace({"": np.nan}).fillna("unknown")
        )

    df = df.dropna(subset=["patient_id","age_years","center","outcome_name","value"]).drop_duplicates()

    if p_out.suffix.lower() == ".csv":
        df.to_csv(p_out, index=False)
    else:
        df.to_parquet(p_out, index=False)

    metrics = {
        "rows_in": int(n0),
        "rows_out": int(len(df)),
        "dropped": int(n0 - len(df)),
        "n_subjects": int(df["patient_id"].nunique()),
        "n_centers": int(df["center"].nunique()),
        "n_outcomes": int(df["outcome_name"].nunique()),
        "note": "Outcomes NICHT imputiert; Pflichtspalten/Kovariaten bereinigt."
    }
    pathlib.Path(args.metrics).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
