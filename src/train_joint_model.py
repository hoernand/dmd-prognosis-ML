import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import arviz as az
import pymc as pm
import pytensor.tensor as pt
from patsy import dmatrix

def make_spline(age, df=6, degree=3):
    x = np.asarray(age, float).clip(0, 18)
    B = dmatrix(
        f"bs(x, df={df}, degree={degree}, include_intercept=False, lower_bound=0, upper_bound=18) - 1",
        {"x": x}, return_type="dataframe",
    )
    return np.asarray(B, dtype="float64")

def main():
    ap = argparse.ArgumentParser(description="Joint-Model (Spline + Random Intercepts subj/center, Student-t)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--spline-df", type=int, default=6)
    ap.add_argument("--spline-degree", type=int, default=3)
    ap.add_argument("--draws", type=int, default=300)   # erstmal moderat
    ap.add_argument("--tune", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ordinal-outcomes", nargs="*", default=[])
    args = ap.parse_args()

    p = Path(args.data)
    df = pd.read_parquet(p) if p.suffix.lower() != ".csv" else pd.read_csv(p)

    req = ["patient_id","age_years","center","outcome_name","value"]
    miss = [c for c in req if c not in df.columns]
    if miss: raise SystemExit(f"Fehlende Spalten: {miss}")

    subj_codes, subj_idx = np.unique(df["patient_id"].astype(str), return_inverse=True)
    ctr_codes,  ctr_idx  = np.unique(df["center"].astype(str), return_inverse=True)
    out_codes,  out_idx  = np.unique(df["outcome_name"].astype(str), return_inverse=True)

    y = df["value"].astype(float).to_numpy()
    B = make_spline(df["age_years"].astype(float), df=args.spline_df, degree=args.spline_degree)
    N, K = B.shape
    n_subj, n_ctr, n_out = len(subj_codes), len(ctr_codes), len(out_codes)

    with pm.Model() as m:
        w = pm.Normal("w", 0, 1, shape=K)
        f_age = pm.Deterministic("f_age", pt.dot(B, w))

        sigma_u = pm.HalfNormal("sigma_u", 1.0)
        u = pm.Normal("u", 0, sigma_u, shape=n_subj)
        sigma_c = pm.HalfNormal("sigma_c", 1.0)
        c = pm.Normal("c", 0, sigma_c, shape=n_ctr)

        alpha = pm.Normal("alpha", 0, 5, shape=n_out)
        beta  = pm.Normal("beta",  1, 1, shape=n_out)
        sigma = pm.HalfNormal("sigma", 5, shape=n_out)
        nu    = pm.Exponential("nu", 1/30) + 2.0

        eta = alpha[out_idx] + beta[out_idx]*f_age + u[subj_idx] + c[ctr_idx]
        pm.StudentT("y", nu=nu, mu=eta, sigma=sigma[out_idx], observed=y)

        idata = pm.sample(draws=args.draws, tune=args.tune,
                          target_accept=0.9, random_seed=args.seed,
                          chains=2, cores=2)  # stabil und genügt fürs MVP
        ppc = pm.sample_posterior_predictive(idata, random_seed=args.seed)

    y_ppc = ppc.posterior_predictive["y"].stack(draw=("chain","draw")).to_numpy()
    y_lo = np.quantile(y_ppc, 0.025, axis=0); y_hi = np.quantile(y_ppc, 0.975, axis=0)
    coverage95 = float(np.mean((y >= y_lo) & (y <= y_hi)))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    az.to_netcdf(idata, args.out)
    metrics = {
        "n_obs": int(N),
        "n_subjects": int(n_subj),
        "n_centers": int(n_ctr),
        "n_outcomes": int(n_out),
        "spline_df": args.spline_df,
        "spline_degree": args.spline_degree,
        "coverage95_train": coverage95
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()



