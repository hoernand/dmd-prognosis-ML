# src/predict_joint.py
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import arviz as az
from patsy import dmatrix

def make_spline_basis(age, df=6, degree=3):
    # B-Spline-Basis (ohne Intercept), Alter auf [0,18] kappen
    x = np.asarray(age, float).clip(0, 18)
    B = dmatrix(
        f"bs(x, df={df}, degree={degree}, include_intercept=False, lower_bound=0, upper_bound=18) - 1",
        {"x": x}, return_type="dataframe",
    )
    return np.asarray(B, dtype="float64")

def parse_ages(s: str|None):
    if not s:
        return [float(a) for a in range(5, 19)]  # Default 5..18
    # erlaubt "5,6,7" oder "5:18:1"
    s = s.strip()
    if ":" in s:
        a0, a1, step = s.split(":")
        a0, a1, step = float(a0), float(a1), float(step)
        n = int(np.floor((a1 - a0) / step)) + 1
        return [a0 + i*step for i in range(n)]
    return [float(a) for a in s.split(",") if a.strip()]

def main():
    ap = argparse.ArgumentParser(description="Predict population-level trajectories from Joint Model")
    ap.add_argument("--model", required=True, help="Pfad zu artifacts/model_joint.nc")
    ap.add_argument("--metrics", required=True, help="Pfad zu artifacts/metrics_joint.json (liest spline_df/-degree)")
    ap.add_argument("--ages", default="", help="Komma oder Range '5:18:1' (Default 5..18)")
    ap.add_argument("--out", required=True, help="Ausgabe-CSV")
    ap.add_argument("--max-draws", type=int, default=1000, help="max. Posterior-Draws für PI-Sampling")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Lade Posterior
    idata = az.from_netcdf(args.model)
    meta = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    spline_df     = int(meta.get("spline_df", 6))
    spline_degree = int(meta.get("spline_degree", 3))

    ages = parse_ages(args.ages)
    B = make_spline_basis(ages, df=spline_df, degree=spline_degree)  # (T,K)
    T, K = B.shape

    # Zieh Parameter aus dem Posterior (zu Arrays zusammenstapeln)
    w = idata.posterior["w"].stack(draw=("chain","draw")).values        # (chains*draws, K)
    if w.ndim == 3:  # falls xarray Dimensions anders sind
        w = w.reshape(-1, w.shape[-1])
    S = w.shape[0]
    W = w.T  # (K,S)
    f_age = B @ W  # (T,S)

    alpha = idata.posterior["alpha"].stack(draw=("chain","draw")).values  # (S, n_out)
    beta  = idata.posterior["beta"].stack(draw=("chain","draw")).values   # (S, n_out)
    sigma = idata.posterior["sigma"].stack(draw=("chain","draw")).values  # (S, n_out)
    # nu kann Skalar oder (S,) sein
    nu = idata.posterior["nu"].stack(draw=("chain","draw")).values
    if nu.ndim > 1:
        nu = nu.reshape(-1)
    # Outcome-Namen (xarray coords, falls vorhanden)
    try:
        out_names = list(idata.posterior["alpha"].coords["alpha_dim_0"].values)
    except Exception:
        out_names = [f"out{j}" for j in range(alpha.shape[1])]

    # auf (n_out, S) transponieren
    alpha = alpha.T  # (n_out, S)
    beta  = beta.T   # (n_out, S)
    sigma = sigma.T  # (n_out, S)

    # Population-level: Random Effects (u, c) = 0
    rng = np.random.default_rng(args.seed)
    S_sub = min(args.max_draws, S)
    sel = rng.choice(S, size=S_sub, replace=False)

    rows = []
    for j, out in enumerate(out_names):
        # eta(t,s) = alpha_j[s] + beta_j[s] * f_age(t,s)
        eta = alpha[j, sel][None, :] + beta[j, sel][None, :] * f_age[:, sel]  # (T, S_sub)
        # Student-t Sampling für Prognose-Intervalle
        df_s = nu[sel]  # (S_sub,)
        scale = sigma[j, sel]  # (S_sub,)
        # Für jedes Alter t eine Stichprobe y_pred über S_sub Draws
        for ti, age in enumerate(ages):
            z = rng.standard_t(df_s)             # (S_sub,)
            y_s = eta[ti, :] + scale * z         # (S_sub,)
            mean = float(np.mean(eta[ti, :]))    # Erwartungswert über Posterior
            lo = float(np.quantile(y_s, 0.025))
            hi = float(np.quantile(y_s, 0.975))
            rows.append({"outcome": out, "age_years": age, "mean": mean, "lo95": lo, "hi95": hi})

    df_out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out, index=False)
    print(f"[ok] Wrote {args.out} ({len(df_out)} rows)")

if __name__ == "__main__":
    main()
