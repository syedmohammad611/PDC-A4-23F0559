"""Metrics engine for PDC Assignment 4 (Question 3, Part B)."""

import math
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT_DIR / "results" / "raw_timings.csv"
METRICS_CSV = ROOT_DIR / "results" / "metrics.csv"


def speedup(t_s: float, t_p: float) -> float:
    """Compute parallel speedup S = T_S / T_P."""
    return t_s / t_p


def efficiency(s: float, p: int) -> float:
    """Compute parallel efficiency E = S / p."""
    return s / p


def cost(p: int, t_p: float) -> float:
    """Compute parallel cost C = p * T_P."""
    return p * t_p


def total_overhead(p: int, t_p: float, t_s: float) -> float:
    """Compute total parallel overhead T_o = p * T_P - T_S."""
    return p * t_p - t_s


def serial_fraction(s: float, p: int) -> float:
    """Compute Amdahl's experimentally determined serial fraction f."""
    if p <= 1:
        return float("nan")
    return (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)


def compute_metrics(raw_path: Path = RAW_CSV, out_path: Path = METRICS_CSV) -> pd.DataFrame:
    """Aggregate median timings from raw_timings.csv and compute all metrics."""
    raw = pd.read_csv(raw_path)
    medians = raw.groupby(["workload", "n", "p"])["time_sec"].median()

    rows = []
    parallel_series = medians.loc["parallel"]
    serial_series = medians.loc["serial"]

    for (n_val, p_val), t_p in parallel_series.items():
        t_s = float(serial_series.loc[(n_val, 1)])
        s_val = speedup(t_s, float(t_p))
        e_val = efficiency(s_val, int(p_val))
        c_val = cost(int(p_val), float(t_p))
        o_val = total_overhead(int(p_val), float(t_p), t_s)
        f_val = serial_fraction(s_val, int(p_val))

        rows.append(
            {
                "n": int(n_val),
                "p": int(p_val),
                "T_S": t_s,
                "T_P": float(t_p),
                "speedup": s_val,
                "efficiency": e_val,
                "cost": c_val,
                "overhead": o_val,
                "serial_fraction": f_val,
            }
        )

    df = pd.DataFrame(rows).sort_values(["n", "p"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def print_table(df: pd.DataFrame) -> None:
    """Print computed metrics cleanly to stdout."""
    sep = "-" * 96
    print(sep)
    print(
        f"{'n':>11} | {'p':>2} | {'T_S (s)':>9} | {'T_P (s)':>9} | "
        f"{'Speedup':>7} | {'Effic.':>7} | {'Cost (s)':>9} | {'T_o (s)':>9} | {'f (Amdahl)':>10}"
    )
    print(sep)
    for _, row in df.iterrows():
        f_str = "N/A" if math.isnan(row["serial_fraction"]) else f"{row['serial_fraction']:.4f}"
        print(
            f"{int(row['n']):>11,} | {int(row['p']):>2} | {row['T_S']:>9.5f} | {row['T_P']:>9.5f} | "
            f"{row['speedup']:>7.3f} | {row['efficiency']:>7.3f} | {row['cost']:>9.5f} | "
            f"{row['overhead']:>9.5f} | {f_str:>10}"
        )
    print(sep)


def estimate_isoefficiency(df: pd.DataFrame, target_eff: float = 0.6) -> None:
    """Estimate problem size n needed to keep E >= target_eff as p doubles."""
    print(f"\n[Bonus] Estimated problem size n to maintain E >= {target_eff:.2f}:")
    estimates = {}
    for p_val, grp in df.groupby("p"):
        if p_val == 1:
            continue
        grp = grp.sort_values("n")
        ns = grp["n"].to_list()
        es = grp["efficiency"].to_list()

        if es[0] >= target_eff:
            print(f"  p = {int(p_val):>2}: already >= {target_eff:.2f} at smallest tested n = {ns[0]:,.0f}")
            estimates[int(p_val)] = float(ns[0])
            continue

        # Find bracket where efficiency crosses target_eff, or extrapolate from last pair
        idx = next((i for i in range(1, len(ns)) if es[i] >= target_eff), len(ns) - 1)
        e0, e1 = es[idx - 1], es[idx]
        if abs(e1 - e0) < 1e-9:
            print(f"  p = {int(p_val):>2}: efficiency flat ({e1:.3f}), cannot extrapolate cleanly")
            continue

        log_n0, log_n1 = math.log10(ns[idx - 1]), math.log10(ns[idx])
        log_n_req = log_n0 + (target_eff - e0) / (e1 - e0) * (log_n1 - log_n0)
        n_req = 10.0 ** log_n_req
        estimates[int(p_val)] = n_req
        tag = "interpolated" if es[-1] >= target_eff else "extrapolated"
        print(f"  p = {int(p_val):>2}: n ~ {n_req:,.0f} ({n_req:.2e}, {tag})")

    if 4 in estimates and 8 in estimates and estimates[4] > 0:
        ratio = estimates[8] / estimates[4]
        proj_16 = estimates[8] * ratio
        print(
            f"  Doubling p (4 -> 8) requires ~{ratio:.2f}x larger n; "
            f"projecting to p = 16 gives n ~ {proj_16:,.0f} ({proj_16:.2e})"
        )


if __name__ == "__main__":
    metrics_df = compute_metrics()
    print_table(metrics_df)
    estimate_isoefficiency(metrics_df)
    print(f"\nMetrics saved to {METRICS_CSV}")
