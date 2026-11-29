"""Automated visualization for PDC Assignment 4 (Question 3, Part C)."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
METRICS_CSV = ROOT_DIR / "results" / "metrics.csv"
FIGURES_DIR = ROOT_DIR / "figures"

COLORS = {
    10**6: "#1f77b4",
    10**7: "#ff7f0e",
    10**8: "#2ca02c",
}
MARKERS = {
    10**6: "o",
    10**7: "s",
    10**8: "^",
}


def _label_n(n_val: int) -> str:
    exp = int(round(len(str(int(n_val))) - 1))
    return f"n = 10^{exp}"


def _plot_time(ax, df: pd.DataFrame) -> None:
    for n_val, grp in df.groupby("n"):
        grp = grp.sort_values("p")
        ax.plot(
            grp["p"],
            grp["T_P"],
            marker=MARKERS.get(int(n_val), "o"),
            color=COLORS.get(int(n_val)),
            linewidth=2,
            label=_label_n(n_val),
        )
    ax.set_yscale("log")
    ax.set_xticks(sorted(df["p"].unique()))
    ax.set_title("Execution Time vs. Processes (p)")
    ax.set_xlabel("Number of Processes (p)")
    ax.set_ylabel("Execution Time T_P (s) [log scale]")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()


def _plot_speedup(ax, df: pd.DataFrame) -> None:
    ps = sorted(df["p"].unique())
    ax.plot(ps, ps, linestyle="--", color="#555555", linewidth=1.8, label="Ideal Linear (S = p)")
    for n_val, grp in df.groupby("n"):
        grp = grp.sort_values("p")
        ax.plot(
            grp["p"],
            grp["speedup"],
            marker=MARKERS.get(int(n_val), "o"),
            color=COLORS.get(int(n_val)),
            linewidth=2,
            label=_label_n(n_val),
        )
    ax.set_xticks(ps)
    ax.set_title("Speedup vs. Processes (p)")
    ax.set_xlabel("Number of Processes (p)")
    ax.set_ylabel("Speedup S = T_S / T_P (dimensionless)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()


def _plot_efficiency(ax, df: pd.DataFrame) -> None:
    ps = sorted(df["p"].unique())
    for n_val, grp in df.groupby("n"):
        grp = grp.sort_values("p")
        ax.plot(
            grp["p"],
            grp["efficiency"],
            marker=MARKERS.get(int(n_val), "o"),
            color=COLORS.get(int(n_val)),
            linewidth=2,
            label=_label_n(n_val),
        )
    ax.axhline(0.6, linestyle="--", color="#d62728", linewidth=1.3, alpha=0.8, label="Target E = 0.60")
    ax.set_xticks(ps)
    ax.set_ylim(0, 1.15)
    ax.set_title("Efficiency vs. Processes (p)")
    ax.set_xlabel("Number of Processes (p)")
    ax.set_ylabel("Efficiency E = S / p (dimensionless)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()


def _plot_overhead(ax, df: pd.DataFrame) -> None:
    ps = sorted(df["p"].unique())
    for n_val, grp in df.groupby("n"):
        grp = grp.sort_values("p")
        ax.plot(
            grp["p"],
            grp["overhead"],
            marker=MARKERS.get(int(n_val), "o"),
            color=COLORS.get(int(n_val)),
            linewidth=2,
            label=_label_n(n_val),
        )
    ax.set_xticks(ps)
    ax.set_title("Total Overhead (T_o) vs. Processes (p)")
    ax.set_xlabel("Number of Processes (p)")
    ax.set_ylabel("Total Overhead T_o = p*T_P - T_S (s)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()


def generate_all_plots(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    """Generate the four individual figures and the combined 2x2 dashboard."""
    out_dir.mkdir(parents=True, exist_ok=True)

    single_specs = [
        ("time_vs_p.png", _plot_time),
        ("speedup_vs_p.png", _plot_speedup),
        ("efficiency_vs_p.png", _plot_efficiency),
        ("overhead_vs_p.png", _plot_overhead),
    ]

    for fname, plot_fn in single_specs:
        fig, ax = plt.subplots(figsize=(7, 5))
        plot_fn(ax, df)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    _plot_time(axes[0, 0], df)
    _plot_speedup(axes[0, 1], df)
    _plot_efficiency(axes[1, 0], df)
    _plot_overhead(axes[1, 1], df)
    fig.suptitle("Parallel Prime Counter Performance Dashboard", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "dashboard.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    metrics_df = pd.read_csv(METRICS_CSV)
    generate_all_plots(metrics_df)
    print(f"Plots saved to {FIGURES_DIR}")
