"""Generate 300 DPI publication-grade thesis figures for PROM02 Chapter 3 & 4.

Reads data/processed/simulation_48_scenarios.csv, simulation_summary.csv,
and cycling_segments.csv, and exports 4 high-resolution PNG charts to
data/processed/figures/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_DIR = Path("data/processed")
FIG_DIR = DATA_DIR / "figures"

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
PALETTE = {
    "APPROACH_1_BASELINE": "#94A3B8",
    "APPROACH_2_TOPSIS": "#0284C7",
}
LABELS = {
    "APPROACH_1_BASELINE": "Approach 1 (Rule Baseline)",
    "APPROACH_2_TOPSIS": "Approach 2 (K-Means + TOPSIS)",
}


def fig1_kpi_comparison(summary_df: pd.DataFrame) -> None:
    """Fig 4.1: Grouped bar chart of core accuracy & safety KPIs."""
    metrics = [
        ("overall_safety_compliance_pct", "Safety\nCompliance"),
        ("true_time_feasibility_pct", "Time\nFeasibility"),
        ("dining_capacity_match_pct", "Dining Capacity\nMatch"),
        ("dining_weather_fit_pct", "Dining Weather\nFit"),
    ]
    m1 = summary_df.loc[summary_df["approach"] == "APPROACH_1_BASELINE"].iloc[0]
    m2 = summary_df.loc[summary_df["approach"] == "APPROACH_2_TOPSIS"].iloc[0]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    b1 = ax.bar(
        x - width / 2,
        [m1[k] for k, _ in metrics],
        width,
        label=LABELS["APPROACH_1_BASELINE"],
        color=PALETTE["APPROACH_1_BASELINE"],
        edgecolor="#475569",
        linewidth=0.8,
    )
    b2 = ax.bar(
        x + width / 2,
        [m2[k] for k, _ in metrics],
        width,
        label=LABELS["APPROACH_2_TOPSIS"],
        color=PALETTE["APPROACH_2_TOPSIS"],
        edgecolor="#0369A1",
        linewidth=0.8,
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_ylabel("Performance Rate (%)")
    ax.set_title(
        "Fig 4.1: Empirical Benchmark — Approach 1 vs Approach 2 (n = 48 Scenarios)",
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylim(0, 114)
    ax.legend(frameon=True, facecolor="#FFFFFF", loc="lower right")
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "Fig_4_1_Approach_KPI_Comparison.png", dpi=300)
    plt.close(fig)


def fig2_overrun_by_group(detail_df: pd.DataFrame) -> None:
    """Fig 4.2: Schedule overrun by group size under non-extreme weather."""
    sub = detail_df[~detail_df["is_extreme_weather"]].copy()
    sub["Approach"] = sub["approach"].map(LABELS)

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=300)
    sns.lineplot(
        data=sub,
        x="group_size",
        y="schedule_overrun_min",
        hue="Approach",
        style="Approach",
        markers=True,
        dashes=False,
        linewidth=2.4,
        markersize=8,
        palette=[PALETTE["APPROACH_1_BASELINE"], PALETTE["APPROACH_2_TOPSIS"]],
        errorbar=("ci", 95),
        ax=ax,
    )
    ax.set_xlabel("Cycling Group Size (Number of Riders)")
    ax.set_ylabel("Mean Schedule Overrun (Minutes)")
    ax.set_title(
        "Fig 4.2: Realistic Schedule Overrun Across Group Sizes (Non-Extreme Weather)",
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks([2, 4, 6, 10])
    ax.set_ylim(bottom=-1)
    ax.legend(frameon=True, facecolor="#FFFFFF", title="")
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "Fig_4_2_Schedule_Overrun_By_Group.png", dpi=300)
    plt.close(fig)


def fig3_weather_risk_profile(detail_df: pd.DataFrame) -> None:
    """Fig 4.3: Risk score distribution & bike parking allocation."""
    m2 = detail_df[detail_df["approach"] == "APPROACH_2_TOPSIS"].copy()
    order = ["CLEAR_SUNNY", "HOT_HIGH_UV", "RAINY_WINDY", "RED_RAINSTORM"]
    pretty = {
        "CLEAR_SUNNY": "Clear Sunny",
        "HOT_HIGH_UV": "Hot & High UV",
        "RAINY_WINDY": "Rainy & Windy",
        "RED_RAINSTORM": "Red Rainstorm",
    }
    m2["Weather"] = m2["weather_scenario"].map(pretty)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), dpi=300)

    sns.boxplot(
        data=m2,
        x="Weather",
        y="risk_score",
        order=[pretty[k] for k in order],
        palette=["#22C55E", "#F59E0B", "#EA580C", "#DC2626"],
        width=0.52,
        ax=axes[0],
    )
    axes[0].axhline(
        75, color="#991B1B", linestyle="--", linewidth=1.1, label="Block Threshold (75)"
    )
    axes[0].set_title("A. Approach 2 Cycling Risk Index", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Cycling Risk Index (0–100)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].set_ylim(0, 105)
    axes[0].legend(loc="upper left", fontsize=8.5)

    comp = detail_df.copy()
    comp["Approach"] = comp["approach"].map(LABELS)
    sns.boxplot(
        data=comp,
        x="Approach",
        y="dining_bike_parking",
        palette=[PALETTE["APPROACH_1_BASELINE"], PALETTE["APPROACH_2_TOPSIS"]],
        width=0.48,
        ax=axes[1],
    )
    axes[1].set_title("B. Bike Parking Near Top Dining Venue", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Public Bike Parking Slots")
    axes[1].tick_params(axis="x", rotation=8)

    for ax in axes:
        sns.despine(ax=ax)

    fig.suptitle(
        "Fig 4.3: Graded Meteorological Risk Scoring & Spatial Bike Parking Allocation",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(
        FIG_DIR / "Fig_4_3_Risk_And_Parking_Distribution.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def fig4_corridor_eda(segments_df: pd.DataFrame) -> None:
    """Fig 3.1: Exploratory scatter of NTE cycling segments."""
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=300)
    scatter = ax.scatter(
        segments_df["distance_km"],
        segments_df["elevation_gain_m"],
        s=segments_df["public_bike_parking_slots"] * 1.4,
        c=segments_df["shade_ratio"],
        cmap="YlGnBu",
        edgecolors="#0F172A",
        linewidth=0.9,
        alpha=0.9,
    )
    for _, row in segments_df.iterrows():
        ax.annotate(
            row["end_hub_name"],
            (row["distance_km"], row["elevation_gain_m"]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8.5,
            color="#1E293B",
        )

    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Shade Coverage Ratio (0–1)")
    ax.set_xlabel("Segment Distance (km)")
    ax.set_ylabel("Elevation Gain (m)")
    ax.set_title(
        "Fig 3.1: New Territories East Corridor Segments (Bubble Size = Bike Parking Slots)",
        fontweight="bold",
        pad=12,
    )
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "Fig_3_1_Corridor_Segments_EDA.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    detail_df = pd.read_csv(DATA_DIR / "simulation_48_scenarios.csv")
    summary_df = pd.read_csv(DATA_DIR / "simulation_summary.csv")
    segments_df = pd.read_csv(DATA_DIR / "cycling_segments.csv")

    fig1_kpi_comparison(summary_df)
    fig2_overrun_by_group(detail_df)
    fig3_weather_risk_profile(detail_df)
    fig4_corridor_eda(segments_df)

    print("All 4 publication-grade 300 DPI figures exported to data/processed/figures/:")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()