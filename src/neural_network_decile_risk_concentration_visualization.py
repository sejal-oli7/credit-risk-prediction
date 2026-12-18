"""
Decile-wise Risk Concentration Visualization
Home Credit Default Risk Prediction

Creates validation-only visualizations:
1. Decile-wise observed default rate
2. Cumulative gains curve
3. Cumulative lift curve
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

DECILE_FILE = REPORT_DIR / "neural_network_decile_risk_concentration.csv"
GAINS_FILE = REPORT_DIR / "neural_network_cumulative_gains.csv"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load results
# --------------------------------------------------

print("=" * 75)
print("DECILE RISK CONCENTRATION VISUALIZATION")
print("=" * 75)

decile_df = pd.read_csv(DECILE_FILE)
gains_df = pd.read_csv(GAINS_FILE)

required_decile_columns = [
    "Risk_Decile",
    "Observed_Default_Rate",
    "Decile_Lift",
]

required_gains_columns = [
    "Cumulative_Applicant_Share",
    "Cumulative_Default_Capture_Rate",
    "Random_Baseline_Capture_Rate",
    "Cumulative_Lift",
]

for column in required_decile_columns:
    if column not in decile_df.columns:
        raise ValueError(f"Missing decile column: {column}")

for column in required_gains_columns:
    if column not in gains_df.columns:
        raise ValueError(f"Missing gains column: {column}")

decile_df = decile_df.sort_values("Risk_Decile")
gains_df = gains_df.sort_values("Risk_Decile")

print(f"Deciles loaded: {len(decile_df)}")
print(f"Cumulative records loaded: {len(gains_df)}")


# --------------------------------------------------
# 3. Decile-wise observed default rate
# --------------------------------------------------

print("\nCreating decile default-rate plot...")

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    decile_df["Risk_Decile"],
    decile_df["Observed_Default_Rate"] * 100,
)

ax.set_title("Observed Default Rate by Risk Decile")
ax.set_xlabel("Risk Decile (1 = Highest Risk)")
ax.set_ylabel("Observed Default Rate (%)")
ax.set_xticks(range(1, 11))
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

output_path = (
    FIGURE_DIR / "neural_network_decile_observed_default_rate.png"
)

fig.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Saved: {output_path}")


# --------------------------------------------------
# 4. Cumulative gains curve
# --------------------------------------------------

print("\nCreating cumulative gains plot...")

fig, ax = plt.subplots(figsize=(9, 7))

x = gains_df["Cumulative_Applicant_Share"] * 100
y = gains_df["Cumulative_Default_Capture_Rate"] * 100
random = gains_df["Random_Baseline_Capture_Rate"] * 100

ax.plot(
    x,
    y,
    marker="o",
    linewidth=2,
    label="Model Cumulative Gains",
)

ax.plot(
    x,
    random,
    linestyle="--",
    linewidth=1.5,
    label="Random Baseline",
)

ax.set_title("Cumulative Gains Curve")
ax.set_xlabel("Cumulative Population Selected (%)")
ax.set_ylabel("Cumulative Defaults Captured (%)")
ax.set_xlim(0, 100)
ax.set_ylim(0, 105)
ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

output_path = FIGURE_DIR / "neural_network_cumulative_gains_curve.png"

fig.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Saved: {output_path}")


# --------------------------------------------------
# 5. Cumulative lift curve
# --------------------------------------------------

print("\nCreating cumulative lift plot...")

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(
    x,
    gains_df["Cumulative_Lift"],
    marker="o",
    linewidth=2,
    label="Cumulative Lift",
)

ax.axhline(
    y=1.0,
    linestyle="--",
    linewidth=1.5,
    label="Random Baseline (1.0)",
)

ax.set_title("Cumulative Lift by Selected Population")
ax.set_xlabel("Cumulative Population Selected (%)")
ax.set_ylabel("Cumulative Lift")
ax.set_xlim(0, 100)
ax.set_ylim(bottom=0)
ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

output_path = FIGURE_DIR / "neural_network_cumulative_lift_curve.png"

fig.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Saved: {output_path}")


# --------------------------------------------------
# 6. Final verification
# --------------------------------------------------

print("\nVISUALIZATION OUTPUT VERIFICATION")
print("-" * 75)

output_files = [
    FIGURE_DIR / "neural_network_decile_observed_default_rate.png",
    FIGURE_DIR / "neural_network_cumulative_gains_curve.png",
    FIGURE_DIR / "neural_network_cumulative_lift_curve.png",
]

for file_path in output_files:
    if file_path.exists() and file_path.stat().st_size > 0:
        print(f"PASS: {file_path.name}")
    else:
        raise FileNotFoundError(f"Visualization missing: {file_path}")

print("\n" + "=" * 75)
print("ALL DECILE VISUALIZATIONS COMPLETED")
print("Validation predictions only.")
print("Independent test set was not accessed.")
print("=" * 75)
