import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


RESULTS_DIR = Path("results")

INPUT_FILE = (
    RESULTS_DIR /
    "combined_humanization_results.csv"
)


# ============================================================
# LOAD RESULTS
# ============================================================

df = pd.read_csv(INPUT_FILE)

x = df["actual_edit_percentage"]


# ============================================================
# FIGURE 1 — THREE DETECTOR CURVES
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    x,
    df["linguistic_ai_detection_rate"] * 100,
    marker="o",
    label="Linguistic Detector"
)

plt.plot(
    x,
    df["lr_ai_detection_rate"] * 100,
    marker="o",
    label="TF-IDF + Logistic Regression"
)

plt.plot(
    x,
    df["svm_ai_detection_rate"] * 100,
    marker="o",
    label="TF-IDF + Linear SVM"
)

plt.axhline(
    50,
    linestyle="--",
    label="50% Detection Threshold"
)

plt.xlabel(
    "Actual Lexical Modification (%)"
)

plt.ylabel(
    "AI Detection Rate (%)"
)

plt.title(
    "Detector Sensitivity Under Progressive Lexical Modification"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

file1 = (
    RESULTS_DIR /
    "humanization_detector_curves.png"
)

plt.savefig(
    file1,
    dpi=300
)

plt.close()

print(
    "Saved:",
    file1
)


# ============================================================
# FIGURE 2 — MEAN DETECTOR PERFORMANCE
# ============================================================

plt.figure(figsize=(9, 6))

plt.plot(
    x,
    df["mean_detector_detection"] * 100,
    marker="o"
)

plt.axhline(
    50,
    linestyle="--",
    label="50% Threshold"
)

plt.xlabel(
    "Actual Lexical Modification (%)"
)

plt.ylabel(
    "Mean AI Detection Rate (%)"
)

plt.title(
    "Mean Detector Performance Under Progressive Modification"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

file2 = (
    RESULTS_DIR /
    "mean_humanization_detection_curve.png"
)

plt.savefig(
    file2,
    dpi=300
)

plt.close()

print(
    "Saved:",
    file2
)


# ============================================================
# FIGURE 3 — DETECTOR DISAGREEMENT
# ============================================================

plt.figure(figsize=(9, 6))

plt.plot(
    x,
    df["detector_detection_range"] * 100,
    marker="o"
)

plt.xlabel(
    "Actual Lexical Modification (%)"
)

plt.ylabel(
    "Detection-Rate Range (percentage points)"
)

plt.title(
    "Detector Disagreement Across Humanization Levels"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

file3 = (
    RESULTS_DIR /
    "humanization_detector_disagreement.png"
)

plt.savefig(
    file3,
    dpi=300
)

plt.close()

print(
    "Saved:",
    file3
)


# ============================================================
# FIGURE 4 — NUMBER OF DETECTORS ABOVE 50%
# ============================================================

plt.figure(figsize=(9, 6))

plt.plot(
    x,
    df["detectors_above_50pct"],
    marker="o"
)

plt.yticks(
    [0, 1, 2, 3]
)

plt.xlabel(
    "Actual Lexical Modification (%)"
)

plt.ylabel(
    "Number of Detectors Above 50% Detection"
)

plt.title(
    "Detector Survival During Progressive Modification"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

file4 = (
    RESULTS_DIR /
    "detector_survival_curve.png"
)

plt.savefig(
    file4,
    dpi=300
)

plt.close()

print(
    "Saved:",
    file4
)


# ============================================================
# SUMMARY
# ============================================================

print("\n========================================")
print("PHASE 6 STEP 5 COMPLETE")
print("========================================")

print("Generated figures:")

print(file1)
print(file2)
print(file3)
print(file4)