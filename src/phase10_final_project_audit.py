from pathlib import Path
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(".")
SRC = ROOT / "src"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
DATA = ROOT / "data"


print("=" * 70)
print("PHASE 10 — FINAL PROJECT AUDIT")
print("=" * 70)


# ============================================================
# 1. DIRECTORY INVENTORY
# ============================================================

print("\n" + "=" * 70)
print("1. PROJECT DIRECTORIES")
print("=" * 70)

for directory in [
    SRC,
    DATA,
    RESULTS,
    MODELS,
]:

    exists = directory.exists()

    print(
        f"{str(directory):15} "
        f"{'OK' if exists else 'MISSING'}"
    )


# ============================================================
# 2. SOURCE CODE INVENTORY
# ============================================================

print("\n" + "=" * 70)
print("2. SOURCE CODE INVENTORY")
print("=" * 70)

source_files = sorted(
    SRC.glob("*.py")
)

for file in source_files:

    print(
        f"[OK] {file}"
    )

print(
    f"\nTotal Python scripts: "
    f"{len(source_files)}"
)


# ============================================================
# 3. RESULTS INVENTORY
# ============================================================

print("\n" + "=" * 70)
print("3. RESULTS INVENTORY")
print("=" * 70)

result_files = sorted(
    RESULTS.iterdir()
) if RESULTS.exists() else []

csv_files = [
    f for f in result_files
    if f.suffix.lower() == ".csv"
]

figure_files = [
    f for f in result_files
    if f.suffix.lower() in {
        ".png",
        ".jpg",
        ".jpeg",
        ".pdf",
    }
]

other_result_files = [
    f for f in result_files
    if f not in csv_files
    and f not in figure_files
]

print(
    f"CSV results:     {len(csv_files)}"
)

print(
    f"Figures:         {len(figure_files)}"
)

print(
    f"Other results:   {len(other_result_files)}"
)


# ============================================================
# 4. CSV INVENTORY
# ============================================================

print("\nCSV FILES")

for file in csv_files:

    try:

        df = pd.read_csv(file)

        print(
            f"[OK] {file.name:<55} "
            f"rows={len(df):<8} "
            f"cols={len(df.columns)}"
        )

    except Exception as exc:

        print(
            f"[WARN] {file.name:<55} "
            f"{exc}"
        )


# ============================================================
# 5. FIGURE INVENTORY
# ============================================================

print("\n" + "=" * 70)
print("4. FIGURE INVENTORY")
print("=" * 70)

for file in figure_files:

    size_kb = (
        file.stat().st_size / 1024
    )

    print(
        f"[OK] {file.name:<60} "
        f"{size_kb:.1f} KB"
    )


# ============================================================
# 6. MODEL INVENTORY
# ============================================================

print("\n" + "=" * 70)
print("5. MODEL INVENTORY")
print("=" * 70)

model_files = sorted(
    MODELS.iterdir()
) if MODELS.exists() else []

for file in model_files:

    size_mb = (
        file.stat().st_size
        / (1024 * 1024)
    )

    print(
        f"[OK] {file.name:<45} "
        f"{size_mb:.2f} MB"
    )

print(
    f"\nTotal saved models: "
    f"{len(model_files)}"
)


# ============================================================
# 7. DOCUMENTATION INVENTORY
# ============================================================

print("\n" + "=" * 70)
print("6. DOCUMENTATION")
print("=" * 70)

documentation = [
    ROOT / "README.md",
    ROOT / "AI_TEXT_DETECTOR_RESEARCH_REPORT.md",
    ROOT / "research_experiment_log.md",
]

for file in documentation:

    if file.exists():

        lines = len(
            file.read_text(
                encoding="utf-8"
            ).splitlines()
        )

        print(
            f"[OK] {file.name:<45} "
            f"{lines} lines"
        )

    else:

        print(
            f"[MISSING] {file.name}"
        )


# ============================================================
# 8. KEY PHASE FILES
# ============================================================

print("\n" + "=" * 70)
print("7. KEY PHASE IMPLEMENTATIONS")
print("=" * 70)

phase_files = {

    "Phase 5": [
        "analyze_detector_disagreement.py",
        "analyze_disagreement_features.py",
        "detector_prediction_matrix.py",
        "plot_disagreement_features.py",
    ],

    "Phase 6": [
        "create_humanization_dataset.py",
        "humanization_linguistic_features.py",
        "run_humanization_detectors.py",
        "run_linguistic_humanization_detector.py",
        "combined_humanization_analysis.py",
        "plot_humanization_results.py",
    ],

    "Phase 7": [
        "phase7_feature_detection_correlation.py",
        "phase7_individual_feature_changes.py",
        "phase7_feature_detector_relationship.py",
        "phase7_multivariate_model.py",
        "merge_phase7_detector_predictions.py",
        "phase7_cross_detector_feature_analysis.py",
        "phase7_research_contribution_ranking.py",
        "phase7_final_figures.py",
    ],

    "Phase 8": [
        "phase8_multiseed_robustness.py",
        "phase8_collapse_stability.py",
        "phase8_feature_ranking_stability.py",
        "phase8_statistical_sensitivity.py",
        "phase8_final_validation_summary.py",
    ],

    "Phase 9": [
        "train_and_save_detector_models.py",
        "detector_app.py",
        "phase9_application_validation.py",
    ],
}


for phase, expected_files in phase_files.items():

    print(f"\n{phase}:")

    for filename in expected_files:

        path = SRC / filename

        if path.exists():
            print(f"  [OK] {filename}")
        else:
            print(f"  [MISSING] {filename}")


# ============================================================
# 9. IMPORTANT FINAL OUTPUTS
# ============================================================

print("\n" + "=" * 70)
print("8. IMPORTANT FINAL OUTPUTS")
print("=" * 70)

important_files = [

    # --------------------------------------------------------
    # Phase 5 — Detector disagreement
    # --------------------------------------------------------

    "detector_disagreement_summary.csv",
    "detector_disagreements.csv",
    "pairwise_disagreement.csv",
    "pairwise_disagreement_by_class.csv",
    "detector_performance_from_matrix.csv",

    # --------------------------------------------------------
    # Phase 6 — Controlled humanization
    # --------------------------------------------------------

    "combined_humanization_results.csv",
    "humanization_collapse_summary.csv",
    "humanization_detector_results.csv",
    "humanization_detector_individual_predictions.csv",
    "humanization_linguistic_detector_results.csv",
    "humanization_linguistic_predictions.csv",

    # --------------------------------------------------------
    # Phase 7 — Feature / detector relationships
    # --------------------------------------------------------

    "phase7_research_contribution_ranking.csv",
    "phase7_multivariate_summary.csv",
    "phase7_feature_detection_correlations.csv",
    "phase7_feature_detector_relationships.csv",
    "phase7_cross_detector_dataset.csv",

    # --------------------------------------------------------
    # Phase 8 — Robustness / validation
    # --------------------------------------------------------

    "phase8_multiseed_summary.csv",
    "phase8_collapse_stability_summary.csv",
    "phase8_sensitivity_summary.csv",
    "phase8_final_validation_summary.csv",
    "phase8_feature_ranking_stability.csv",
    "phase8_direction_stability.csv",

    # --------------------------------------------------------
    # Phase 9 — Interactive application
    # --------------------------------------------------------

    "phase9_application_validation_metrics.csv",
    "phase9_application_validation_confusion_matrices.csv",
    "phase9_application_validation_predictions.csv",

    # --------------------------------------------------------
    # Phase 10 — Audit
    # --------------------------------------------------------

]

missing = []

for filename in important_files:

    path = RESULTS / filename

    if path.exists():

        print(
            f"[OK] {filename}"
        )

    else:

        print(
            f"[MISSING] {filename}"
        )

        missing.append(filename)


# ============================================================
# 10. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("9. FINAL PROJECT STATUS")
print("=" * 70)

if not missing:

    status = "COMPLETE"

else:

    status = "REVIEW REQUIRED"


print(
    f"\nPROJECT STATUS: {status}"
)

print(
    f"Source scripts : {len(source_files)}"
)

print(
    f"CSV results    : {len(csv_files)}"
)

print(
    f"Figures        : {len(figure_files)}"
)

print(
    f"Models         : {len(model_files)}"
)

print(
    f"Missing key outputs: {len(missing)}"
)


# ============================================================
# 11. FINAL RESEARCH STATEMENT
# ============================================================

print("\n" + "=" * 70)
print("10. FINAL RESEARCH STATEMENT")
print("=" * 70)

print(
    """
The project experimentally investigates AI-text detector
behaviour under controlled progressive humanization.

The study evaluates multiple detector families, measures
detector disagreement, tracks detection degradation as
humanization increases, identifies linguistic feature
trajectories associated with degradation, and tests the
robustness of the findings across multiple training seeds
and statistical sensitivity conditions.

The final application packages the trained detector families
into an interactive research prototype.

The strongest conclusion is not a universal humanization
threshold, but reproducible evidence that controlled
humanization progressively reduces detector performance and
that this degradation is associated with measurable
linguistic changes.
"""
)


# ============================================================
# SAVE AUDIT
# ============================================================

audit_file = (
    RESULTS /
    "phase10_final_project_audit.txt"
)

audit_lines = [
    "AI TEXT DETECTOR RESEARCH — FINAL PROJECT AUDIT",
    "",
    f"Source scripts: {len(source_files)}",
    f"CSV results: {len(csv_files)}",
    f"Figures: {len(figure_files)}",
    f"Models: {len(model_files)}",
    f"Missing key outputs: {len(missing)}",
    f"Project status: {status}",
    "",
    "Audit complete.",
]

audit_file.write_text(
    "\n".join(audit_lines),
    encoding="utf-8"
)


print(
    f"\nSaved: {audit_file}"
)

print("\n" + "=" * 70)
print("PHASE 10 STEP 1 COMPLETE")
print("=" * 70)