"""
paper_evidence_matrix.py

Build a traceable evidence matrix for the research paper.

Generates:
    paper/paper_evidence_matrix.csv
    paper/paper_evidence_matrix.md
    paper/paper_evidence_source_inventory.csv

The matrix classifies evidence into:

    CORE PAPER
    SUPPORTING EVIDENCE
    GUIDE / PRESENTATION
    APPLICATION / DEMO
    CORE CONCLUSION

The purpose is to maintain a direct chain:

    Research claim
        ↓
    Evidence ID
        ↓
    Experiment / phase
        ↓
    Result file
        ↓
    Source script

This makes the research easier to:
    - write into a 2–3 page paper
    - explain to a guide
    - prepare conference slides
    - audit later
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"
SRC_DIR = PROJECT_ROOT / "src"
PAPER_DIR = PROJECT_ROOT / "paper"

REPORT_FILE = PROJECT_ROOT / "AI_TEXT_DETECTOR_RESEARCH_REPORT.md"
LOG_FILE = PROJECT_ROOT / "research_experiment_log.md"

CSV_OUTPUT = PAPER_DIR / "paper_evidence_matrix.csv"
MD_OUTPUT = PAPER_DIR / "paper_evidence_matrix.md"
INVENTORY_OUTPUT = PAPER_DIR / "paper_evidence_source_inventory.csv"


# ============================================================
# MATRIX SCHEMA
# ============================================================

COLUMNS = [
    "evidence_id",
    "research_question",
    "claim",
    "phase",
    "experiment",
    "dataset_or_sample",
    "key_metric",
    "key_result",
    "statistical_evidence",
    "interpretation",
    "evidence_strength",
    "claim_status",

    # NEW PAPER PRIORITY CLASSIFICATION
    "paper_priority",
    "paper_priority_reason",

    "paper_section",
    "proposed_table",
    "proposed_figure",
    "source_result_file",
    "source_script",
    "guide_explanation",
    "conference_message",
    "caveat",
]


# ============================================================
# GENERAL HELPERS
# ============================================================

def ensure_directories() -> None:
    """Create output directory."""
    PAPER_DIR.mkdir(parents=True, exist_ok=True)


def relative_path(path: Path) -> str:
    """Return project-relative path."""
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def safe_read_csv(path: Path) -> Optional[pd.DataFrame]:
    """Safely load a CSV."""
    try:
        return pd.read_csv(path)
    except Exception as exc:
        print(
            f"[WARN] Could not read "
            f"{relative_path(path)}: {exc}"
        )
        return None


def find_result_files() -> List[Path]:
    """Find all result artifacts."""
    if not RESULTS_DIR.exists():
        return []

    return sorted(
        [
            p
            for p in RESULTS_DIR.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {
                ".csv",
                ".png",
                ".txt",
            }
        ]
    )


def find_source_files() -> List[Path]:
    """Find all Python source files."""
    if not SRC_DIR.exists():
        return []

    return sorted(SRC_DIR.rglob("*.py"))


def phase_from_filename(filename: str) -> str:
    """Infer phase from result filename."""
    name = filename.lower()

    if "phase10" in name:
        return "Phase 10"

    if "phase9" in name:
        return "Phase 9"

    if "phase8" in name:
        return "Phase 8"

    if "phase7" in name:
        return "Phase 7"

    if (
        "humanization" in name
        or "humanized" in name
    ):
        return "Phase 6"

    if (
        "disagreement" in name
        or "detector_prediction" in name
    ):
        return "Phase 5"

    return "Earlier / Supporting"


def find_matching_scripts(
    result_filename: str,
    source_files: List[Path],
) -> List[str]:
    """Find source scripts related to a result file."""
    stem = Path(result_filename).stem.lower()

    matches = []

    for source in source_files:
        source_stem = source.stem.lower()

        if (
            source_stem in stem
            or stem in source_stem
        ):
            matches.append(relative_path(source))

    return matches


def locate_result(patterns: List[str]) -> List[str]:
    """Find result files matching supplied patterns."""
    matches = []

    for path in find_result_files():

        name = path.name.lower()

        if any(
            pattern.lower() in name
            for pattern in patterns
        ):
            matches.append(relative_path(path))

    return matches


def format_pct(value) -> str:
    """Format proportion or percentage."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "N/A"

    if abs(value) <= 1:
        return f"{value * 100:.1f}%"

    return f"{value:.2f}%"


# ============================================================
# SOURCE INVENTORY
# ============================================================

def build_source_inventory() -> pd.DataFrame:
    """
    Build inventory of all result artifacts.

    This gives the project a machine-readable record of
    the available experimental evidence.
    """

    rows = []

    source_files = find_source_files()

    for result in find_result_files():

        row = {
            "result_file": relative_path(result),
            "file_type": result.suffix.lower(),
            "phase": phase_from_filename(result.name),
            "matching_scripts": "; ".join(
                find_matching_scripts(
                    result.name,
                    source_files,
                )
            ),
        }

        if result.suffix.lower() == ".csv":

            df = safe_read_csv(result)

            if df is not None:

                row["rows"] = len(df)
                row["columns"] = len(df.columns)

                row["column_names"] = ", ".join(
                    str(c)
                    for c in df.columns
                )

            else:

                row["rows"] = ""
                row["columns"] = ""
                row["column_names"] = ""

        else:

            row["rows"] = ""
            row["columns"] = ""
            row["column_names"] = ""

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# EVIDENCE PRIORITY CLASSIFICATION
# ============================================================

def classify_paper_priority(
    evidence_id: str,
) -> tuple[str, str]:

    """
    Assign each finding to the appropriate communication layer.

    CORE PAPER:
        Essential to the 2–3 page paper.

    SUPPORTING EVIDENCE:
        Useful to support the main argument but should not consume
        significant paper space.

    GUIDE / PRESENTATION:
        Useful for explaining the project to a guide or audience.

    APPLICATION / DEMO:
        Useful for demonstrating the implemented system.

    CORE CONCLUSION:
        The central integrated conclusion of the research.
    """

    classification = {

        "E01": (
            "SUPPORTING EVIDENCE",
            "Establishes detector-family disagreement and motivates "
            "the need for controlled robustness testing."
        ),

        "E02": (
            "SUPPORTING EVIDENCE",
            "Provides additional detail on detector complementarity "
            "but can be condensed into the Phase 5 result."
        ),

        "E03": (
            "CORE PAPER",
            "This is one of the central empirical findings: "
            "progressive humanization reduces AI detection."
        ),

        "E04": (
            "CORE PAPER",
            "Provides the primary measured collapse result and "
            "quantifies the main degradation region."
        ),

        "E05": (
            "CORE PAPER",
            "Directly connects progressive humanization with "
            "measurable linguistic feature trajectories."
        ),

        "E06": (
            "SUPPORTING EVIDENCE",
            "Useful for identifying candidate linguistic features, "
            "but feature ranking should not dominate the short paper."
        ),

        "E07": (
            "GUIDE / PRESENTATION",
            "Important methodological qualification showing that "
            "feature associations do not automatically produce a "
            "strong multivariate predictive model."
        ),

        "E08": (
            "CORE PAPER",
            "Provides strong robustness evidence that degradation "
            "is not explained by a single random training seed."
        ),

        "E09": (
            "SUPPORTING EVIDENCE",
            "Strong seed-level detail supporting the robustness claim, "
            "but too specific to require separate paper space."
        ),

        "E10": (
            "SUPPORTING EVIDENCE",
            "Strengthens the reproducibility of linguistic trajectories "
            "across humanization levels."
        ),

        "E11": (
            "CORE PAPER",
            "Essential sensitivity qualification showing that the "
            "exact threshold changes while the overall degradation "
            "pattern remains."
        ),

        "E12": (
            "APPLICATION / DEMO",
            "Demonstrates practical implementation and validation, "
            "but is not central to the scientific research question."
        ),

        "E13": (
            "CORE CONCLUSION",
            "This is the integrated contribution of Phases 6–8 "
            "and should anchor the paper conclusion."
        ),
    }

    return classification.get(
        evidence_id,
        (
            "SUPPORTING EVIDENCE",
            "Automatically retained as supporting evidence."
        ),
    )


# ============================================================
# EVIDENCE RECORDS
# ============================================================

def build_major_evidence() -> List[Dict[str, str]]:

    evidence = []

    # --------------------------------------------------------
    # PHASE 5
    # --------------------------------------------------------

    evidence.append({
        "evidence_id": "E01",
        "research_question": "RQ1",
        "claim": (
            "Detector disagreement is substantial, particularly "
            "across linguistic and TF-IDF detector families."
        ),
        "phase": "Phase 5",
        "experiment": "Detector disagreement analysis",
        "dataset_or_sample": (
            "Research detector evaluation set"
        ),
        "key_metric": "Detector disagreement",
        "key_result": (
            "Substantial disagreement was observed; TF-IDF "
            "detectors disagreed less with each other than "
            "with the linguistic detector."
        ),
        "statistical_evidence": (
            "Phase 5 disagreement and pairwise detector analyses."
        ),
        "interpretation": (
            "AI-text detection behavior is detector-family "
            "dependent rather than uniform."
        ),
        "evidence_strength": "Strong",
        "claim_status": "Established",
        "paper_section": (
            "Results — Detector disagreement"
        ),
        "proposed_table": "Table 1",
        "proposed_figure": "Figure 1",
        "source_result_file": "; ".join(
            locate_result([
                "detector_disagreement_summary",
                "pairwise_disagreement",
            ])
        ),
        "source_script": (
            "src/analyze_detector_disagreement.py; "
            "src/detector_prediction_matrix.py"
        ),
        "guide_explanation": (
            "Different detector families do not consistently "
            "make the same decisions on the same texts."
        ),
        "conference_message": (
            "AI detection is not a single uniform measurement."
        ),
        "caveat": (
            "Disagreement is specific to the detector families "
            "and evaluation data used."
        ),
    })

    evidence.append({
        "evidence_id": "E02",
        "research_question": "RQ1",
        "claim": (
            "TF-IDF detector families show greater complementarity "
            "with one another than with the linguistic detector."
        ),
        "phase": "Phase 5",
        "experiment": "Detector complementarity analysis",
        "dataset_or_sample": (
            "Research detector evaluation set"
        ),
        "key_metric": "Pairwise disagreement",
        "key_result": (
            "TF-IDF detectors disagree much less with each other "
            "than with the linguistic detector."
        ),
        "statistical_evidence": (
            "Phase 5 pairwise disagreement results."
        ),
        "interpretation": (
            "Detector architecture influences classification behavior."
        ),
        "evidence_strength": "Strong",
        "claim_status": "Established",
        "paper_section": (
            "Results — Detector disagreement"
        ),
        "proposed_table": "Table 1",
        "proposed_figure": "Figure 1",
        "source_result_file": "; ".join(
            locate_result([
                "pairwise_disagreement",
            ])
        ),
        "source_script": (
            "src/detector_prediction_matrix.py"
        ),
        "guide_explanation": (
            "The two TF-IDF detectors behave more similarly "
            "to each other than either does to the linguistic detector."
        ),
        "conference_message": (
            "Detector architecture shapes what counts as AI-like."
        ),
        "caveat": (
            "This does not establish that one detector family "
            "is universally superior."
        ),
    })

    # --------------------------------------------------------
    # PHASE 6
    # --------------------------------------------------------

    humanization_file = (
        RESULTS_DIR /
        "humanization_detector_results.csv"
    )

    humanization_df = safe_read_csv(
        humanization_file
    )

    humanization_result = (
        "Controlled humanization produced a strong progressive "
        "decline in AI detection."
    )

    if humanization_df is not None:

        required = {
            "lr_ai_detection_rate",
            "svm_ai_detection_rate",
        }

        if required.issubset(
            set(humanization_df.columns)
        ):

            try:

                lr_start = humanization_df[
                    "lr_ai_detection_rate"
                ].iloc[0]

                lr_end = humanization_df[
                    "lr_ai_detection_rate"
                ].iloc[-1]

                svm_start = humanization_df[
                    "svm_ai_detection_rate"
                ].iloc[0]

                svm_end = humanization_df[
                    "svm_ai_detection_rate"
                ].iloc[-1]

                humanization_result = (
                    f"LR detection changed from "
                    f"{format_pct(lr_start)} to "
                    f"{format_pct(lr_end)}; "
                    f"SVM changed from "
                    f"{format_pct(svm_start)} to "
                    f"{format_pct(svm_end)}."
                )

            except Exception:
                pass

    evidence.append({
        "evidence_id": "E03",
        "research_question": "RQ2",
        "claim": (
            "Controlled humanization progressively reduces "
            "AI detection by TF-IDF detectors."
        ),
        "phase": "Phase 6",
        "experiment": (
            "Progressive humanization detector evaluation"
        ),
        "dataset_or_sample": (
            "6,000 humanized AI samples across six "
            "requested levels"
        ),
        "key_metric": "AI detection rate",
        "key_result": humanization_result,
        "statistical_evidence": (
            "Phase 6 detector-rate curves and per-level results."
        ),
        "interpretation": (
            "Increasing controlled humanization produces a "
            "strong decline in detector performance."
        ),
        "evidence_strength": "Strong",
        "claim_status": "Established",
        "paper_section": (
            "Results — Humanization and detection degradation"
        ),
        "proposed_table": "Table 2",
        "proposed_figure": "Figure 2",
        "source_result_file": (
            "results/humanization_detector_results.csv; "
            "results/humanization_detector_curves.png"
        ),
        "source_script": (
            "src/run_humanization_detectors.py"
        ),
        "guide_explanation": (
            "As AI text is progressively edited toward "
            "human-like text, both TF-IDF detectors lose "
            "the ability to identify it as AI."
        ),
        "conference_message": (
            "Controlled humanization acts as a systematic "
            "stress test for AI detectors."
        ),
        "caveat": (
            "Results apply to the experimental humanization "
            "procedure and detector models used."
        ),
    })

    evidence.append({
        "evidence_id": "E04",
        "research_question": "RQ2",
        "claim": (
            "Under the primary 50% detection criterion, "
            "TF-IDF detector performance first falls below "
            "50% at approximately 30% actual editing."
        ),
        "phase": "Phase 6",
        "experiment": "Detection collapse analysis",
        "dataset_or_sample": (
            "Humanization levels 0.0–0.5"
        ),
        "key_metric": (
            "First measured AI detection rate below 50%"
        ),
        "key_result": (
            "LR and SVM first fall below 50% detection at "
            "the 0.30 requested level, corresponding to "
            "29.81% actual editing."
        ),
        "statistical_evidence": (
            "At 29.81% actual editing: LR detection = 48.2%; "
            "SVM detection = 40.2%."
        ),
        "interpretation": (
            "A major loss of detection occurs around the "
            "30% measured editing point."
        ),
        "evidence_strength": "Strong",
        "claim_status": "Established",
        "paper_section": (
            "Results — Humanization and detection degradation"
        ),
        "proposed_table": "Table 2",
        "proposed_figure": "Figure 2",
        "source_result_file": (
            "results/humanization_detector_results.csv; "
            "results/humanization_collapse_summary.csv"
        ),
        "source_script": (
            "src/run_humanization_detectors.py; "
            "src/combined_humanization_analysis.py"
        ),
        "guide_explanation": (
            "Both TF-IDF detectors cross below 50% AI detection "
            "at roughly 30% measured editing."
        ),
        "conference_message": (
            "Detector collapse appears in a reproducible "
            "measured editing region, not at a universal threshold."
        ),
        "caveat": (
            "This is not a universal 30% threshold; it is a "
            "measured result for this experimental setup."
        ),
    })

    # --------------------------------------------------------
    # PHASE 7
    # --------------------------------------------------------

    evidence.append({
        "evidence_id": "E05",
        "research_question": "RQ3",
        "claim": (
            "Several linguistic features show reproducible "
            "trajectories as humanization increases."
        ),
        "phase": "Phase 7",
        "experiment": (
            "Individual feature change and edit-level "
            "correlation analysis"
        ),
        "dataset_or_sample": (
            "5,000 Phase 7 feature-change rows"
        ),
        "key_metric": (
            "Spearman correlation with edit level"
        ),
        "key_result": (
            "Strongest associations include stopword ratio "
            "(−0.640), noun ratio (+0.541), modifier ratio "
            "(+0.445), repetition ratio (−0.404), and "
            "type-token ratio (+0.404)."
        ),
        "statistical_evidence": (
            "Phase 7 feature correlations; Phase 8 sensitivity "
            "analysis reports n=5000 for the main correlations."
        ),
        "interpretation": (
            "Humanization is accompanied by systematic changes "
            "in measurable linguistic properties."
        ),
        "evidence_strength": "Strong",
        "claim_status": "Established",
        "paper_section": (
            "Results — Linguistic feature changes"
        ),
        "proposed_table": "Table 3",
        "proposed_figure": "Figure 3",
        "source_result_file": (
            "results/phase7_individual_feature_changes.csv; "
            "results/phase7_feature_detection_correlations.csv"
        ),
        "source_script": (
            "src/phase7_individual_feature_changes.py; "
            "src/phase7_feature_detection_correlation.py"
        ),
        "guide_explanation": (
            "Several linguistic properties move consistently "
            "with increasing humanization."
        ),
        "conference_message": (
            "Humanization leaves measurable linguistic trajectories."
        ),
        "caveat": (
            "Correlation does not establish causal influence "
            "on detector decisions."
        ),
    })

    evidence.append({
        "evidence_id": "E06",
        "research_question": "RQ3",
        "claim": (
            "Stopword ratio is the strongest overall Phase 7 "
            "research candidate under the evidence-ranking framework."
        ),
        "phase": "Phase 7",
        "experiment": (
            "Research contribution feature ranking"
        ),
        "dataset_or_sample": (
            "38 integrated research-evidence rows"
        ),
        "key_metric": "Normalized evidence score",
        "key_result": (
            "Stopword ratio ranked #1 in the Phase 7 "
            "evidence-ranking framework."
        ),
        "statistical_evidence": (
            "Phase 7 research contribution ranking."
        ),
        "interpretation": (
            "Stopword ratio combines strong edit-level "
            "association with detector-related evidence."
        ),
        "evidence_strength": "Moderate-Strong",
        "claim_status": "Supported",
        "paper_section": "Results — Feature evidence",
        "proposed_table": "Table 3",
        "proposed_figure": "Figure 3",
        "source_result_file": (
            "results/phase7_research_contribution_ranking.csv"
        ),
        "source_script": (
            "src/phase7_research_contribution_ranking.py"
        ),
        "guide_explanation": (
            "Stopword ratio was the highest-ranked candidate "
            "when multiple evidence dimensions were combined."
        ),
        "conference_message": (
            "A small set of linguistic features consistently "
            "emerges as informative."
        ),
        "caveat": (
            "The ranking is an evidence-integration framework, "
            "not proof of causal importance."
        ),
    })

    evidence.append({
        "evidence_id": "E07",
        "research_question": "RQ3",
        "claim": (
            "The Phase 7 multivariate linear model has limited "
            "out-of-sample explanatory power."
        ),
        "phase": "Phase 7",
        "experiment": (
            "Multivariate model with grouped cross-validation"
        ),
        "dataset_or_sample": (
            "5,000 usable rows; 30 feature-change variables"
        ),
        "key_metric": "Cross-validated R²",
        "key_result": (
            "Mean CV R² = 0.0112; training R² = 0.0602."
        ),
        "statistical_evidence": (
            "Five-fold grouped cross-validation; "
            "CV R² SD = 0.0176."
        ),
        "interpretation": (
            "Feature associations exist, but this linear "
            "model does not strongly explain held-out variation."
        ),
        "evidence_strength": "Moderate",
        "claim_status": "Supported",
        "paper_section": (
            "Results — Multivariate analysis"
        ),
        "proposed_table": "Table 3",
        "proposed_figure": "—",
        "source_result_file": (
            "results/phase7_multivariate_summary.csv; "
            "results/phase7_multivariate_coefficients.csv; "
            "results/phase7_multivariate_permutation_importance.csv"
        ),
        "source_script": (
            "src/phase7_multivariate_model.py"
        ),
        "guide_explanation": (
            "The features correlate with detector behavior, "
            "but together explain only a small amount of held-out "
            "variation with this linear model."
        ),
        "conference_message": (
            "The study finds associations rather than a complete "
            "predictive explanation."
        ),
        "caveat": (
            "The result is specific to this model specification "
            "and feature representation."
        ),
    })

    # --------------------------------------------------------
    # PHASE 8
    # --------------------------------------------------------

    evidence.append({
        "evidence_id": "E08",
        "research_question": "RQ4",
        "claim": (
            "Humanization-related detector degradation is stable "
            "across five training random seeds."
        ),
        "phase": "Phase 8",
        "experiment": "Multi-seed robustness",
        "dataset_or_sample": (
            "Seeds 13, 21, 42, 77, 123"
        ),
        "key_metric": (
            "AI detection rate across seeds"
        ),
        "key_result": (
            "At 29.81% actual editing, LR mean detection = "
            "48.92%; SVM mean detection = 40.00%."
        ),
        "statistical_evidence": (
            "At 29.81% actual editing: LR SD = 0.0092; "
            "SVM SD = 0.0197."
        ),
        "interpretation": (
            "The degradation pattern is not driven by a "
            "single train/test split seed."
        ),
        "evidence_strength": "Strong",
        "claim_status": "Established",
        "paper_section": "Results — Robustness",
        "proposed_table": "Table 4",
        "proposed_figure": "Figure 4",
        "source_result_file": (
            "results/phase8_multiseed_summary.csv; "
            "results/phase8_multiseed_results.csv"
        ),
        "source_script": (
            "src/phase8_multiseed_robustness.py"
        ),
        "guide_explanation": (
            "Changing the training seed produces modest variation "
            "while preserving the overall degradation pattern."
        ),
        "conference_message": (
            "The degradation survives repeated training splits."
        ),
        "caveat": (
            "Five seeds provide robustness evidence but do not "
            "establish universal generalization."
        ),
    })

    evidence.append({
        "evidence_id": "E09",
        "research_question": "RQ4",
        "claim": (
            "SVM collapse location is especially stable across seeds."
        ),
        "phase": "Phase 8",
        "experiment": "Collapse stability",
        "dataset_or_sample": "Five training seeds",
        "key_metric": "Collapse edit percentage",
        "key_result": (
            "SVM collapse occurred at 29.81% actual editing "
            "for all five seeds; standard deviation = 0.00%."
        ),
        "statistical_evidence": (
            "5/5 seeds at requested level 0.30."
        ),
        "interpretation": (
            "The measured SVM collapse point is highly stable "
            "within this experimental design."
        ),
        "evidence_strength": "Strong",
        "claim_status": "Established",
        "paper_section": "Results — Robustness",
        "proposed_table": "Table 4",
        "proposed_figure": "Figure 4",
        "source_result_file": (
            "results/phase8_collapse_stability_summary.csv; "
            "results/phase8_collapse_level_frequency.csv"
        ),
        "source_script": (
            "src/phase8_collapse_stability.py"
        ),
        "guide_explanation": (
            "Every one of the five seeds produced the same "
            "first-below-50% SVM collapse level."
        ),
        "conference_message": (
            "The SVM collapse point was identical across five seeds."
        ),
        "caveat": (
            "The collapse definition depends on the selected "
            "threshold and measured humanization levels."
        ),
    })

    evidence.append({
        "evidence_id": "E10",
        "research_question": "RQ4",
        "claim": (
            "Several linguistic feature directions remain stable "
            "across all five measured humanization levels."
        ),
        "phase": "Phase 8",
        "experiment": "Feature direction stability",
        "dataset_or_sample": (
            "Five non-zero humanization levels"
        ),
        "key_metric": "Direction consistency",
        "key_result": (
            "Multiple features achieved direction consistency = 1.0, "
            "including repetition ratio, type-token ratio, "
            "subordinator ratio, auxiliary ratio, proper-noun ratio "
            "and noun ratio."
        ),
        "statistical_evidence": (
            "Phase 8 direction-stability analysis."
        ),
        "interpretation": (
            "Several feature trajectories are not isolated "
            "level-specific effects."
        ),
        "evidence_strength": "Strong",
        "claim_status": "Established",
        "paper_section": "Results — Robustness",
        "proposed_table": "Table 4",
        "proposed_figure": "Figure 4",
        "source_result_file": (
            "results/phase8_direction_stability.csv"
        ),
        "source_script": (
            "src/phase8_statistical_sensitivity.py"
        ),
        "guide_explanation": (
            "Several features move in the same direction "
            "at every measured humanization level."
        ),
        "conference_message": (
            "The linguistic response to humanization "
            "is directionally reproducible."
        ),
        "caveat": (
            "Direction stability does not imply equal magnitude "
            "or causality."
        ),
    })

    evidence.append({
        "evidence_id": "E11",
        "research_question": "RQ4",
        "claim": (
            "Threshold changes alter the precise measured "
            "collapse point but preserve the overall degradation pattern."
        ),
        "phase": "Phase 8",
        "experiment": "Threshold sensitivity",
        "dataset_or_sample": (
            "Humanization levels and alternative detection thresholds"
        ),
        "key_metric": "Collapse edit range",
        "key_result": (
            "LR collapse ranged from 29.81% to 39.35%; "
            "SVM ranged from 29.81% to 39.35%."
        ),
        "statistical_evidence": (
            "LR/SVM collapse range = 9.54 percentage points."
        ),
        "interpretation": (
            "The exact collapse point is threshold-sensitive, "
            "but the qualitative degradation remains."
        ),
        "evidence_strength": "Moderate",
        "claim_status": "Supported",
        "paper_section": (
            "Results — Robustness and sensitivity"
        ),
        "proposed_table": "Table 4",
        "proposed_figure": "Figure 4",
        "source_result_file": (
            "results/phase8_threshold_sensitivity.csv; "
            "results/phase8_sensitivity_summary.csv"
        ),
        "source_script": (
            "src/phase8_statistical_sensitivity.py"
        ),
        "guide_explanation": (
            "Changing the collapse definition shifts the exact "
            "point but not the overall conclusion that detection degrades."
        ),
        "conference_message": (
            "The degradation pattern survives threshold sensitivity."
        ),
        "caveat": (
            "The analysis is limited to the tested thresholds "
            "and measured humanization levels."
        ),
    })

    # --------------------------------------------------------
    # PHASE 9
    # --------------------------------------------------------

    application_file = (
        RESULTS_DIR /
        "phase9_application_validation_metrics.csv"
    )

    application_df = safe_read_csv(
        application_file
    )

    application_result = (
        "Panel validation achieved high performance on "
        "200 known research samples."
    )

    if application_df is not None:

        try:

            panel = application_df[
                application_df["detector"]
                .astype(str)
                .str.lower()
                .eq("panel")
            ]

            if len(panel):

                row = panel.iloc[0]

                application_result = (
                    f"Panel accuracy = "
                    f"{float(row['accuracy']):.4f}; "
                    f"precision = "
                    f"{float(row['precision']):.4f}; "
                    f"recall = "
                    f"{float(row['recall']):.4f}; "
                    f"F1 = "
                    f"{float(row['f1']):.4f}."
                )

        except Exception:
            pass

    evidence.append({
        "evidence_id": "E12",
        "research_question": "Application",
        "claim": (
            "A saved multi-detector panel can classify known "
            "research samples with high validation performance."
        ),
        "phase": "Phase 9",
        "experiment": (
            "Interactive detector application validation"
        ),
        "dataset_or_sample": (
            "200 known research samples"
        ),
        "key_metric": "Accuracy / F1",
        "key_result": application_result,
        "statistical_evidence": (
            "Phase 9 application validation metrics and "
            "confusion matrices."
        ),
        "interpretation": (
            "The research findings can be packaged into "
            "a usable detector application for demonstration."
        ),
        "evidence_strength": "Strong",
        "claim_status": "Application result",
        "paper_section": "Application validation",
        "proposed_table": "Table 5",
        "proposed_figure": "Figure 5",
        "source_result_file": (
            "results/phase9_application_validation_metrics.csv; "
            "results/phase9_application_validation_confusion_matrices.csv"
        ),
        "source_script": (
            "src/train_and_save_detector_models.py; "
            "src/phase9_application_validation.py"
        ),
        "guide_explanation": (
            "The final panel was tested on 200 known research "
            "samples and achieved high validation performance."
        ),
        "conference_message": (
            "The research pipeline produces a working "
            "interactive detector prototype."
        ),
        "caveat": (
            "This validation uses known research samples and "
            "should not be presented as real-world benchmark performance."
        ),
    })

    # --------------------------------------------------------
    # OVERALL CONCLUSION
    # --------------------------------------------------------

    evidence.append({
        "evidence_id": "E13",
        "research_question": "Overall",
        "claim": (
            "The strongest contribution is evidence of progressive, "
            "reproducible detector degradation under controlled "
            "humanization rather than a universal collapse threshold."
        ),
        "phase": "Phases 6–8",
        "experiment": "Integrated final validation",
        "dataset_or_sample": (
            "6,000 humanization samples; five seeds; "
            "Phase 7 feature evidence"
        ),
        "key_metric": (
            "Detection degradation + robustness"
        ),
        "key_result": (
            "Detection declines strongly with humanization; "
            "collapse is stable across seeds; feature trajectories "
            "are reproducible; threshold sensitivity does not "
            "remove the degradation pattern."
        ),
        "statistical_evidence": (
            "Phase 8 final validation synthesis."
        ),
        "interpretation": (
            "The evidence supports a process-level conclusion "
            "rather than a universal numerical threshold."
        ),
        "evidence_strength": "Strong",
        "claim_status": "Established",
        "paper_section": "Discussion / Conclusion",
        "proposed_table": "Table 4",
        "proposed_figure": (
            "Figure 2 + Figure 4"
        ),
        "source_result_file": (
            "results/phase8_final_validation_summary.csv"
        ),
        "source_script": (
            "src/phase8_final_validation_summary.py"
        ),
        "guide_explanation": (
            "The key finding is not that all detectors fail at "
            "exactly one percentage, but that controlled humanization "
            "causes reproducible degradation associated with linguistic change."
        ),
        "conference_message": (
            "The contribution is a reproducible stress-testing "
            "framework for AI-text detectors."
        ),
        "caveat": (
            "Generalization beyond the studied datasets, detectors "
            "and humanization procedure requires further validation."
        ),
    })

    return evidence


# ============================================================
# VALIDATION + CLASSIFICATION
# ============================================================

def validate_and_classify(
    records: List[Dict[str, str]]
) -> List[Dict[str, str]]:

    validated = []

    for record in records:

        classification, reason = classify_paper_priority(
            record["evidence_id"]
        )

        cleaned = {}

        for column in COLUMNS:

            if column == "paper_priority":
                value = classification

            elif column == "paper_priority_reason":
                value = reason

            else:
                value = record.get(
                    column,
                    "",
                )

            if value is None:
                value = ""

            cleaned[column] = str(value)

        validated.append(cleaned)

    return validated


# ============================================================
# CSV OUTPUT
# ============================================================

def save_csv(
    records: List[Dict[str, str]]
) -> None:

    df = pd.DataFrame(
        records,
        columns=COLUMNS,
    )

    df.to_csv(
        CSV_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# MARKDOWN OUTPUT
# ============================================================

def save_markdown(
    records: List[Dict[str, str]]
) -> None:

    lines = []

    lines.append("# Paper Evidence Matrix")
    lines.append("")
    lines.append(
        "> Automatically generated from the project's "
        "experimental results and source structure."
    )
    lines.append("")
    lines.append(
        "This document maps the project's major experimental "
        "findings to their source files and identifies what "
        "belongs in the short research paper."
    )
    lines.append("")

    # --------------------------------------------------------
    # PAPER PRIORITY SUMMARY
    # --------------------------------------------------------

    lines.append("## Paper Priority Summary")
    lines.append("")

    priority_order = [
        "CORE CONCLUSION",
        "CORE PAPER",
        "SUPPORTING EVIDENCE",
        "GUIDE / PRESENTATION",
        "APPLICATION / DEMO",
    ]

    for priority in priority_order:

        matching = [
            r for r in records
            if r["paper_priority"] == priority
        ]

        if not matching:
            continue

        lines.append(
            f"### {priority}"
        )
        lines.append("")

        for record in matching:

            lines.append(
                f"- **{record['evidence_id']}** — "
                f"{record['claim']}"
            )

        lines.append("")

    lines.append("---")
    lines.append("")

    # --------------------------------------------------------
    # RECOMMENDED PAPER EVIDENCE SET
    # --------------------------------------------------------

    core = [
        r for r in records
        if r["paper_priority"]
        in {
            "CORE PAPER",
            "CORE CONCLUSION",
        }
    ]

    lines.append("## Recommended 2–3 Page Paper Evidence")
    lines.append("")

    lines.append(
        "The following findings should receive the majority "
        "of the paper's limited space:"
    )
    lines.append("")

    for record in core:

        lines.append(
            f"### {record['evidence_id']} — "
            f"{record['claim']}"
        )

        lines.append("")

        lines.append(
            f"**Why it belongs:** "
            f"{record['paper_priority_reason']}"
        )

        lines.append("")

        lines.append(
            f"**Result:** "
            f"{record['key_result']}"
        )

        lines.append("")

        lines.append(
            f"**Source:** "
            f"`{record['source_result_file']}`"
        )

        lines.append("")

    lines.append("---")
    lines.append("")

    # --------------------------------------------------------
    # FULL EVIDENCE RECORDS
    # --------------------------------------------------------

    lines.append("## Full Evidence Records")
    lines.append("")

    for record in records:

        lines.append(
            f"## {record['evidence_id']} — "
            f"{record['claim']}"
        )
        lines.append("")

        lines.append(
            f"**Paper priority:** "
            f"{record['paper_priority']}"
        )
        lines.append("")

        lines.append(
            f"**Priority reason:** "
            f"{record['paper_priority_reason']}"
        )
        lines.append("")

        lines.append(
            f"**Research question:** "
            f"{record['research_question']}"
        )
        lines.append("")

        lines.append(
            f"**Phase:** {record['phase']}"
        )
        lines.append("")

        lines.append(
            f"**Experiment:** "
            f"{record['experiment']}"
        )
        lines.append("")

        lines.append(
            f"**Dataset/sample:** "
            f"{record['dataset_or_sample']}"
        )
        lines.append("")

        lines.append(
            f"**Key metric:** "
            f"{record['key_metric']}"
        )
        lines.append("")

        lines.append(
            f"**Key result:** "
            f"{record['key_result']}"
        )
        lines.append("")

        lines.append(
            f"**Statistical evidence:** "
            f"{record['statistical_evidence']}"
        )
        lines.append("")

        lines.append(
            f"**Interpretation:** "
            f"{record['interpretation']}"
        )
        lines.append("")

        lines.append(
            f"**Evidence strength:** "
            f"{record['evidence_strength']}"
        )
        lines.append("")

        lines.append(
            f"**Claim status:** "
            f"{record['claim_status']}"
        )
        lines.append("")

        lines.append(
            f"**Paper section:** "
            f"{record['paper_section']}"
        )
        lines.append("")

        lines.append(
            f"**Proposed table:** "
            f"{record['proposed_table']}"
        )
        lines.append("")

        lines.append(
            f"**Proposed figure:** "
            f"{record['proposed_figure']}"
        )
        lines.append("")

        lines.append(
            f"**Source result file(s):** "
            f"`{record['source_result_file']}`"
        )
        lines.append("")

        lines.append(
            f"**Source script(s):** "
            f"`{record['source_script']}`"
        )
        lines.append("")

        lines.append(
            f"**For your guide:** "
            f"{record['guide_explanation']}"
        )
        lines.append("")

        lines.append(
            f"**Conference message:** "
            f"{record['conference_message']}"
        )
        lines.append("")

        lines.append(
            f"**Caveat:** "
            f"{record['caveat']}"
        )
        lines.append("")

        lines.append("---")
        lines.append("")

    MD_OUTPUT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(
    records: List[Dict[str, str]]
) -> None:

    print()
    print("=" * 60)
    print("PAPER EVIDENCE MATRIX")
    print("=" * 60)

    print(
        f"Project root: {PROJECT_ROOT}"
    )

    print(
        f"Result artifacts found: "
        f"{len(find_result_files())}"
    )

    print(
        f"Python source files found: "
        f"{len(find_source_files())}"
    )

    print(
        f"Research report found: "
        f"{REPORT_FILE.exists()}"
    )

    print(
        f"Experiment log found: "
        f"{LOG_FILE.exists()}"
    )

    print()

    priority_counts = (
        pd.Series(
            [
                r["paper_priority"]
                for r in records
            ]
        )
        .value_counts()
    )

    print("PAPER PRIORITY DISTRIBUTION")
    print()

    for priority, count in priority_counts.items():

        print(
            f"  {priority:<22} {count}"
        )

    print()

    print("CORE PAPER EVIDENCE")

    for record in records:

        if record["paper_priority"] in {
            "CORE PAPER",
            "CORE CONCLUSION",
        }:

            print(
                f"  {record['evidence_id']} "
                f"→ {record['paper_priority']}"
            )

    print()


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    ensure_directories()

    records = build_major_evidence()

    records = validate_and_classify(
        records
    )

    save_csv(records)

    save_markdown(records)

    inventory = build_source_inventory()

    inventory.to_csv(
        INVENTORY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    print_summary(records)

    print("=" * 60)
    print("PAPER EVIDENCE MATRIX COMPLETE")
    print("=" * 60)

    print()
    print("Generated:")

    print(
        f"  {relative_path(CSV_OUTPUT)}"
    )

    print(
        f"  {relative_path(MD_OUTPUT)}"
    )

    print(
        f"  {relative_path(INVENTORY_OUTPUT)}"
    )

    print()
    print(
        "Evidence is traceable to results/ and src/."
    )

    print()


if __name__ == "__main__":
    main()