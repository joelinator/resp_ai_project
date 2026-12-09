# Fairness-Guarded Contextual Bandit Routing for Human-AI Collaboration

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Calibrated%20KT-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-blueviolet)](results/)
[![Report](https://img.shields.io/badge/Paper-NeurIPS%20Format%20(%20main.tex%20)-b31b1b)](main.tex)

End-to-end decision-making and responsible AI pipeline for **selective human-AI collaboration** on educational knowledge tracing (**ASSISTments 2009–2010**). Developed as a capstone research engineering project during the M.Sc. in AI for Science (Google DeepMind Scholarship) at **AIMS South Africa**.

Instead of relying on a static confidence threshold to defer uncertain predictions to human domain experts, this system combines a **Platt-calibrated Random Forest knowledge-tracing classifier** with an **Equal-Opportunity-guarded online `LinUCB` contextual bandit** that dynamically routes cases across autonomous AI prediction, targeted diagnostic probing, and human teacher escalation under explicit operational cost and subgroup fairness constraints.

---

## Key Empirical Results

Evaluated on the **ASSISTments 2009–2010** benchmark (`84,000` training interactions / `36,000` held-out test interactions; `180,000` sequential decision steps across heterogeneous simulated teacher profiles):

### 1. Base Knowledge-Tracing Calibration (`results/model_metrics.json`)
| Metric | Value |
| :--- | :---: |
| **Test AUROC** | **0.8753** |
| **Calibrated Brier Score** (Random Forest + Platt Scaling) | **0.1130** |
| **Baseline Confidence Threshold ($\tau$)** | `0.7889` |
| **Sequential Evaluation Horizon** | `180,000` steps (`5×` simulation horizon) |

### 2. Routing Policy Comparison (`results/metrics_summary.csv` & `results/fairness_metrics.csv`)
| Metric | Static Confidence Baseline | Proposed EO-Guarded `LinUCB` | Impact |
| :--- | :---: | :---: | :---: |
| **Average Total Deployment Cost** | `0.3837` | **`0.2221`** | **-42.1% cost reduction** |
| **Equal Opportunity FNR Gap ($\Delta_{\text{EO-FNR}}$)** | `0.0554` | **`0.0035`** | **15.8× disparity reduction** |
| **Subgroup Risk Gap** | `0.0230` | **`0.0003`** | **81× risk-gap reduction** |
| **Demographic Parity Escalation Diff** | `0.00027` | **`0.00003`** | **7.8× parity improvement** |
| **Autonomous AI Coverage** | `79.81%` | **`99.89%`** | Selective diagnostic + human escalation |

---

## System Architecture

1. **Data Ingestion & Deterministic Preprocessing**: Automatically downloads ASSISTments 2009–2010 interaction logs (if not cached locally), engineers student/skill history features, and constructs reproducible subgroup splits (`SEED = 42`).
2. **Calibrated Knowledge Tracing**: Fits a `RandomForestClassifier` wrapped in `CalibratedClassifierCV` (Platt sigmoid scaling) so downstream bandit policies operate on well-calibrated mastery probabilities (`Brier = 0.113`).
3. **Heterogeneous Human-in-the-Loop Simulation**: Models realistic human teachers with varying intervention costs, fatigue/workload sensitivity, and remediation effectiveness.
4. **Equal-Opportunity-Guarded `LinUCB` Router**:
   - Learns contextual action-value ridge regressions online across three actions: *AI Autonomous Decision*, *Diagnostic Probe*, and *Teacher Escalation*.
   - Tracks rolling subgroup False Negative Rates (missed struggling students) via `guardrail_history.csv` and applies an adaptive fairness penalty whenever $\Delta_{\text{EO-FNR}}$ exceeds tolerance.
5. **Post-Hoc Explainability (`SHAP`)**: Generates global feature attribution (`results/shap_global_importance.png`) and local instance-level audit explanations (`results/shap_local_case.png`) for human reviewers.

---

## Diagnostic Visualizations

### Selective Risk–Coverage Trade-Off & Global Feature Attribution
<p align="center">
  <img src="results/risk_coverage_overall.png" alt="Overall Risk-Coverage Curve" width="48%" />
  <img src="results/shap_global_importance.png" alt="Global SHAP Feature Importance" width="48%" />
</p>

### Instance-Level Audit Explanation (`SHAP`)
<p align="center">
  <img src="results/shap_local_case.png" alt="Local SHAP Explanation" width="65%" />
</p>

---

## Quickstart & Reproducibility

### 1. Environment Setup
```bash
git clone https://github.com/joelinator/resp_ai_project.git
cd resp_ai_project

python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scikit-learn matplotlib requests shap
```

### 2. Run the End-to-End Pipeline
```bash
# Standard pipeline run (downloads data if missing, trains calibrated KT, runs routing + SHAP)
python run_project.py

# Full 5x horizon simulation (180,000 steps — reproduces paper & presentation tables)
python run_project.py --simulation-timestep-multiplier 5 --results-dir results
```

---

## Repository Structure & Generated Artifacts

```text
resp_ai_project/
├── run_project.py              # End-to-end training, calibrated KT, LinUCB router, fairness guardrail & SHAP
├── main.tex                    # Root LaTeX manuscript (NeurIPS format, Overleaf-ready)
├── paper/                      # Paper sections and BibTeX references
├── presentation/               # Slide deck source
├── images/                     # Pipeline architecture diagrams
└── results/                    # Logged experimental tables, policy traces, and plots
    ├── metrics_summary.csv     # Overall cost, coverage, accuracy, and subgroup TPR/FPR/FNR
    ├── fairness_metrics.csv    # Equal Opportunity FNR gap, Equalized Odds, and Risk Gap
    ├── model_metrics.json      # AUROC, Brier score, threshold tau, and split sizes
    ├── guardrail_history.csv   # Step-by-step online fairness guardrail trajectory
    ├── risk_coverage_*.png     # Overall and subgroup selective risk-coverage curves
    └── shap_*.png              # Global and local SHAP transparency artifacts
```

### Compiling the Manuscript (`main.tex`)
Upload the repository to Overleaf (setting `main.tex` as the main document) or compile locally with `pdflatex` + `bibtex`.
