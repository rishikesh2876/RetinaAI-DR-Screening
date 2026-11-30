# RetinaAI: Agentic AI-Assisted Diabetic Retinopathy Screening with Internal Evaluation

## Project Overview
RetinaAI is an automated, multi-agent AI screening framework for Diabetic Retinopathy (DR) from digital retinal fundus photographs. The active workflow coordinates four sequential specialist agents — **Image Quality**, **DR Classification** (`ViT-Tiny`), **Confidence**, and **Screening Report** — through a central `WorkflowController` and an interactive Streamlit dashboard.

---

## Active Four-Agent Architecture

```text
Image Upload
    │
    ▼
1. Image Quality Agent       ──► Laplacian blur & mean retinal exposure check (PASS / BORDERLINE / REJECT / INVALID_INPUT)
    │ (if grading permitted)
    ▼
2. DR Classification Agent   ──► 224×224 preprocessing + ViT-Tiny 5-class inference (Grades 0–4 & softmax distribution)
    │ (if classification succeeds)
    ▼
3. Confidence Agent          ──► Top-2 softmax probabilities, margin (p₁ − p₂), tier (HIGH / MODERATE / LOW), human review flag
    │
    ▼
4. Screening Report Agent    ──► Consolidates quality, classification, & confidence into persistent JSON & Markdown reports
```

*(Note: Attention Rollout scripts in `src/explainability/` and earlier Milestone 6/7.6 outputs remain preserved in the repository as standalone research artifacts and are not part of the active four-agent screening pipeline.)*

---

## Selected Model & Internal Evaluation Benchmark

- **Architecture:** `vit_tiny_patch16_224.augreg_in21k_ft_in1k` (5,525,381 parameters)
- **Frozen Checkpoint:** `checkpoints/vit/original/best_model.pth`
- **Dataset (APTOS 2019):** 3,662 verified PNG images — Stratified Split (`seed=42`, 0 leakage):
  - **Train:** 2,562 (69.96%) | **Validation:** 550 (15.02%) | **Internal Test:** 550 (15.02%)

| Metric | Validation Split (N=550) | Official Internal Test Split (N=550) |
| :--- | :---: | :---: |
| **Accuracy** | 82.91% | **81.82%** (450 / 550) |
| **Quadratic Weighted Kappa (QWK)** | 0.8988 | **0.8901** |
| **Macro F1-Score** | 68.41% | **65.64%** |

### Confidence Assessment Methodology
The **Confidence Agent** (`src/agents/confidence_agent.py`) evaluates uncalibrated softmax probability distributions and top-two class margins ($p_1 - p_2$) using provisional validation-derived thresholds ($N=550$ validation split; internal test set untouched):
- **HIGH:** $p_1 \ge 0.85$ and margin $\ge 0.50$ (`requires_human_review = False`)
- **MODERATE:** Intermediate probability or margin (`requires_human_review = False`, uncertainty noted)
- **LOW:** $p_1 < 0.65$ or margin $< 0.25$ (`requires_human_review = True`)
- **UNAVAILABLE (Failure Fallback):** Safely sets `requires_human_review = True` and never silently assigns `HIGH`.

---

## Quick Reproduction & Execution Commands

From the project root using the project virtual environment:

```powershell
# Launch the Streamlit Dashboard Application
.\venv\Scripts\streamlit.exe run app.py

# Or launch via the Python runner script
.\venv\Scripts\python.exe scripts\run_app.py

# Run complete automated test suite
.\venv\Scripts\python.exe -m pytest tests\ -v

# Verify GPU acceleration
.\venv\Scripts\python.exe scripts\check_gpu.py
```

### Offline Research & Reproduction Scripts
```powershell
.\venv\Scripts\python.exe scripts\eda.py
.\venv\Scripts\python.exe scripts\split_dataset.py
.\venv\Scripts\python.exe scripts\preprocess.py
```

---

## Documentation Index
- [Project Architecture](docs/project_architecture.md)
- [Workflow Specification](docs/workflow.md)
- [Implementation Notes & Data Leakage Policy](docs/implementation_notes.md)

---

## Research Disclaimer
> [!IMPORTANT]
> **Educational and Research Use Only:** RetinaAI is a prototype designed solely for academic research, education, and algorithmic benchmarking. It is **not** an FDA-cleared or CE-marked medical device. Softmax confidence scores and margins are uncalibrated neural network outputs, do not guarantee prediction correctness, do not detect all errors, and must **not** be used as a replacement for professional ophthalmic diagnosis, referral triage, or medical decision-making by a qualified eye care professional.
