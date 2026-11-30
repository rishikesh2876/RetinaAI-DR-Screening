# RetinaAI: Project Architecture

## System Overview
RetinaAI implements a modular four-agent AI screening framework for Diabetic Retinopathy (DR) orchestrated by `WorkflowController`:

1. **Image Quality Agent (`src/agents/image_quality_agent.py`)**: Evaluates input fundus photographs for technical image usability using Laplacian blur variance on the green retinal channel and mean grayscale exposure intensity (`PASS`, `BORDERLINE`, `REJECT`, `INVALID_INPUT`). Does not perform clinical gradability or lesion detection.
2. **DR Classification Agent (`src/agents/classification_agent.py`)**: Applies dark-border perimeter cropping and Lanczos resizing to 224×224 RGB before running inference with the frozen `ViT-Tiny` model (`vit_tiny_patch16_224.augreg_in21k_ft_in1k`, checkpoint `checkpoints/vit/original/best_model.pth`) across five DR grades (0: No DR, 1: Mild NPDR, 2: Moderate NPDR, 3: Severe NPDR, 4: Proliferative DR).
3. **Confidence Agent (`src/agents/confidence_agent.py`)**: Evaluates the 5-class softmax probability distribution from `DRClassificationAgent` to extract maximum probability, runner-up class probability, and top-two separation margin ($p_1 - p_2$). Categorizes uncertainty (`HIGH`, `MODERATE`, `LOW`, `UNAVAILABLE`) using configurable validation-derived provisional thresholds and sets `requires_human_review = True` for uncertain or failed assessments. Does not claim probability calibration, model disagreement detection, or clinical referral triage.
4. **Screening Report Agent (`src/agents/screening_report_agent.py`)**: Consolidates upstream reports (`QualityReport`, `ClassificationReport`, `ConfidenceReport`), validates cross-agent ID and status consistency, determines the final `ScreeningStatus`, and persists structured JSON and Markdown audit reports.
5. **Workflow Controller (`src/orchestration/workflow_controller.py`)**: Enforces sequential execution and conditional branching (skipping Classification and Confidence when quality is `REJECT`/`INVALID_INPUT`; skipping Confidence when Classification fails; handling Confidence failures safely without ever assigning `HIGH`; preserving upstream results if report persistence fails).

## Standalone Research Components
Offline Attention Rollout scripts (`src/explainability/attention_visualization.py`, `src/agents/explainability_agent.py`) and archived XAI outputs remain preserved in the repository as standalone research artifacts and are **not** executed as an active agent in the four-agent workflow.
