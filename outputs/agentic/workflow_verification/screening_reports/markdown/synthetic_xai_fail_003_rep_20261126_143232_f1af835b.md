# RetinaAI - Retinal Screening Report

> **System:** RetinaAI - Agentic AI-Assisted Diabetic Retinopathy Screening  
> **Model Architecture:** `vit_tiny_patch16_224.augreg_in21k_ft_in1k`  
> **Checkpoint:** `checkpoints/vit/original/best_model.pth`  
> **Generated:** `2026-11-26T14:32:32.968202+00:00`

## 1. Executive Screening Outcome

- **Report ID:** `rep_20261126_143232_f1af835b`
- **Image ID:** `synthetic_xai_fail_003`
- **Overall Workflow Status:** `CLASSIFICATION_COMPLETED_EXPLANATION_UNAVAILABLE`

## 2. Image Quality Assessment

- **Overall Quality Decision:** `PASS`
- **Automated Grading Permitted:** `YES`
- **Blur Variance (Laplacian):** `120.00` (Assessment: `SHARP`)
- **Mean Retinal Intensity:** `85.00` (Assessment: `NORMAL_EXPOSURE`)

## 3. Diabetic Retinopathy Classification

- **Classification Status:** `SUCCESS`
- **Model-Predicted DR Grade:** `Grade 1`
- **Predicted Grade Label:** **Moderate NPDR**
- **Model Softmax Confidence:** **74.30%**
- **Inference Device:** `cpu`

### Class Probability Distribution

| Grade | Severity Description | Probability |
| :---: | :--- | :---: |
| 0 | No Diabetic Retinopathy | 2.00% |
| 1 | Mild Non-Proliferative DR | 5.00% |
| 2 | Moderate Non-Proliferative DR | 88.50% |
| 3 | Severe Non-Proliferative DR | 3.00% |
| 4 | Proliferative Diabetic Retinopathy | 1.50% |


## 4. Visual Explainability (Attention Rollout)

- **XAI Status:** `FAILED_EXPLANATION`
- **Notice:** Visual explanation could not be generated (Simulated XAI failure).
- **Traceability Note:** Upstream DR classification remains valid and unaffected by XAI failure.

## 5. Traceability & System Warnings

- ⚠️ Visual explanation unavailable: Simulated XAI failure

## 6. Limitations & Regulatory Disclaimer

- RetinaAI is an automated AI-assisted research and screening pipeline and does NOT provide a definitive clinical medical diagnosis or treatment plan.
- Model confidence values represent softmax output probabilities of the neural network and do not signify clinical certainty or probability of disease progression.
- Visual explanations generated via Attention Rollout highlight feature-attribution token flows across Transformer layers; they do NOT delineate or confirm pathological lesions (e.g., microaneurysms, hemorrhages, exudates).
- Screening outcomes must be reviewed and verified by a licensed ophthalmologist, optometrist, or qualified eye care specialist.

---
*RetinaAI Multi-Agent Automated Screening Pipeline - End of Report*