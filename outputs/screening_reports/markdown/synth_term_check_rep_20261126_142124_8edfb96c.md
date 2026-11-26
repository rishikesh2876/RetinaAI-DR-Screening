# RetinaAI - Retinal Screening Report

> **System:** RetinaAI - Agentic AI-Assisted Diabetic Retinopathy Screening  
> **Model Architecture:** `vit_tiny_patch16_224.augreg_in21k_ft_in1k`  
> **Checkpoint:** `checkpoints/vit/original/best_model.pth`  
> **Generated:** `2026-11-26T14:21:24.950884+00:00`

## 1. Executive Screening Outcome

- **Report ID:** `rep_20261126_142124_8edfb96c`
- **Image ID:** `synth_term_check`
- **Overall Workflow Status:** `SCREENING_COMPLETED`

## 2. Image Quality Assessment

- **Overall Quality Decision:** `PASS`
- **Automated Grading Permitted:** `YES`
- **Blur Variance (Laplacian):** `150.00` (Assessment: `SHARP`)
- **Mean Retinal Intensity:** `90.00` (Assessment: `NORMAL_EXPOSURE`)

## 3. Diabetic Retinopathy Classification

- **Classification Status:** `SUCCESS`
- **Model-Predicted DR Grade:** `Grade 2`
- **Predicted Grade Label:** **Moderate NPDR**
- **Model Softmax Confidence:** **88.50%**
- **Inference Device:** `cuda`

### Class Probability Distribution

| Grade | Severity Description | Probability |
| :---: | :--- | :---: |
| 0 | No Diabetic Retinopathy | 1.50% |
| 1 | Mild Non-Proliferative DR | 4.50% |
| 2 | Moderate Non-Proliferative DR | 88.50% |
| 3 | Severe Non-Proliferative DR | 3.50% |
| 4 | Proliferative Diabetic Retinopathy | 2.00% |


## 4. Visual Explainability (Attention Rollout)

- **XAI Status:** `SUCCESS`
- **Method:** `Attention Rollout`
- **Execution Device:** `cuda`
- **Attention Map File:** `outputs/agentic/explanations/individual/synth_term_check/attention_map.png`
- **Heatmap Visualization:** `outputs/agentic/explanations/individual/synth_term_check/heatmap.png`
- **Blended Overlay Visualization:** `outputs/agentic/explanations/individual/synth_term_check/overlay.png`

> [!NOTE]
> The attention overlay visualizes self-attention token flow from the `[CLS]` token across Transformer layers.
> High-attention regions indicate feature attribution in the model's internal representations, NOT definitive lesion delineations.

## 5. Traceability & System Warnings

No system warnings were flagged during this screening session.

## 6. Limitations & Regulatory Disclaimer

- RetinaAI is an automated AI-assisted research and screening pipeline and does NOT provide a definitive clinical medical diagnosis or treatment plan.
- Model confidence values represent softmax output probabilities of the neural network and do not signify clinical certainty or probability of disease progression.
- Visual explanations generated via Attention Rollout highlight feature-attribution token flows across Transformer layers; they do NOT delineate or confirm pathological lesions (e.g., microaneurysms, hemorrhages, exudates).
- Screening outcomes must be reviewed and verified by a licensed ophthalmologist, optometrist, or qualified eye care specialist.

---
*RetinaAI Multi-Agent Automated Screening Pipeline - End of Report*