# RetinaAI Final Report Generation & Provenance Audit

## 1. Report Architecture & Evidence Integrity Summary

- **Project Title:** RetinaAI: Agentic AI-Assisted Diabetic Retinopathy Screening with Confidence-Based Uncertainty Assessment
- **Workspace Audited:** `D:\Academics\DL\RetinaAI_DR_Screening`
- **Active Multi-Agent Architecture Documented:** Strictly four agents (`ImageQualityAgent`, `DRClassificationAgent`, `ConfidenceAgent`, `ScreeningReportAgent`) orchestrated by `WorkflowController`.
- **Standalone XAI Placement:** `AttentionRollout` (`src/explainability/attention_visualization.py`) strictly documented in Chapter 6 as a completed Milestone 6 research study decoupled from active screening runtime.
- **Verified Figures Embedded:** 28 existing & data-derived figures checked programmatically on disk.
- **Verified Source Listings Embedded:** 32 verbatim excerpts extracted directly from workspace files.

## 2. Numerical & Historical Provenance Reconciliations

1. **Dataset Image Dimension Bounds:** `outputs/eda/image_dimensions.csv` and `outputs/eda/eda_summary.md` establish exact full-dataset dimensions across all 3,662 PNGs as **474–4288 px width** and **358–2848 px height** (aspect ratio 1.000–1.506). Earlier draft summary text in `docs/workflow.md` noting 1050–4288 x 700–2848 reflects sample observations and is superseded transparently in Chapter 2.
2. **ViT Config Naming Discrepancy (`config.yaml` vs. Code):** Static `config.yaml` retains planning label `models.vit.architecture: "vit_base_patch16_224"`, whereas all implemented modules (`src/models/vit_model.py`, checkpoints, metrics JSONs, and runtime agents) execute **`vit_tiny_patch16_224.augreg_in21k_ft_in1k`** (`5,525,381` parameters). Documented transparently in Chapter 5 and Appendix A.
3. **PCA Cosine Threshold Invariance (`0.90, 0.95, 0.98`):** All three tested similarity thresholds filtered the identical 46 images (`2,562 -> 2,516`) because cosine pairs in 256-D EfficientNet space clustered above `0.98`, removing 5.04% of Grade 1 vs. 0.08% of Grade 0. Explicitly documented in Chapter 3.
4. **Legacy Disk Screening Outputs vs. Refactored Confidence Pipeline:** Earlier timestamped artifacts under `outputs/agentic/smoke_test/` (`2026-11-26`) and `outputs/agentic/dashboard_screenings/` predated replacement of `ExplainabilityAgent` with `ConfidenceAgent`. Runtime behavior of the active four-agent pipeline is verified via the 205 passing unit and integration tests (`tests/test_confidence_agent.py`, `test_workflow_controller.py`, `test_frontend_*.py`) and validation confidence audit (`final_report/figures/validation_confidence_audit.json`).
5. **UI Live Browser Screenshot Environment Limitation:** Headless Chrome remote debugging (`DevToolsActivePort`) was unavailable on host for live DOM screenshot capture of `http://localhost:8505`; UI behavior is audited via source inspection and Streamlit `AppTest` suite assertions, with zero synthetic UI mockups fabricated.

## 3. Protected Research Artifacts SHA-256 Checksums

| Artifact Relative Path | SHA-256 Digest | Integrity Status |
| :--- | :--- | :--- |
| `checkpoints/vit/original/best_model.pth` | `2BEDEBB5EF17BE6FCE8BD5CF8537302AB51A115482A02FEEC94A64930FD1F455` | Verified intact |
| `data/splits/test.csv` | `1C1AEF98FAF4679635E428BBC660FF74CB35FA303D1821458634841A435A0D25` | Verified intact |
| `outputs/final_evaluation/final_test_metrics.json` | `A923B090D0B7C6367AECDFC28652ACE74CAA7145AAFB6F415943649723925E4B` | Verified intact |
| `outputs/final_evaluation/final_test_predictions.csv` | `A0C73DD63DC6970B11CBC9BE66BC15C6C77A56E7BE8C2C3154B7E7A8FFB02BA7` | Verified intact |

## 4. Verbatim Source Code Listings Included

| Listing No. | Excerpt ID | Source File & Line Range |
| :---: | :--- | :--- |
| **Listing 2.1** | `3_image_cropping` | `src/preprocessing/image_preprocessing.py L72-112` |
| **Listing 2.2** | `4_image_resizing` | `src/preprocessing/image_preprocessing.py L115-133` |
| **Listing 2.3** | `2_image_preprocessing` | `src/preprocessing/image_preprocessing.py L135-162` |
| **Listing 2.4** | `1_dataset_loading` | `src/models/model_utils.py L43-82` |
| **Listing 2.5** | `5_image_normalization` | `src/models/model_utils.py L136-158` |
| **Listing 3.1** | `7_pca_reduction` | `experiments/class_imbalance/pca/extract_and_reduce.py L108-165` |
| **Listing 3.2** | `8_undersampling` | `experiments/class_imbalance/undersampling/create_balanced_dataset.py L46-62` |
| **Listing 3.3** | `9_ddpm_diffusion` | `experiments/class_imbalance/gan_diffusion/diffusion_model.py L123-201` |
| **Listing 4.1** | `10_cnn_init` | `src/models/cnn_model.py L27-47` |
| **Listing 4.2** | `6_dataset_balancing_weights` | `src/models/model_utils.py L160-195` |
| **Listing 4.3** | `18_qwk_calc` | `src/evaluation/metrics.py L43-60` |
| **Listing 4.4** | `11_cnn_train_loop` | `experiments/cnn_experiments/train_cnn.py L52-78` |
| **Listing 4.5** | `12_cnn_eval` | `experiments/cnn_experiments/train_cnn.py L94-125` |
| **Listing 5.1** | `14_vit_patch_config` | `src/models/vit_model.py L16-47` |
| **Listing 5.2** | `13_vit_init` | `src/models/vit_model.py L28-54` |
| **Listing 5.3** | `15_vit_train` | `experiments/vit_experiments/train_vit.py L221-246` |
| **Listing 5.4** | `16_vit_eval` | `experiments/final_evaluation/evaluate_test_set.py L90-115` |
| **Listing 5.5** | `17_confusion_matrix` | `src/evaluation/confusion_matrix.py L40-62` |
| **Listing 6.1** | `19_attention_rollout` | `src/explainability/attention_visualization.py L142-185` |
| **Listing 7.1** | `29_workflow_controller` | `src/orchestration/workflow_controller.py L369-415` |
| **Listing 7.2** | `20_quality_agent` | `src/agents/image_quality_agent.py L115-146` |
| **Listing 7.3** | `21_blur_detection` | `src/agents/image_quality_agent.py L140-155` |
| **Listing 7.4** | `22_exposure_detection` | `src/agents/image_quality_agent.py L144-166` |
| **Listing 7.5** | `23_classification_agent` | `src/agents/classification_agent.py L254-295` |
| **Listing 7.6** | `24_conf_score` | `src/agents/confidence_agent.py L159-178` |
| **Listing 7.7** | `25_margin_calc` | `src/agents/confidence_agent.py L168-188` |
| **Listing 7.8** | `26_conf_thresholds` | `src/agents/confidence_agent.py L189-228` |
| **Listing 7.9** | `27_human_review_flag` | `src/agents/confidence_agent.py L189-212` |
| **Listing 7.10** | `28_screening_report` | `src/agents/screening_report_agent.py L204-243` |
| **Listing 8.1** | `30_streamlit_upload` | `frontend/screening.py L98-146` |
| **Listing 8.2** | `31_frontend_result` | `frontend/screening.py L412-468` |
| **Listing 8.3** | `32_history_persistence` | `frontend/history.py L28-95` |
