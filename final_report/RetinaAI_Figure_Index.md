# RetinaAI Project Report — Verified Figure Index

**Total Verified Embedded Figures:** 28

| Figure ID | Chapter | Original Workspace Path | File Size | Formal Report Caption |
| :---: | :---: | :--- | :---: | :--- |
| **Figure 2.1** | Chapter 2 | `outputs/eda/class_distribution.png` | 134.5 KB | APTOS 2019 five-class diabetic retinopathy distribution across 3,662 labeled fundus photographs |
| **Figure 2.2** | Chapter 2 | `outputs/eda/image_dimension_distribution.png` | 200.8 KB | Image resolution and aspect ratio distribution across APTOS 2019 fundus photographs |
| **Figure 2.3** | Chapter 2 | `outputs/eda/sample_images.png` | 3330.6 KB | Representative APTOS 2019 retinal fundus photographs across DR Severity Grades 0 through 4 |
| **Figure 2.4** | Chapter 2 | `outputs/preprocessing/preprocessing_comparison.png` | 6850.4 KB | Preprocessing comparison demonstrating dark border cropping and LANCZOS standardization |
| **Figure 3.1** | Chapter 3 | `outputs/class_imbalance/final_comparison/pca_preservation_removal_comparison.png` | 84.1 KB | Class-wise sample retention vs. removal from PCA cosine-similarity deduplication |
| **Figure 3.2** | Chapter 3 | `outputs/class_imbalance/gan_diffusion/diffusion_loss_curve.png` | 60.6 KB | Conditional DDPM training denoising loss curve over 20 epochs |
| **Figure 3.3** | Chapter 3 | `outputs/class_imbalance/gan_diffusion/synthetic_vs_real_grid.png` | 3194.2 KB | Visual grid comparing real retinal images against Conditional DDPM generated 128x128 synthetic samples |
| **Figure 3.4** | Chapter 3 | `outputs/class_imbalance/final_comparison/dataset_distribution_comparison.png` | 142.7 KB | Comparative dataset class counts across Original, PCA-Reduced, Random Undersampling, and Conditional DDPM variants |
| **Figure 4.1** | Chapter 4 | `final_report/figures/diagram_efficientnet_b0.png` | 128.9 KB | Custom RetinaEfficientNetB0 architecture diagram showing MBConv stages and 5-class head |
| **Figure 4.2** | Chapter 4 | `outputs/evaluation/cnn_experiments_comparison.png` | 156.1 KB | Comparison across four controlled EfficientNet-B0 ablation experiments on validation set |
| **Figure 4.3** | Chapter 4 | `outputs/training/Exp2_FineTuned_Full_loss_curve.png` | 142.6 KB | Exp2 Fine-Tuned EfficientNet-B0 training and validation loss curves |
| **Figure 4.4** | Chapter 4 | `outputs/training/Exp2_FineTuned_Full_accuracy_curve.png` | 150.7 KB | Exp2 Fine-Tuned EfficientNet-B0 accuracy curves across warmup and unfreezing stages |
| **Figure 4.5** | Chapter 4 | `outputs/evaluation/cnn_confusion_matrix.png` | 146.1 KB | Validation confusion matrix for Exp2 Fine-Tuned EfficientNet-B0 |
| **Figure 4.6** | Chapter 4 | `outputs/class_imbalance/final_comparison/overall_model_comparison.png` | 160.2 KB | Cross-dataset CNN model comparison across Original, PCA, Undersampling, and Conditional DDPM |
| **Figure 5.1** | Chapter 5 | `final_report/figures/diagram_vit_tiny.png` | 132.1 KB | RetinaViTTiny architecture schematic from 16x16 patch tokenization through 12 encoder blocks |
| **Figure 5.2** | Chapter 5 | `outputs/vit/original/loss_curve.png` | 82.9 KB | ViT-Tiny Original training and validation loss curve across 15 epochs |
| **Figure 5.3** | Chapter 5 | `outputs/vit/original/acc_f1_curve.png` | 94.1 KB | ViT-Tiny Original accuracy and Macro F1 trajectories across warmup and fine-tuning stages |
| **Figure 5.4** | Chapter 5 | `outputs/model_comparison/cnn_vs_vit_comprehensive_dashboard.png` | 374.0 KB | Comprehensive CNN vs ViT-Tiny eight-configuration performance dashboard on Validation Split |
| **Figure 5.5** | Chapter 5 | `outputs/model_comparison/cnn_vs_vit_qwk_comparison.png` | 121.6 KB | Quadratic Weighted Kappa comparison across all eight CNN and ViT-Tiny experiments |
| **Figure 5.6** | Chapter 5 | `outputs/final_evaluation/final_test_confusion_matrix.png` | 118.2 KB | Official internal test confusion matrix for ViT-Tiny across N=550 held-out images |
| **Figure 5.7** | Chapter 5 | `outputs/final_evaluation/final_test_classwise_metrics.png` | 128.1 KB | Per-grade precision, recall, and F1-score breakdown on the internal test split |
| **Figure 6.1** | Chapter 6 | `outputs/xai/attention_rollout/comparisons/all_grades_comparison.png` | 1512.3 KB | Cross-grade Attention Rollout overlays illustrating Grade 0 through Grade 4 saliency focus |
| **Figure 6.2** | Chapter 6 | `outputs/xai/attention_rollout/comparisons/correct_vs_incorrect.png` | 1971.7 KB | Correct versus incorrect prediction Attention Rollout visual pairs across DR Grades |
| **Figure 6.3** | Chapter 6 | `outputs/xai/attention_rollout/comparisons/grade_wise_attention.png` | 1229.2 KB | Grade-wise quantitative attention distribution across correctly and incorrectly graded samples |
| **Figure 7.1** | Chapter 7 | `final_report/figures/diagram_system_architecture.png` | 239.4 KB | RetinaAI complete end-to-end layered system architecture diagram |
| **Figure 7.2** | Chapter 7 | `final_report/figures/diagram_four_agent_workflow.png` | 264.8 KB | Sequential four-agent workflow state machine executed by WorkflowController |
| **Figure 7.3** | Chapter 7 | `final_report/figures/confidence_validation_distribution.png` | 222.2 KB | Validation distribution of ViT-Tiny Max Softmax Probability and Top-Two Margin comparing correct vs. misclassified predictions |
| **Figure 7.4** | Chapter 7 | `final_report/figures/confidence_threshold_tiers.png` | 209.4 KB | Cohort accuracy, case volume, and threshold sweep sensitivity across Confidence Agent tiers on N=550 validation cases |
