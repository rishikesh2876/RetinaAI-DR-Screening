# Diagnostic Technical Report: Visual Fidelity and Blur Artifacts in Conditional DDPM-Generated Retinal Fundus Images

**Project:** RetinaAI – Agentic AI-Assisted Diabetic Retinopathy Screening and External Validation  
**Module:** Class-Imbalance Generative Data Augmentation  
**Component:** Conditional Denoising Diffusion Probabilistic Model (DDPM)  
**Target File:** `reports/DDPM_Blurry_Image_Diagnostic_Report.md`  
**Date:** November 2026  

---

## 1. Introduction

Diabetic Retinopathy (DR) severity classification in the APTOS 2019 Blindness Detection dataset exhibits severe class imbalance. In the training split ($N = 2,562$), the majority class (Grade 0: No DR, $N = 1,263$) heavily outnumbers minority classes such as Grade 1 (Mild NPDR, $N = 258$), Grade 3 (Severe NPDR, $N = 135$), and Grade 4 (Proliferative DR, $N = 207$). Standard cross-entropy training under this skewed distribution leads baseline deep convolutional networks (such as EfficientNet-B0) to bias predictions toward the dominant class, resulting in high Grade 0 recall ($99.26\%$) but low sensitivity on vision-threatening minority grades (Grade 4 recall: $38.64\%$).

To address this challenge, a generative data augmentation strategy using a **Conditional Denoising Diffusion Probabilistic Model (DDPM)** was implemented. The objective was to synthesize realistic, grade-conditioned retinal fundus images for minority grades (Grades 1, 2, 3, and 4) up to the majority target count ($1,263$ images per class). A total of $3,753$ synthetic images were generated and merged with original images to form a fully balanced training dataset ($N = 6,315$).

While the downstream classifier trained on this balanced dataset achieved improvements in global accuracy ($83.82\%$ vs. $81.27\%$), Quadratic Weighted Kappa ($0.8912$ vs. $0.8729$), and Grade 3 recall ($58.62\%$ vs. $44.83\%$), visual inspection revealed that the synthetic images suffered from blurriness and lack of fine anatomical details. This report presents a systematic diagnostic investigation into the visual fidelity limitations of the DDPM generation pipeline.

---

## 2. Observed Problem

A visual and numerical audit of the generated synthetic samples across all four minority grades was conducted using the validation manifest (`data/processed/class_imbalance/gan_diffusion/synthetic_image_quality_summary.csv`) and visual comparison grids (`outputs/class_imbalance/gan_diffusion/synthetic_vs_real_grid.png`).

The following primary visual anomalies were identified:

1. **Loss of High-Frequency Microvascular Details:**
   - In clinical fundus photography, early and advanced diabetic lesions are characterized by fine microvascular structures: punctate microaneurysms ($10\text{--}50\ \mu\text{m}$), thin dot-and-blot hemorrhages, and fine cotton-wool spots.
   - In the DDPM-generated synthetic images, major retinal arcade vessels are visible as diffuse red corridors, but terminal vessel bifurcations, foveal avascular zone boundaries, and localized microvascular lesions are washed out or absent.

2. **Blurry and Low-Contrast Anatomical Boundaries:**
   - The boundary between the optic disc cup and neuroretinal rim appears soft and hazy rather than sharply defined.
   - Background choroidal textures and macular pigmentation exhibit uniform, smooth transitions rather than natural granular physiological variations.

3. **Background Noise and Smooth Artifacts:**
   - While images are free of gross catastrophic distortions (pass rate is $100\%$ with zero corrupted or completely blank frames across all $3,753$ samples), localized high-frequency residual noise patterns remain visible upon magnification, typical of incomplete reverse diffusion denoising trajectories.

4. **Lack of Distinct Neovascularization Fronds (Grade 4):**
   - Grade 4 (Proliferative DR) is clinically diagnosed by the presence of neovascularization (fragile, irregular new blood vessels branching across the disc or retina) and vitreous/preretinal hemorrhages.
   - The synthetic Grade 4 images reproduce general dark blotchy regions but fail to produce sharp, delicate neovascular fronds.

---

## 3. Possible and Confirmed Causes

A root-cause diagnostic investigation evaluated eight candidate technical factors across architecture, training parameters, spatial sampling, and data pipelines.

### Summary of Diagnostic Investigation

| Candidate Cause | Investigation Area | Diagnostic Status | Primary Mechanism / Impact |
|---|---|---|---|
| **Low Training Resolution ($128 \times 128$)** | Spatial Grid | **Confirmed** | Microvascular lesions (microaneurysms) span $<1\text{--}2$ pixels at $128 \times 128$; high-frequency information is irreversibly discarded prior to diffusion. |
| **Bilinear Upscaling ($128 \rightarrow 224$)** | Post-Processing | **Confirmed** | Expanding generated tensors by $1.75\times$ via bilinear interpolation applies a spatial low-pass filter, creating visible edge blurring. |
| **Short Training Duration (20 Epochs)** | Optimization | **Confirmed** | 20 epochs ($1,600$ parameter updates) is insufficient for diffusion models; low-frequency structures converge early while fine edge denoising requires extended training. |
| **Lightweight U-Net Capacity (1.24M Params)** | Architecture | **Partially Supported** | Compact network without self-attention blocks successfully captures global color/disc layouts, but lacks representation capacity for complex retinal lesions. |
| **Coarse DDIM Trajectory (25 Steps)** | Sampling | **Partially Supported** | Skipping from 500 diffusion steps to 25 DDIM steps accelerates generation ($230\text{s}$ for $3,753$ images) but introduces trajectory discretization errors that soften edges. |
| **Image Normalization Inconsistency** | Preprocessing | **Not Confirmed (Ruled Out)** | Input images mapped to $[-1, 1]$ during training; outputs properly de-normalized from $[-1, 1]$ to $[0, 255]$ uint8 PNGs; classifier correctly applies ImageNet standard normalization. |
| **Class Conditioning Failure** | Conditioning | **Not Confirmed (Ruled Out)** | Grade embeddings were verified active in all residual blocks; grade-specific average pixel intensity differences ($98.35$ to $117.72$) confirm distinct conditioning. |
| **Beta Noise Schedule Implementation** | Diffusion Math | **Not Confirmed (Ruled Out)** | Linear schedule ($\beta_1 = 10^{-4}, \beta_T = 0.02$) and DDIM inversion equations strictly match canonical Ho et al. / Song et al. formulations. |

---

### Detailed Technical Analysis

#### A. Confirmed Causes

1. **Low Spatial Resolution ($128 \times 128$):**
   - *Technical Mechanism:* Retinal fundus photographs in APTOS 2019 have native resolutions exceeding $2,000 \times 2,000$ pixels, which were preprocessed to $224 \times 224$ for standard CNN screening. Downscaling further to $128 \times 128$ for diffusion training under a 6 GB VRAM budget caused irreversible spatial Nyquist downsampling.
   - *Diagnostic Finding:* At $128 \times 128$, a microaneurysm occupying $20\text{--}40\ \mu\text{m}$ in a fundus corresponds to a fraction of a single pixel ($<0.5$ pixels). It is mathematically impossible for the generative model to reconstruct microaneurysms that do not exist on the discrete sampling grid.

2. **Post-Generation Bilinear Resizing ($128 \times 128 \rightarrow 224 \times 224$):**
   - *Technical Mechanism:* To evaluate the synthetic images in the standard RetinaAI classification pipeline (`FlexibleRetinaDataset`), generated $128 \times 128$ images were dynamically interpolated to $224 \times 224$ pixels.
   - *Diagnostic Finding:* Bilinear interpolation computes a weighted average of the four nearest pixel values ($1.75\times$ magnification in each dimension). This spatial averaging smooths intensity gradients across vessel walls and lesion borders, amplifying visual blur.

3. **Restricted Training Duration ($20$ Epochs / $1,600$ Updates):**
   - *Technical Mechanism:* Diffusion models learn coarse-to-fine representations over time. Early iterations ($10\text{--}50$ epochs) prioritize low-frequency spatial structure (fundus boundary, background choroidal tone, disc position). High-frequency details (sharp vessel margins, bright exudate edges) require tens of thousands of gradient steps.
   - *Diagnostic Finding:* With batch size 32 on 2,562 training images, 20 epochs provided only $1,600$ weight updates. Although training loss dropped from $0.30699$ to $0.01345$, inspection of the loss curve indicates that the network had only just finished establishing macro-structural coherence.

#### B. Partially Supported Causes

1. **Lightweight U-Net Parameter Capacity ($1.24\text{M}$ Parameters, No Attention):**
   - *Technical Mechanism:* Standard modern medical diffusion models employ $50\text{M}\text{--}200\text{M}$ parameters with multi-head self-attention mechanisms at downsampled resolutions. To guarantee rapid training and prevent CUDA Out-of-Memory (OOM) errors on the 6 GB RTX 4050 GPU, a 3-level U-Net ($32 \rightarrow 64 \rightarrow 128$ channels) without attention was implemented.
   - *Diagnostic Finding:* The model successfully avoided OOM errors (peak VRAM: $1,903.0\text{ MB}$), but the limited parameter budget forced the network to allocate its representational capacity to dominant global anatomy rather than subtle diagnostic lesions.

2. **Accelerated DDIM Sampling ($25$ Steps):**
   - *Technical Mechanism:* Generating $3,753$ synthetic images using full 500-step ancestral DDPM sampling would require $1,876,500$ sequential network evaluations, taking over 3 hours. DDIM deterministic sampling with $S = 25$ steps reduced generation time to $230.4\text{ seconds}$ (a $20\times$ speedup).
   - *Diagnostic Finding:* DDIM with large step intervals ($\Delta t = 20$) introduces accumulated numerical drift along the reverse differential equation trajectory, resulting in slight oversmoothing and muted contrast.

#### C. Ruled Out / Non-Contributing Factors

1. **Image Normalization Pipeline:**
   - *Verification:* The forward dataset pipeline maps raw PIL RGB images $[0, 255]$ to $[-1.0, 1.0]$ via `T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])`. In reverse sampling, output tensors are clamped to $[-1.0, 1.0]$, scaled via $(x + 1.0) / 2.0 \times 255$, and cast to `uint8`. No clipping, negative underflows, or color inversion occurred.
2. **Conditioning Signal Injection:**
   - *Verification:* Grade labels were mapped through a learned embedding and projected directly into every residual block. Distinct average pixel intensities (e.g., Grade 1: $99.09$, Grade 2: $117.72$, Grade 4: $98.35$) confirm the network learned differential grade conditioning.
3. **Mathematical Implementation:**
   - *Verification:* Variance schedules ($\beta_t$, $\alpha_t$, $\bar{\alpha}_t$), posterior mean calculations, and Gaussian noise additions strictly adhered to validated formulations.

---

## 4. Impact on the Project

The blurriness and lack of fine lesion detail in the synthetic images directly influenced the downstream classification experiments:

### 1. Generalization on Global vs. Micro-Lesion Features
- **Global Pathology Benefits (Grades 2 & 3):** Moderate and Severe NPDR (Grades 2 and 3) involve extensive, diffuse retinal manifestations (widespread blot hemorrhages, venous beading, cotton-wool patches) that span larger spatial neighborhoods. The synthetic images successfully captured these broader color and texture shifts, explaining why Grade 3 recall improved from **$44.83\%$ (Baseline) to $58.62\%$ (DDPM Balanced)** and Grade 2 recall rose to **$84.67\%$**.
- **Fine Lesion Failure (Grade 4):** Grade 4 (Proliferative DR) depends on identifying delicate neovascular vessels and fibrous proliferations. Because the DDPM generated blurry vessel corridors rather than distinct neovascular structures, the synthetic images failed to teach the classifier the subtle diagnostic boundaries of Grade 4. Consequently, Grade 4 recall remained low at **$36.36\%$** (compared to $38.64\%$ baseline and $52.27\%$ for random undersampling).

### 2. Risk of Learning Artificial Texture Shortcuts
- Introducing $3,753$ synthetic images meant that synthetic data comprised $59.4\%$ of the balanced training set ($3,753 / 6,315$). Because synthetic images share a subtle characteristic blur and low-frequency smoothness, there is a risk that the classifier partially relies on generative smoothness artifacts rather than true clinical biomarkers.

### 3. Overall Diagnostic Takeaway
- Generative balancing via diffusion is an effective regularizer for global multi-class discrimination (Macro F1 increased from **$0.6492$ to $0.6930$**, and QWK improved from **$0.8729$ to $0.8912$**), but low-resolution synthetic images cannot replace authentic microvascular pathology for fine-grained severity grading.

---

## 5. Conclusion and Future Improvements

### Conclusion
The diagnostic investigation confirms that the blurriness observed in the synthetic retinal fundus images was primarily caused by **low training resolution ($128 \times 128$)**, **bilinear upscaling to $224 \times 224$**, and **limited training iterations ($20$ epochs)**, compounded by the compact capacity of a lightweight, attention-free U-Net and accelerated 25-step DDIM sampling. In contrast, image normalization, conditioning mechanisms, and mathematical diffusion schedules were verified to be correct and did not contribute to the blurriness.

The resulting synthetic images were effective at capturing overall color and large-scale pathology, contributing to the highest overall Macro F1 ($0.6930$) and QWK ($0.8912$) among all tested models, but lacked the microvascular clarity required to enhance Grade 4 Proliferative DR sensitivity.

### Recommended Future Improvements
To resolve these visual fidelity limitations in future iterations of RetinaAI, the following engineering enhancements are proposed:

1. **Native $224 \times 224$ or $512 \times 512$ Training:**
   - Eliminate post-generation bilinear upscaling by training the diffusion model directly at the downstream CNN resolution ($224 \times 224$) or higher.
   - Utilize PyTorch gradient checkpointing (`torch.utils.checkpoint`) and smaller micro-batches with gradient accumulation to fit within the 6 GB VRAM envelope.

2. **Extended Training Schedule ($100\text{--}200$ Epochs):**
   - Extend training from $1,600$ updates to $10,000\text{--}20,000$ updates using a cosine learning rate decay schedule, allowing the network sufficient steps to learn high-frequency textural denoising.

3. **Latent Diffusion Architecture (LDM):**
   - Transition from pixel-space diffusion to Latent Diffusion Models (LDM) using a pretrained, frozen VQ-GAN or Autoencoder. Operating in a compressed latent space enables high-resolution ($512 \times 512$) synthesis while consuming minimal GPU memory.

4. **Incorporation of Spatial Cross-Attention:**
   - Introduce lightweight cross-attention blocks at the bottleneck level ($16 \times 16$ or $8 \times 8$ feature maps) to guide lesion synthesis more precisely from clinical grade tokens.

5. **Increased DDIM Sampling Steps ($50\text{--}100$ Steps):**
   - Increase reverse trajectory evaluation from 25 to 50 or 100 DDIM steps for final dataset generation to minimize discretization error and sharpen vessel boundaries.

6. **Perceptual and High-Frequency Loss Functions:**
   - Augment the standard MSE noise prediction loss with a frequency-aware loss (e.g., Sobel edge loss or VGG perceptual loss) to heavily penalize blurry retinal arcade vessels.
