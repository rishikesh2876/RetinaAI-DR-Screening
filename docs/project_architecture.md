# RetinaAI: Project Architecture

## System Overview
RetinaAI implements an Agentic AI framework for Diabetic Retinopathy (DR) screening:
1. **Image Quality Agent**: Pre-screens fundus images for focus, field-of-view, illumination, and artifacts.
2. **Diagnosis Agent**: Employs deep ensemble (CNN + ViT) to classify DR severity (0: No DR, 1: Mild, 2: Moderate, 3: Severe, 4: Proliferative DR).
3. **Confidence Agent**: Calculates predictive entropy, ensemble consensus, and determines referral confidence thresholds.
4. **Reporting Agent**: Synthesizes clinical reports with Grad-CAM / Attention overlays and triage recommendations.
5. **Orchestrator**: Manages state transitions, fallbacks for ungradable images, and specialist alerts.
