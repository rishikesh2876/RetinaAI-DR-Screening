"""Confidence Agent for RetinaAI Screening Pipeline.

This agent evaluates softmax probability distributions produced by the DRClassificationAgent
to quantify prediction confidence, measure top-two class separation (margin), and flag
uncertain predictions for human review.

Threshold Methodology (Validation-Derived Provisional Thresholds):
- Evaluated on the held-out APTOS 2019 validation split (N=550, Val Acc = 82.91%)
  without touching the internal test split (N=550).
- Defaults:
  - high_confidence_thresh = 0.85, high_margin_thresh = 0.50 (captures high-agreement cohort)
  - low_confidence_thresh  = 0.65, low_margin_thresh  = 0.25 (isolates low-confidence / narrow-margin predictions)

Strict scope boundaries & limitations:
- Does NOT perform image processing, DR grading, or Attention Rollout computation.
- Does NOT treat raw neural network softmax outputs as calibrated clinical probabilities.
- Does NOT guarantee prediction correctness or claim to catch all misclassifications.
- Does NOT perform multi-model disagreement detection (active workflow uses one ViT-Tiny model).
- Does NOT make clinical referral, triage, or treatment recommendations.
"""

import math
import re
from typing import Optional, Dict, Tuple, List, Any

from src.agents.classification_agent import DR_GRADE_DESCRIPTIONS
from src.schemas.agent_schemas import (
    ClassificationReport,
    ClassificationStatus,
    ConfidenceReport,
    ConfidenceExecutionStatus,
    ConfidenceStatus,
)
from src.utils.constants import NUM_CLASSES
from src.utils.logger import get_logger

logger = get_logger("ConfidenceAgent")


class ConfidenceAgent:
    """Specialist agent that evaluates DR prediction confidence and flags uncertain cases.

    Attributes:
        high_confidence_thresh: Minimum max softmax probability required for HIGH confidence.
        high_margin_thresh: Minimum top-two probability margin required for HIGH confidence.
        low_confidence_thresh: Max softmax probability below which prediction is classified LOW.
        low_margin_thresh: Top-two margin below which prediction is classified LOW.
        flag_moderate_for_review: Whether MODERATE predictions also set requires_human_review=True.
        prob_sum_tolerance: Allowed absolute deviation from 1.0 when validating probability sums.
    """

    def __init__(
        self,
        high_confidence_thresh: float = 0.85,
        high_margin_thresh: float = 0.50,
        low_confidence_thresh: float = 0.65,
        low_margin_thresh: float = 0.25,
        flag_moderate_for_review: bool = False,
        prob_sum_tolerance: float = 0.02,
    ) -> None:
        if not (0.0 <= low_confidence_thresh <= high_confidence_thresh <= 1.0):
            raise ValueError(
                f"Invalid confidence thresholds: expected 0.0 <= low ({low_confidence_thresh}) "
                f"<= high ({high_confidence_thresh}) <= 1.0."
            )
        if not (0.0 <= low_margin_thresh <= high_margin_thresh <= 1.0):
            raise ValueError(
                f"Invalid margin thresholds: expected 0.0 <= low ({low_margin_thresh}) "
                f"<= high ({high_margin_thresh}) <= 1.0."
            )
        if prob_sum_tolerance <= 0.0:
            raise ValueError("prob_sum_tolerance must be strictly positive.")

        self.high_confidence_thresh = float(high_confidence_thresh)
        self.high_margin_thresh = float(high_margin_thresh)
        self.low_confidence_thresh = float(low_confidence_thresh)
        self.low_margin_thresh = float(low_margin_thresh)
        self.flag_moderate_for_review = bool(flag_moderate_for_review)
        self.prob_sum_tolerance = float(prob_sum_tolerance)

    def get_thresholds_dict(self) -> Dict[str, float]:
        """Returns configured thresholds as a serializable dictionary."""
        return {
            "high_confidence_thresh": self.high_confidence_thresh,
            "high_margin_thresh": self.high_margin_thresh,
            "low_confidence_thresh": self.low_confidence_thresh,
            "low_margin_thresh": self.low_margin_thresh,
        }

    def evaluate_confidence(
        self,
        classification_report: Optional[ClassificationReport],
        image_id: Optional[str] = None,
    ) -> ConfidenceReport:
        """Evaluates classification probabilities and assigns confidence status.

        Args:
            classification_report: Output dataclass from DRClassificationAgent.
            image_id: Optional image identifier override.

        Returns:
            ConfidenceReport with max probability, runner-up probability, margin,
            status tier (HIGH/MODERATE/LOW/UNAVAILABLE), and human review flag.
        """
        resolved_id = (
            image_id
            or (getattr(classification_report, "image_id", None) if classification_report else None)
            or "unknown_image"
        )
        thresholds = self.get_thresholds_dict()

        # -----------------------------------------------------------------
        # 1. Upstream Classification Availability Gate
        # -----------------------------------------------------------------
        if classification_report is None:
            msg = "Confidence assessment blocked: upstream DRClassificationAgent report is missing."
            logger.warning(f"[{resolved_id}] {msg}")
            return ConfidenceReport(
                image_id=resolved_id,
                status=ConfidenceExecutionStatus.BLOCKED_BY_CLASSIFICATION.value,
                confidence_status=ConfidenceStatus.UNAVAILABLE.value,
                requires_human_review=True,
                review_reason="Upstream classification output is missing; human review required.",
                thresholds_used=thresholds,
                error_message=msg,
            )

        if classification_report.status != ClassificationStatus.SUCCESS.value:
            msg = (
                f"Confidence assessment blocked because upstream classification status is "
                f"'{classification_report.status}'."
            )
            logger.info(f"[{resolved_id}] {msg}")
            return ConfidenceReport(
                image_id=resolved_id,
                status=ConfidenceExecutionStatus.BLOCKED_BY_CLASSIFICATION.value,
                predicted_grade=classification_report.predicted_grade,
                predicted_grade_label=classification_report.predicted_grade_label,
                confidence_status=ConfidenceStatus.UNAVAILABLE.value,
                requires_human_review=True,
                review_reason=f"Classification did not complete ({classification_report.status}); human review required.",
                thresholds_used=thresholds,
                error_message=classification_report.error_message or msg,
            )

        # -----------------------------------------------------------------
        # 2. Validate Predicted Grade and 5-Class Probability Distribution
        # -----------------------------------------------------------------
        parsed_probs, val_error = self._parse_and_validate_probabilities(
            classification_report.class_probabilities,
            classification_report.predicted_grade,
        )
        if parsed_probs is None:
            logger.error(f"[{resolved_id}] Invalid probability distribution: {val_error}")
            return ConfidenceReport(
                image_id=resolved_id,
                status=ConfidenceExecutionStatus.FAILED_CONFIDENCE.value,
                predicted_grade=classification_report.predicted_grade,
                predicted_grade_label=classification_report.predicted_grade_label,
                confidence_status=ConfidenceStatus.UNAVAILABLE.value,
                requires_human_review=True,
                review_reason=(
                    "Confidence evaluation failed due to invalid class probability distribution; "
                    "human review required."
                ),
                thresholds_used=thresholds,
                error_message=val_error,
            )

        # -----------------------------------------------------------------
        # 3. Extract Top-1, Top-2, and Margin Metrics
        # -----------------------------------------------------------------
        pred_grade = int(classification_report.predicted_grade)  # type: ignore[arg-type]
        # Sort grades descending by probability; use pred_grade tie-break preference
        sorted_items: List[Tuple[int, float]] = sorted(
            parsed_probs.items(),
            key=lambda kv: (kv[1], 1 if kv[0] == pred_grade else 0),
            reverse=True,
        )

        top1_grade, max_prob = sorted_items[0]
        top2_grade, second_prob = sorted_items[1]
        margin = max(0.0, max_prob - second_prob)

        max_prob_r = round(max_prob, 6)
        second_prob_r = round(second_prob, 6)
        margin_r = round(margin, 6)

        top1_label = classification_report.predicted_grade_label or DR_GRADE_DESCRIPTIONS.get(
            top1_grade, f"Grade {top1_grade}"
        )
        top2_label = DR_GRADE_DESCRIPTIONS.get(top2_grade, f"Grade {top2_grade}")

        # -----------------------------------------------------------------
        # 4. Evaluate Confidence Tiers & Human Review Flag
        # -----------------------------------------------------------------
        is_low_prob = max_prob < self.low_confidence_thresh
        is_low_margin = margin < self.low_margin_thresh

        if is_low_prob or is_low_margin:
            conf_status = ConfidenceStatus.LOW.value
            requires_review = True
            reasons: List[str] = []
            if is_low_prob:
                reasons.append(
                    f"maximum softmax probability ({max_prob:.2%}) is below the "
                    f"low-confidence threshold ({self.low_confidence_thresh:.0%})"
                )
            if is_low_margin:
                reasons.append(
                    f"top-two probability margin ({margin:.2%}) is below the "
                    f"minimum margin threshold ({self.low_margin_thresh:.0%}) "
                    f"with Grade {top2_grade} ({top2_label}) at {second_prob:.2%}"
                )
            review_reason = (
                f"LOW confidence — " + " and ".join(reasons) + ". Flagged for human review."
            )

        elif max_prob >= self.high_confidence_thresh and margin >= self.high_margin_thresh:
            conf_status = ConfidenceStatus.HIGH.value
            requires_review = False
            review_reason = (
                f"Meets provisional HIGH confidence criteria (max probability {max_prob:.2%} >= "
                f"{self.high_confidence_thresh:.0%}, margin {margin:.2%} >= {self.high_margin_thresh:.0%}). "
                f"Note: uncalibrated softmax confidence does not guarantee prediction correctness."
            )

        else:
            conf_status = ConfidenceStatus.MODERATE.value
            requires_review = self.flag_moderate_for_review
            caution_parts: List[str] = []
            if max_prob < self.high_confidence_thresh:
                caution_parts.append(
                    f"max softmax probability ({max_prob:.2%}) is below {self.high_confidence_thresh:.0%}"
                )
            if margin < self.high_margin_thresh:
                caution_parts.append(
                    f"top-two margin ({margin:.2%}) vs Grade {top2_grade} ({top2_label}, {second_prob:.2%}) "
                    f"is below {self.high_margin_thresh:.0%}"
                )
            review_reason = (
                "MODERATE confidence uncertainty — "
                + " and ".join(caution_parts)
                + ". Interpret prediction cautiously."
            )

        logger.info(
            f"[{resolved_id}] Confidence={conf_status} (max={max_prob_r:.4f}, "
            f"second={second_prob_r:.4f}, margin={margin_r:.4f}, review={requires_review})"
        )

        return ConfidenceReport(
            image_id=resolved_id,
            status=ConfidenceExecutionStatus.SUCCESS.value,
            predicted_grade=top1_grade,
            predicted_grade_label=top1_label,
            confidence_score=max_prob_r,
            second_highest_probability=second_prob_r,
            second_highest_grade=top2_grade,
            second_highest_grade_label=top2_label,
            confidence_margin=margin_r,
            confidence_status=conf_status,
            requires_human_review=requires_review,
            review_reason=review_reason,
            thresholds_used=thresholds,
            error_message=None,
        )

    def assess_confidence(
        self,
        classification_report: Optional[ClassificationReport],
        image_id: Optional[str] = None,
    ) -> ConfidenceReport:
        """Alias for evaluate_confidence()."""
        return self.evaluate_confidence(classification_report=classification_report, image_id=image_id)

    def _parse_and_validate_probabilities(
        self,
        class_probabilities: Any,
        predicted_grade: Optional[int],
    ) -> Tuple[Optional[Dict[int, float]], Optional[str]]:
        """Validates that class_probabilities forms a clean 5-class probability distribution."""
        if predicted_grade is None or not isinstance(predicted_grade, int) or isinstance(predicted_grade, bool):
            return None, f"Invalid or missing predicted_grade: {predicted_grade!r}."

        if not (0 <= predicted_grade < NUM_CLASSES):
            return None, f"predicted_grade {predicted_grade} is outside valid range [0, {NUM_CLASSES - 1}]."

        if not isinstance(class_probabilities, dict) or len(class_probabilities) == 0:
            return None, "class_probabilities dictionary is missing or empty."

        parsed: Dict[int, float] = {}
        for raw_k, raw_v in class_probabilities.items():
            grade_idx = self._extract_grade_index(raw_k)
            if grade_idx is None:
                return None, f"Unrecognized DR grade key in class_probabilities: {raw_k!r}."
            if grade_idx in parsed:
                return None, f"Duplicate grade index {grade_idx} in class_probabilities."

            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
                return None, f"Non-numeric probability value for grade {grade_idx}: {raw_v!r}."

            prob_val = float(raw_v)
            if not math.isfinite(prob_val):
                return None, f"Non-finite probability (NaN/Inf) for grade {grade_idx}: {prob_val}."
            if prob_val < 0.0 or prob_val > 1.0:
                return None, f"Probability out of bounds [0.0, 1.0] for grade {grade_idx}: {prob_val}."

            parsed[grade_idx] = prob_val

        if len(parsed) != NUM_CLASSES:
            missing = [g for g in range(NUM_CLASSES) if g not in parsed]
            return None, f"Incomplete probability distribution; missing grades: {missing}."

        prob_sum = sum(parsed.values())
        if abs(prob_sum - 1.0) > self.prob_sum_tolerance:
            return None, (
                f"Invalid probability distribution sum ({prob_sum:.6f}); expected 1.0 "
                f"within tolerance ±{self.prob_sum_tolerance}."
            )

        max_prob = max(parsed.values())
        if abs(parsed[predicted_grade] - max_prob) > 1e-4:
            argmax_grade = max(parsed.items(), key=lambda kv: kv[1])[0]
            return None, (
                f"Inconsistent classification report: predicted_grade={predicted_grade} "
                f"(p={parsed[predicted_grade]:.4f}) does not match argmax grade={argmax_grade} "
                f"(p={max_prob:.4f})."
            )

        return parsed, None

    @staticmethod
    def _extract_grade_index(key: Any) -> Optional[int]:
        """Extracts integer DR grade 0..4 from keys like '0' or 'Grade 0 (No DR)'."""
        if isinstance(key, int) and not isinstance(key, bool):
            return key if 0 <= key < NUM_CLASSES else None
        s = str(key).strip()
        if s.isdigit():
            val = int(s)
            return val if 0 <= val < NUM_CLASSES else None
        match = re.match(r"^Grade\s+(\d+)\b", s, flags=re.IGNORECASE)
        if match:
            val = int(match.group(1))
            return val if 0 <= val < NUM_CLASSES else None
        return None
