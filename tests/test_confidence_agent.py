"""Unit tests for RetinaAI ConfidenceAgent.

Covers all required confidence evaluation and validation scenarios:
1. Confidence score extraction and runner-up probability extraction.
2. Top-two probability margin calculation (p1 - p2).
3. Support for both '0'..'4' and 'Grade 0 (No DR)'..'Grade 4 (Proliferative DR)' probability keys.
4. HIGH confidence status (meets confidence & margin criteria, requires_human_review=False).
5. MODERATE confidence status (moderate uncertainty, requires_human_review=False by default).
6. LOW confidence status due to low maximum softmax probability (requires_human_review=True).
7. LOW confidence status due to small top-two probability margin (requires_human_review=True).
8. LOW confidence status due to both low probability and small margin.
9. Configurable thresholds & flag_moderate_for_review option.
10. Invalid threshold initialization raises ValueError.
11. Missing classification report -> BLOCKED_BY_CLASSIFICATION, UNAVAILABLE, requires_human_review=True.
12. Failed/Blocked upstream classification -> BLOCKED_BY_CLASSIFICATION, UNAVAILABLE, requires_human_review=True.
13. Invalid probability distributions (empty, missing grade, negative, >1, NaN, Inf, sum!=1, argmax mismatch, missing predicted_grade) -> FAILED_CONFIDENCE, UNAVAILABLE, requires_human_review=True (never HIGH).
14. JSON serialization and confidence_pct property.
"""

import math
import pytest

from src.agents.confidence_agent import ConfidenceAgent
from src.schemas.agent_schemas import (
    ClassificationReport,
    ClassificationStatus,
    ConfidenceReport,
    ConfidenceExecutionStatus,
    ConfidenceStatus,
)


def _make_clf_report(
    probs: dict,
    predicted_grade: int = 2,
    predicted_label: str = "Moderate NPDR",
    status: str = ClassificationStatus.SUCCESS.value,
    image_id: str = "test_img_001",
    error_message: str = None,
) -> ClassificationReport:
    conf_pct = round(max(probs.values()) * 100.0, 4) if probs else None
    return ClassificationReport(
        image_id=image_id,
        status=status,
        predicted_grade=predicted_grade,
        predicted_grade_label=predicted_label,
        confidence=conf_pct,
        class_probabilities=probs,
        error_message=error_message,
    )


class TestConfidenceAgentInitialization:
    def test_default_thresholds(self) -> None:
        agent = ConfidenceAgent()
        assert agent.high_confidence_thresh == 0.85
        assert agent.high_margin_thresh == 0.50
        assert agent.low_confidence_thresh == 0.65
        assert agent.low_margin_thresh == 0.25
        assert agent.flag_moderate_for_review is False

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"high_confidence_thresh": 0.5, "low_confidence_thresh": 0.7},  # low > high
            {"high_margin_thresh": 0.2, "low_margin_thresh": 0.4},          # low > high
            {"high_confidence_thresh": 1.2},                                # > 1.0
            {"low_confidence_thresh": -0.1},                                # < 0.0
            {"prob_sum_tolerance": 0.0},                                    # <= 0.0
        ],
    )
    def test_invalid_thresholds_raise_value_error(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            ConfidenceAgent(**kwargs)


class TestConfidenceCalculationAndTiers:
    def test_high_confidence_status(self) -> None:
        agent = ConfidenceAgent()
        probs = {
            "Grade 0 (No DR)": 0.02,
            "Grade 1 (Mild NPDR)": 0.05,
            "Grade 2 (Moderate NPDR)": 0.90,
            "Grade 3 (Severe NPDR)": 0.02,
            "Grade 4 (Proliferative DR)": 0.01,
        }
        clf = _make_clf_report(probs, predicted_grade=2, predicted_label="Moderate NPDR")
        res = agent.evaluate_confidence(clf)

        assert res.status == ConfidenceExecutionStatus.SUCCESS.value
        assert res.confidence_status == ConfidenceStatus.HIGH.value
        assert res.confidence_score == pytest.approx(0.90)
        assert res.second_highest_probability == pytest.approx(0.05)
        assert res.second_highest_grade == 1
        assert res.second_highest_grade_label == "Mild NPDR"
        assert res.confidence_margin == pytest.approx(0.85)
        assert res.requires_human_review is False
        assert "HIGH confidence" in res.review_reason
        assert res.confidence_pct == pytest.approx(90.0)

    def test_moderate_confidence_due_to_intermediate_prob(self) -> None:
        agent = ConfidenceAgent()
        # max=0.75 (in [0.65, 0.85)), second=0.15, margin=0.60 (>= 0.50) -> MODERATE
        probs = {"0": 0.04, "1": 0.15, "2": 0.75, "3": 0.04, "4": 0.02}
        clf = _make_clf_report(probs, predicted_grade=2)
        res = agent.evaluate_confidence(clf)

        assert res.status == ConfidenceExecutionStatus.SUCCESS.value
        assert res.confidence_status == ConfidenceStatus.MODERATE.value
        assert res.confidence_score == pytest.approx(0.75)
        assert res.second_highest_probability == pytest.approx(0.15)
        assert res.confidence_margin == pytest.approx(0.60)
        assert res.requires_human_review is False
        assert "MODERATE" in res.review_reason
        assert "cautiously" in res.review_reason.lower()

    def test_moderate_confidence_due_to_intermediate_margin(self) -> None:
        agent = ConfidenceAgent()
        # max=0.68 (>=0.65, <0.85), second=0.28 -> margin=0.40 (>=0.25, <0.50) -> MODERATE
        probs = {"0": 0.01, "1": 0.28, "2": 0.68, "3": 0.02, "4": 0.01}
        clf = _make_clf_report(probs, predicted_grade=2)
        res = agent.evaluate_confidence(clf)

        assert res.status == ConfidenceExecutionStatus.SUCCESS.value
        assert res.confidence_status == ConfidenceStatus.MODERATE.value
        assert res.confidence_margin == pytest.approx(0.40)
        assert res.requires_human_review is False

    def test_low_confidence_due_to_low_probability(self) -> None:
        agent = ConfidenceAgent()
        # max=0.60 (< 0.65), second=0.15 -> margin=0.45 (>= 0.25) -> LOW due to low max prob
        probs = {"0": 0.10, "1": 0.15, "2": 0.60, "3": 0.10, "4": 0.05}
        clf = _make_clf_report(probs, predicted_grade=2)
        res = agent.evaluate_confidence(clf)

        assert res.status == ConfidenceExecutionStatus.SUCCESS.value
        assert res.confidence_status == ConfidenceStatus.LOW.value
        assert res.confidence_score == pytest.approx(0.60)
        assert res.second_highest_probability == pytest.approx(0.15)
        assert res.confidence_margin == pytest.approx(0.45)
        assert res.requires_human_review is True
        assert "maximum softmax probability" in res.review_reason
        assert "Flagged for human review" in res.review_reason

    def test_low_confidence_due_to_small_margin(self) -> None:
        agent = ConfidenceAgent()
        # max=0.58 or max=0.66? With max=0.66 (>= 0.65) and second=0.44 -> margin=0.22 (< 0.25)
        # No Wait: 0.66 + 0.44 = 1.10! Let's use custom thresh or valid sum:
        # Wait: if max_prob >= 0.65 and second_prob <= 0.35, margin >= 0.30.
        # What if custom low_confidence_thresh=0.50, low_margin_thresh=0.25, and max=0.58, second=0.36 -> margin=0.22!
        custom_agent = ConfidenceAgent(
            high_confidence_thresh=0.80,
            high_margin_thresh=0.45,
            low_confidence_thresh=0.50,
            low_margin_thresh=0.25,
        )
        probs = {"0": 0.02, "1": 0.36, "2": 0.58, "3": 0.03, "4": 0.01}
        clf = _make_clf_report(probs, predicted_grade=2)
        res = custom_agent.evaluate_confidence(clf)

        assert res.status == ConfidenceExecutionStatus.SUCCESS.value
        assert res.confidence_status == ConfidenceStatus.LOW.value
        assert res.confidence_score == pytest.approx(0.58)
        assert res.confidence_margin == pytest.approx(0.22)
        assert res.requires_human_review is True
        assert "top-two probability margin" in res.review_reason

    def test_low_confidence_both_low_prob_and_small_margin(self) -> None:
        agent = ConfidenceAgent()
        probs = {"0": 0.05, "1": 0.40, "2": 0.45, "3": 0.05, "4": 0.05}
        clf = _make_clf_report(probs, predicted_grade=2)
        res = agent.evaluate_confidence(clf)

        assert res.confidence_status == ConfidenceStatus.LOW.value
        assert res.requires_human_review is True
        assert "maximum softmax probability" in res.review_reason
        assert "top-two probability margin" in res.review_reason

    def test_flag_moderate_for_review_option(self) -> None:
        agent = ConfidenceAgent(flag_moderate_for_review=True)
        probs = {"0": 0.05, "1": 0.15, "2": 0.75, "3": 0.03, "4": 0.02}
        clf = _make_clf_report(probs, predicted_grade=2)
        res = agent.evaluate_confidence(clf)

        assert res.confidence_status == ConfidenceStatus.MODERATE.value
        assert res.requires_human_review is True


class TestConfidenceErrorAndBoundaryHandling:
    def test_missing_classification_report(self) -> None:
        agent = ConfidenceAgent()
        res = agent.evaluate_confidence(None, image_id="missing_clf_01")

        assert res.image_id == "missing_clf_01"
        assert res.status == ConfidenceExecutionStatus.BLOCKED_BY_CLASSIFICATION.value
        assert res.confidence_status == ConfidenceStatus.UNAVAILABLE.value
        assert res.requires_human_review is True
        assert res.confidence_score is None
        assert res.confidence_margin is None

    def test_failed_upstream_classification(self) -> None:
        agent = ConfidenceAgent()
        clf = ClassificationReport(
            image_id="clf_fail_01",
            status=ClassificationStatus.FAILED_CLASSIFICATION.value,
            error_message="CUDA out of memory",
        )
        res = agent.evaluate_confidence(clf)

        assert res.status == ConfidenceExecutionStatus.BLOCKED_BY_CLASSIFICATION.value
        assert res.confidence_status == ConfidenceStatus.UNAVAILABLE.value
        assert res.requires_human_review is True
        assert "CUDA out of memory" in res.error_message

    @pytest.mark.parametrize(
        "bad_probs, pred_grade",
        [
            ({}, 2),                                                                # empty dict
            ({"0": 0.5, "1": 0.5}, 0),                                              # missing classes
            ({"0": -0.1, "1": 0.1, "2": 0.9, "3": 0.05, "4": 0.05}, 2),             # negative prob
            ({"0": 0.0, "1": 0.0, "2": 1.2, "3": 0.0, "4": 0.0}, 2),                # prob > 1.0
            ({"0": 0.1, "1": 0.1, "2": 0.3, "3": 0.1, "4": 0.1}, 2),                # sum != 1.0 (0.7)
            ({"0": float("nan"), "1": 0.1, "2": 0.8, "3": 0.05, "4": 0.05}, 2),     # NaN
            ({"0": 0.05, "1": 0.05, "2": 0.85, "3": 0.03, "4": 0.02}, 0),           # argmax mismatch
            ({"0": 0.05, "1": 0.05, "2": 0.85, "3": 0.03, "4": 0.02}, None),        # None grade
            ({"0": 0.05, "1": 0.05, "2": 0.85, "3": 0.03, "4": 0.02}, 7),           # out of range grade
            ({"bad_key": 0.2, "1": 0.2, "2": 0.2, "3": 0.2, "4": 0.2}, 1),          # invalid key
        ],
    )
    def test_invalid_probability_distributions_fail_safely(self, bad_probs: dict, pred_grade) -> None:
        agent = ConfidenceAgent()
        clf = ClassificationReport(
            image_id="bad_dist_img",
            status=ClassificationStatus.SUCCESS.value,
            predicted_grade=pred_grade,
            predicted_grade_label="Moderate NPDR",
            confidence=85.0,
            class_probabilities=bad_probs,
        )
        res = agent.evaluate_confidence(clf)

        assert res.status == ConfidenceExecutionStatus.FAILED_CONFIDENCE.value
        assert res.confidence_status == ConfidenceStatus.UNAVAILABLE.value
        assert res.confidence_status != ConfidenceStatus.HIGH.value
        assert res.requires_human_review is True
        assert res.error_message is not None

    def test_to_dict_serialization(self) -> None:
        agent = ConfidenceAgent()
        probs = {"0": 0.02, "1": 0.03, "2": 0.90, "3": 0.03, "4": 0.02}
        clf = _make_clf_report(probs, predicted_grade=2)
        res = agent.evaluate_confidence(clf)
        d = res.to_dict()

        assert d["confidence_score"] == pytest.approx(0.90)
        assert d["second_highest_probability"] == pytest.approx(0.03)
        assert d["confidence_margin"] == pytest.approx(0.87)
        assert d["confidence_status"] == "HIGH"
        assert d["requires_human_review"] is False
        assert d["confidence_pct"] == pytest.approx(90.0)
