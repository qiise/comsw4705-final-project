"""Çano and Bojar (2020), Equation 2 labels and Equation 1 h-score."""
import math


def classify(mean_fp, threshold):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and in [0,1]")
    if mean_fp is None or not math.isfinite(mean_fp) or not 0 <= mean_fp <= 1:
        raise ValueError("Only defined probability fractions in [0,1] can be classified")
    return "h" if mean_fp < threshold else "m"


def human_likeliness(scores, threshold):
    """Caller must explicitly supply only successfully scored sentences."""
    classify(0., threshold)  # Validate threshold even for an empty set.
    labels = [classify(score, threshold) for score in scores]
    return {"threshold": threshold, "num_scored_sentences": len(labels),
            "human_predictions": labels.count("h"), "machine_predictions": labels.count("m"),
            "h_score": labels.count("h") / len(labels) if labels else None}


def calibrate_threshold(human_scores, machine_scores):
    """Maximize balanced accuracy on separate labeled calibration data.

    This choice of optimization criterion is a project protocol, not a formula
    specified by the paper. Ties choose the smallest threshold. Reported fit
    accuracy is resubstitution accuracy, NOT held-out classifier performance.
    """
    human_scores, machine_scores = list(human_scores), list(machine_scores)
    if not human_scores or not machine_scores:
        raise ValueError("Both human and machine calibration scores are required")
    values = sorted(set(human_scores + machine_scores))
    for value in values:
        classify(value, .5)
    thresholds = sorted({0., 1., *[(a + b) / 2 for a, b in zip(values, values[1:])]})
    candidates = []
    for threshold in thresholds:
        human_recall = sum(s < threshold for s in human_scores) / len(human_scores)
        machine_recall = sum(s >= threshold for s in machine_scores) / len(machine_scores)
        candidates.append({"threshold": threshold, "balanced_accuracy": (human_recall + machine_recall) / 2,
                           "human_recall": human_recall, "machine_recall": machine_recall})
    best = max(candidates, key=lambda item: (item["balanced_accuracy"], -item["threshold"]))
    return {**best, "human_count": len(human_scores), "machine_count": len(machine_scores),
            "criterion": "calibration balanced accuracy; smallest-threshold tie break",
            "performance_scope": "calibration fit only; not held-out validation", "candidates": candidates}
