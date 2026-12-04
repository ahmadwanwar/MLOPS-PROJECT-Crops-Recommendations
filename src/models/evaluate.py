"""Evaluation metrics + quality gates + candidate-vs-production comparison."""
from dataclasses import dataclass, field
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def compute_metrics(y_true, y_pred) -> dict:
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    per_class = {k: v["f1-score"] for k, v in rep.items()
                 if k not in ("accuracy", "macro avg", "weighted avg")}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "min_class_f1": float(min(per_class.values())),
        "worst_class": min(per_class, key=per_class.get),
        "per_class_f1": per_class,
    }


def top_k_accuracy(proba: np.ndarray, classes, y_true, k: int = 3) -> float:
    classes = np.asarray(classes)
    topk = classes[np.argsort(proba, axis=1)[:, -k:]]
    return float(np.mean([t in row for t, row in zip(y_true, topk)]))


def conf_matrix(y_true, y_pred, labels):
    return confusion_matrix(y_true, y_pred, labels=labels)


@dataclass
class GateResult:
    passed: bool
    reasons: list = field(default_factory=list)


def check_quality_gates(metrics: dict, gates: dict) -> GateResult:
    """Mandatory gates. A failing model must NOT proceed to deployment."""
    reasons = []
    if metrics["macro_f1"] < gates["min_macro_f1"]:
        reasons.append(f"macro_f1 {metrics['macro_f1']:.4f} < {gates['min_macro_f1']}")
    if metrics["min_class_f1"] < gates["min_per_class_f1"]:
        reasons.append(f"worst class '{metrics['worst_class']}' f1 "
                       f"{metrics['min_class_f1']:.4f} < {gates['min_per_class_f1']}")
    return GateResult(not reasons, reasons)


def compare_with_production(candidate: dict, production: dict | None, gates: dict) -> GateResult:
    """Predefined promotion rule: candidate must not regress more than
    max_regression_drop macro-F1 vs the deployed model, and must satisfy
    any configured min_improvement threshold."""
    if production is None:
        return GateResult(True, ["no production model - first deployment"])
    delta = candidate["macro_f1"] - production["macro_f1"]
    drop = -delta
    if drop > gates["max_regression_drop"]:
        return GateResult(False, [f"regression: candidate macro_f1 is {drop:.4f} below production"])
    min_imp = float(gates.get("min_improvement", 0.0))
    if min_imp > 0 and delta < min_imp:
        return GateResult(
            False,
            [f"insufficient improvement: delta {delta:+.4f} < min_improvement {min_imp:.4f}"],
        )
    return GateResult(True, [f"candidate macro_f1 delta = {delta:+.4f} vs production"])
