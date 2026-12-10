"""Evaluation metrics. FAILURE (a hallucinated answer) is the positive class.

precision  = of the answers flagged as FAILURE, how many really were failures
recall     = of the real failures, how many were flagged
f1         = balance of precision and recall
fpr        = of the CORRECT answers, how many were wrongly flagged (false alarms)
"""


def scores(gold, pred, positive="FAILURE"):
    gold, pred = list(gold), list(pred)
    tp = sum(g == positive and p == positive for g, p in zip(gold, pred))
    fp = sum(g != positive and p == positive for g, p in zip(gold, pred))
    fn = sum(g == positive and p != positive for g, p in zip(gold, pred))
    tn = sum(g != positive and p != positive for g, p in zip(gold, pred))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"n": len(gold), "precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(f1, 3), "fpr": round(fpr, 3), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
