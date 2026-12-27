"""Small, dependency-free metric helpers."""

from dataclasses import dataclass


def rate(numerator: int, denominator: int) -> float | None:
    """numerator / denominator rounded to 4 places, or None when nothing was measured."""
    if denominator == 0:
        return None
    return round(numerator / denominator, 4)


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100) of a non-empty list."""
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round(q / 100 * len(ordered) + 0.5) - 1))
    return ordered[index]


@dataclass
class Confusion:
    """Binary confusion matrix. 'Positive' is always the thing we must catch."""

    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    def add(self, actual_positive: bool, predicted_positive: bool) -> None:
        if actual_positive and predicted_positive:
            self.tp += 1
        elif actual_positive:
            self.fn += 1
        elif predicted_positive:
            self.fp += 1
        else:
            self.tn += 1

    @property
    def recall(self) -> float | None:
        return rate(self.tp, self.tp + self.fn)

    @property
    def precision(self) -> float | None:
        return rate(self.tp, self.tp + self.fp)

    @property
    def false_positive_rate(self) -> float | None:
        return rate(self.fp, self.fp + self.tn)

    def as_metrics(self, prefix: str) -> dict[str, float | int | None]:
        return {
            f"{prefix}tp": self.tp,
            f"{prefix}fp": self.fp,
            f"{prefix}tn": self.tn,
            f"{prefix}fn": self.fn,
            f"{prefix}recall": self.recall,
            f"{prefix}precision": self.precision,
            f"{prefix}false_positive_rate": self.false_positive_rate,
        }
