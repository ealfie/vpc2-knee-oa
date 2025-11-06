import torch
from torchmetrics import Metric, Accuracy, CohenKappa, Precision, Recall, F1Score, MetricCollection, Specificity

import logging


logger = logging.getLogger(__name__)


class DiseaseMetricWrapper(Metric):
    """Wraps a binary classification metric to operate on multiclass disease labels.

    Converts multiclass predictions/targets into binary form using a threshold:
        disease = (class_index >= disease_threshold)

    Args:
        base_metric (Metric): a torchmetrics binary metric instance (e.g., Specificity(task='binary')).
        disease_threshold (int): class index threshold to define 'disease'.
    """

    def __init__(self, base_metric: Metric, disease_threshold: int = 3):
        super().__init__()
        self.metric = base_metric
        self.disease_threshold = disease_threshold

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        # Convert multiclass → binary
        disease_preds = (preds >= self.disease_threshold).long()
        disease_targets = (target >= self.disease_threshold).long()
        self.metric.update(disease_preds, disease_targets)

    def compute(self):
        return self.metric.compute()

    def reset(self):
        self.metric.reset()


def get_classification_metrics(num_classes: int, prefix: str = "", disease_threshold: int = 3) -> MetricCollection:
    metrics = MetricCollection({
        "accuracy": Accuracy(task="multiclass", num_classes=num_classes),
        "precision": Precision(task="multiclass", num_classes=num_classes),

        "accuracy_macro": Accuracy(task="multiclass", num_classes=num_classes, average="macro"),
        "precision_macro": Precision(task="multiclass", num_classes=num_classes, average="macro"),
        "recall_macro": Recall(task="multiclass", num_classes=num_classes, average="macro"),
        "f1_macro": F1Score(task="multiclass", num_classes=num_classes, average="macro"),

        "qwk": CohenKappa(task="multiclass", num_classes=num_classes, weights="quadratic"),

        "disease_specificity": DiseaseMetricWrapper(
            Specificity(task="binary"), disease_threshold=disease_threshold
        ),
        "disease_recall": DiseaseMetricWrapper(
            Recall(task="binary"), disease_threshold=disease_threshold
        ),
        "disease_f1": DiseaseMetricWrapper(
            F1Score(task="binary"), disease_threshold=disease_threshold
        ),
    })
    return metrics.clone(prefix=prefix)

