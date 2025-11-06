
from typing import List
import logging
import lightning as L
import torch
import wandb
from torchmetrics import MetricCollection
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from custom_metrics import get_classification_metrics

logger = logging.getLogger(__name__)


class MetricsLoggerCallback(L.Callback):
    """
    A callback to compute and log a collection of classification metrics and a
    confusion matrix at the end of the validation and test epochs.
    """

    def __init__(
        self,
        num_classes: int,
        disease_threshold: int = 3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.disease_threshold = disease_threshold

        # Create separate metric collections for validation and test
        self.val_metrics = get_classification_metrics(
                num_classes, prefix="val/", disease_threshold=disease_threshold
            )

        self.test_metrics = get_classification_metrics(
                num_classes, prefix="test/", disease_threshold=disease_threshold
            )

        self.val_preds: List[torch.Tensor] = []
        self.val_targets: List[torch.Tensor] = []
        self.test_preds: List[torch.Tensor] = []
        self.test_targets: List[torch.Tensor] = []

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        if isinstance(outputs, dict) and "preds" in outputs and "targets" in outputs:
            self.val_preds.append(outputs["preds"].cpu())
            self.val_targets.append(outputs["targets"].cpu())
        else:
            logger.error("Outputs missing 'preds' or 'targets' keys in validation batch end.")

    def on_test_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        if isinstance(outputs, dict) and "preds" in outputs and "targets" in outputs:
            self.test_preds.append(outputs["preds"].cpu())
            self.test_targets.append(outputs["targets"].cpu())
        else:
            logger.error("Outputs missing 'preds' or 'targets' keys in test batch end.")

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        all_preds = torch.cat(self.val_preds)
        all_targets = torch.cat(self.val_targets)
        self._compute_and_log(trainer, pl_module, self.val_metrics, all_preds, all_targets, stage="val")
        self.val_preds.clear()
        self.val_targets.clear()

    def on_test_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        all_preds = torch.cat(self.test_preds)
        all_targets = torch.cat(self.test_targets)
        self._compute_and_log(trainer, pl_module, self.test_metrics, all_preds, all_targets, stage="test")
        self.test_preds.clear()
        self.test_targets.clear()

    def _compute_and_log(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        metrics: MetricCollection,
        preds: torch.Tensor,
        targets: torch.Tensor,
        stage: str,
    ):
        # Update and compute standard metrics
        metrics.update(preds, targets)
        log_data = metrics.compute()
        metrics.reset()

        # Generate and add confusion matrix data if enabled
        preds_np = preds.cpu().numpy()
        targets_np = targets.cpu().numpy()
        class_names = getattr(pl_module, "class_names", None)
            
        #     # Interactive confusion matrix
        cm_interactive = wandb.plot.confusion_matrix(
                 preds=preds_np, y_true=targets_np, class_names=class_names
             )

        # Confusion matrix as a table
        cm = confusion_matrix(targets_np, preds_np)
        cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
        cm_df_reset = cm_df.reset_index().rename(columns={'index': 'True/Predicted'})
        cm_df_reset.columns = [str(c) for c in cm_df_reset.columns]
        log_data[f"{stage}/confusion_matrix_table"] = wandb.Table(dataframe=cm_df_reset)

        # Confusion matrix as a heatmap plot
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title(f'Confusion Matrix - {stage.capitalize()} @ Epoch {trainer.current_epoch}')
        plt.tight_layout()
        log_data[f"{stage}/confusion_matrix_plot"] = wandb.Image(fig)
        plt.close(fig)

        # Log everything to the appropriate place
        is_test_stage = stage == "test"

        if hasattr(trainer.logger, "experiment"):
            if is_test_stage:
                trainer.logger.experiment.summary.update(log_data)
                trainer.logger.experiment.log({f"{stage}/confusion_matrix": cm_interactive})
            else:
                trainer.logger.experiment.log(log_data)
                trainer.logger.experiment.log({f"{stage}/confusion_matrix": cm_interactive})
        else:
            logger.warning("Trainer logger does not have an experiment attribute; cannot log metrics.")
