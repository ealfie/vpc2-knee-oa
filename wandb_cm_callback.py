import torch
import lightning as L
import torch
import wandb

import logging


logger = logging.getLogger(__name__)


class WandbConfusionMatrixLogger(L.Callback):
    """
    Logs a Weights & Biases interactive confusion matrix, a confusion matrix table,
    and a confusion matrix plot at the end of validation and/or test epochs.

    Requirements from your LightningModule:
      • validation_step/test_step must return {"preds": preds, "targets": targets}
        where preds and targets are 1D tensors of class indices
      • pl_module.class_names must be a list of class names
    """

    def __init__(self, log_val: bool = True, log_test: bool = True):
        super().__init__()
        self.log_val = log_val
        self.log_test = log_test
        self.val_preds, self.val_targets = [], []
        self.test_preds, self.test_targets = [], []

    # ---------------- Validation ---------------- #
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if not self.log_val or outputs is None:
            return
        self.val_preds.append(outputs["preds"].detach().cpu())  # type: ignore
        self.val_targets.append(outputs["targets"].detach().cpu())  # type: ignore

    def on_validation_epoch_end(self, trainer, pl_module):
        if not self.log_val or not self.val_preds:
            return
        
        # Gather predictions and targets from all processes
        val_preds_all = torch.cat(self.val_preds)
        val_targets_all = torch.cat(self.val_targets)

        if trainer.is_global_zero:
            self._log_confmat(
                trainer,
                pl_module,
                preds=val_preds_all.flatten(),
                targets=val_targets_all.flatten(),
                phase="val",
            )
        
        self.val_preds.clear()
        self.val_targets.clear()

    # ---------------- Testing ---------------- #
    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if not self.log_test or outputs is None:
            return
        self.test_preds.append(outputs["preds"].detach().cpu())
        self.test_targets.append(outputs["targets"].detach().cpu())

    def on_test_epoch_end(self, trainer, pl_module):
        if not self.log_test or not self.test_preds:
            return
            
        # Gather predictions and targets from all processes
        test_preds_all = pl_module.all_gather(torch.cat(self.test_preds))
        test_targets_all = pl_module.all_gather(torch.cat(self.test_targets))

        if trainer.is_global_zero:
            self._log_confmat(
                trainer,
                pl_module,
                preds=test_preds_all.flatten(),
                targets=test_targets_all.flatten(),
                phase="test",
            )
        
        self.test_preds.clear()
        self.test_targets.clear()

    # ---------------- Helper ---------------- #
    @torch.no_grad()
    def _log_confmat(self, trainer, pl_module, preds, targets, phase: str):
        preds_np = preds.cpu().numpy()
        targets_np = targets.cpu().numpy()

        num_classes = getattr(pl_module.hparams, "num_classes", None)
        class_names = getattr(pl_module.hparams, "class_names", None)

        if class_names is not None and len(class_names) != num_classes:
            logger.error(
                f"Length of pl_module.class_names ({len(class_names)}) does not match num_classes ({num_classes})."
            )
            return
    
        if class_names is None and num_classes is None:
            logger.error("Cannot log confusion matrix: pl_module must have either 'class_names' or 'num_classes' attribute defined.")
            return

        if class_names is None and num_classes is not None:
            class_names = [str(i) for i in range(num_classes)]
        
        # Create and log the interactive confusion matrix
        log_data = {
            f"{phase}/confusion_matrix_interactive": wandb.plot.confusion_matrix(
                preds=preds_np,
                y_true=targets_np,
                class_names=class_names,
            ),
            "trainer/global_step": trainer.global_step,
            "epoch": trainer.current_epoch,
        }

        trainer.logger.experiment.log(log_data)


