import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import timm
import lightning as L

from focal_loss import FocalLoss

from coral import coral_criterion
from custom_metrics import get_classification_metrics


class TimmClassifierFineTuner(L.LightningModule):
    def __init__(self, backbone_name: str = "resnet50", criterion: str = "cross_entropy", num_classes: int = 5, class_weights: torch.Tensor | None = None, lr: float = 1e-3, weight_decay: float = 1e-4, focal_gamma: float = 2.0):
        super().__init__()
        self.save_hyperparameters()

        self._device_class_weights = class_weights.to(self.device) if class_weights is not None else None

        if criterion == "cross_entropy":
            num_logits = num_classes
            self.criterion = self._cross_entropy_criterion
        elif criterion == "coral":
            num_logits = num_classes - 1  # Atención: K-1 salidas para CORAL
            self.criterion = self._coral_criterion
        elif criterion == "focal_loss":
            num_logits = num_classes
            
            self.criterion = self._focal_loss_criterion
        else:
            raise ValueError(f"Unsupported criterion: {criterion}")

        self.model = timm.create_model(backbone_name, pretrained=True, num_classes=num_logits, in_chans=1)

        self.test_metrics = get_classification_metrics(num_classes, prefix="test/")
        self.val_metrics = get_classification_metrics(num_classes, prefix="val/")

    def _cross_entropy_criterion(self, logits, targets):
        loss = F.cross_entropy(logits, targets, weight=self._device_class_weights)
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        return loss, probs, preds

    def _focal_loss_criterion(self, logits, targets):
        focal_loss = FocalLoss(gamma=self.hparams.focal_gamma, weights=self._device_class_weights)
        loss = focal_loss(logits, targets)
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        return loss, probs, preds

    def _coral_criterion(self, logits, targets):
        loss, probs, preds = coral_criterion(logits, targets, self.hparams.num_classes, class_weights=self._device_class_weights)  # type: ignore
        return loss, probs, preds

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):  # type: ignore
        optimizer = optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)  # type: ignore
        scheduler = {
            "scheduler": CosineAnnealingLR(optimizer, T_max=10, eta_min=self.hparams.lr*0.01),  # type: ignore
            "interval": "epoch",
            "frequency": 1
        }
        return [optimizer], [scheduler]

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss, probs, preds = self.criterion(logits, y)
        self.log("train/loss", loss, prog_bar=True)
        acc = (preds == y).float().mean()
        self.log("train/acc", acc, prog_bar=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss, probs, preds = self.criterion(logits, y)

        self.log("val/loss", loss, prog_bar=True)
        acc = (preds == y).float().mean()
        self.log("val/acc", acc, prog_bar=True)

        self.log_dict(self.val_metrics(preds, y), prog_bar=False, on_epoch=True, on_step=False)

        return {"loss": loss, "probs": probs, "preds": preds, "targets": y}

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss, probs, preds = self.criterion(logits, y)

        self.log("test/loss", loss, prog_bar=True)
        acc = (preds == y).float().mean()
        self.log("test/acc", acc, prog_bar=True)

        self.log_dict(self.test_metrics(preds, y), prog_bar=False, on_epoch=True, on_step=False)
        return {"loss": loss, "probs": probs, "preds": preds, "targets": y}
