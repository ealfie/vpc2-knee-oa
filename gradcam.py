import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import List, Optional, Dict, Any
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import WandbLogger
import torchvision
import wandb
import random
import logging

logger = logging.getLogger(__name__)


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: str):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.handles = []
        self._register_hooks()

    def _register_hooks(self):
        """Attach hooks to capture forward activations and backward gradients."""
        def fwd_hook(_, __, out):
            self.activations = out

        def bwd_hook(_, __, grad_out):
            self.gradients = grad_out[0]

        for name, module in self.model.named_modules():
            if name == self.target_layer:
                self.handles.append(module.register_forward_hook(fwd_hook))
                self.handles.append(module.register_full_backward_hook(bwd_hook))
                logger.info(f"[GradCAM] Hooked into layer: {name}")
                return
        raise ValueError(f"Layer '{self.target_layer}' not found in model.")

    def generate_cam(self, x: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """Generate GradCAM heatmap for a single image tensor (1,C,H,W)."""
        self.model.eval()
        self.model.zero_grad()

        with torch.enable_grad():
            x = x.requires_grad_(True)
            out = self.model(x)

            if class_idx is None:
                class_idx = out.argmax(dim=1).item()

            score = out[0, class_idx]
            score.backward(retain_graph=False)

        grads = self.gradients[0]  # (C, H, W)
        acts = self.activations[0]  # (C, H, W)
        weights = grads.mean(dim=(1, 2))

        cam = torch.sum(weights[:, None, None] * acts, dim=0)
        cam = F.relu(cam)
        cam -= cam.min()
        cam /= (cam.max() + 1e-8)

        # Smooth, artifact-free resize
        cam = cam.unsqueeze(0).unsqueeze(0)
        cam = F.interpolate(cam, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
        return cam.squeeze().detach().cpu().numpy()

    def __del__(self):
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass


# ============================================================
# GradCAM Lightning Callback
# ============================================================
class GradCAMCallback(Callback):
    def __init__(
        self,
        target_layer: str,
        class_names: List[str],
        num_samples: int = 16,
        log_every_n_epochs: int = 1,
        alpha: float = 0.35,
        denormalize_params: Optional[Dict[str, Any]] = None,
        prefer_highres: bool = False,
        log_val: bool = True,
        log_test: bool = False,
    ):
        super().__init__()
        self.target_layer = target_layer
        self.class_names = class_names
        self.num_samples = num_samples
        self.log_every_n_epochs = log_every_n_epochs
        self.alpha = alpha
        self.gradcam = None
        self.prefer_highres = prefer_highres
        self.log_val = log_val
        self.log_test = log_test
        self.denormalize_params = denormalize_params or {"mean": [0.485], "std": [0.229]}
        self._val_logged = False
        self._test_logged = False

    # -------------------------------
    # Validation hooks
    # -------------------------------
    def on_validation_epoch_start(self, trainer, pl_module):
        self._val_logged = False
        if self.log_val and self.gradcam is None:
            self.gradcam = GradCAM(pl_module, self.target_layer)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if not self.log_val or self._val_logged:
            return
        # only process the first validation batch
        self._process_batch(trainer, pl_module, batch, phase="val")
        self._val_logged = True

    # -------------------------------
    # Test hooks
    # -------------------------------
    def on_test_start(self, trainer, pl_module):
        self._test_logged = False
        if self.log_test and self.gradcam is None:
            self.gradcam = GradCAM(pl_module, self.target_layer)

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if not self.log_test or self._test_logged:
            return
        self._process_batch(trainer, pl_module, batch, phase="test")
        self._test_logged = True

    # -------------------------------
    # Core visualization logic
    # -------------------------------
    def _process_batch(self, trainer, pl_module, batch, phase: str):
        """Run GradCAM on first batch and log results."""
        if phase == "val" and trainer.current_epoch % self.log_every_n_epochs != 0:
            return

        images, labels = batch
        total = images.size(0)
        idxs = list(range(total))
        if total > self.num_samples:
            idxs = random.sample(idxs, self.num_samples)

        imgs = []
        for i in idxs:
            img_tensor = images[i].unsqueeze(0).to(pl_module.device)
            preds = pl_module(img_tensor)
            pred_idx = preds.argmax(dim=1).item()
            conf = torch.softmax(preds, dim=1).max().item()

            img_np = self._tensor_to_numpy(images[i].cpu())
            cam = self.gradcam.generate_cam(img_tensor, pred_idx)
            overlay = self._overlay_cam(img_np, cam, pred_idx, labels[i].item(), conf)
            imgs.append(torchvision.transforms.ToTensor()(overlay))

        grid = torchvision.utils.make_grid(imgs, nrow=8)
        grid_img = torchvision.transforms.ToPILImage()(grid)
        grid_np = np.array(grid_img)

        log_key = f"{phase}/gradcam"
        for logger in trainer.loggers:
            if isinstance(logger, WandbLogger):
                logger.experiment.log({
                    log_key: wandb.Image(grid_np),
                    "epoch": getattr(trainer, "current_epoch", 0),
                    "global_step": getattr(trainer, "global_step", 0),
                })

    # -------------------------------
    # Image utilities
    # -------------------------------
    def _tensor_to_numpy(self, t: torch.Tensor) -> np.ndarray:
        t = t.clone()
        mean = torch.tensor(self.denormalize_params["mean"], dtype=t.dtype).view(-1, 1, 1)
        std = torch.tensor(self.denormalize_params["std"], dtype=t.dtype).view(-1, 1, 1)
        t = t * std + mean
        t = torch.clamp(t, 0, 1)

        if t.size(0) == 1:
            img = t.squeeze(0).cpu().numpy()
            img = (img * 255).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = t.permute(1, 2, 0).cpu().numpy()
            img = (img * 255).astype(np.uint8)
        return img

    def _overlay_cam(self, img: np.ndarray, cam: np.ndarray, pred: int, true: int, conf: float) -> np.ndarray:
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        if heatmap.shape[:2] != img.shape[:2]:
            heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

        blended = cv2.addWeighted(img, 1 - self.alpha, heatmap, self.alpha, 0)
        text = f"P:{self.class_names[pred]} ({conf:.2f})  T:{self.class_names[true]}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(text, font, 0.75, 1)
        cv2.rectangle(blended, (5, 5), (10 + tw, 25 + th), (0, 0, 0), -1)
        cv2.putText(blended, text, (8, 25), font, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
        return blended


def find_target_layer(model: nn.Module, prefer_highres: bool = True) -> str:
    conv_layers = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    if not conv_layers:
        raise ValueError("No Conv2d layers found in model.")
    if prefer_highres and len(conv_layers) > 3:
        return conv_layers[-3]
    return conv_layers[-1]


def create_gradcam_callback(
    model: nn.Module,
    num_classes: int,
    class_names: Optional[List[str]] = None,
    target_layer: Optional[str] = None,
    prefer_highres: bool = True,
    **kwargs
) -> GradCAMCallback:
    if class_names is not None:
        if len(class_names) != num_classes:
            raise ValueError("Length of class_names must match num_classes.")
    else:
        class_names = [str(i) for i in range(num_classes)]

    if target_layer is None:
        target_layer = find_target_layer(model, prefer_highres=prefer_highres)
        logger.info(f"[GradCAM] Using target layer: {target_layer}")

    return GradCAMCallback(
        target_layer=target_layer,
        class_names=class_names,
        prefer_highres=prefer_highres,
        **kwargs,
    )
