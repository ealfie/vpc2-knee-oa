import torch
import torch.nn.functional as F


def coral_criterion(logits, targets, num_classes, class_weights=None):
    """
    CORAL loss for ordinal regression with class weighting.

    Args:
        logits: Tensor [B, K-1] - raw model outputs (pre-sigmoid).
        targets: Tensor [B] - integer labels in range [0, K-1].
        num_classes: int - total number of ordinal classes (K).
        class_weights: optional Tensor [K] - per-class weighting,
                       Aapplied uniformly across all thresholds for
                       samples of that class.

    Returns:
        loss: scalar tensor, weighted mean CORAL loss.
        class_probs: Tensor [B, K], normalized class probabilities.
        preds: Tensor [B], predicted class indices (argmax over probs).
    """
    device = logits.device
    num_outputs = num_classes - 1

    # --- Build target matrix [B, K-1] ---
    levels = torch.arange(num_outputs, device=device).unsqueeze(0)
    target_matrix = (targets.unsqueeze(1) > levels).float()

    # --- Compute BCE loss (per element) ---
    bce = F.binary_cross_entropy_with_logits(
        logits, target_matrix, reduction='none'
    )  # [B, K-1]

    # --- Apply per-class weighting ---
    if class_weights is not None:
        sample_weights = class_weights[targets].unsqueeze(1)  # [B, 1]
        bce = bce * sample_weights

    loss = bce.sum(dim=1).mean()

    # --- Convert threshold probs to class probs ---
    prob = torch.sigmoid(logits)  # [B, K-1]
    p_gt = torch.cat([torch.ones_like(prob[:, :1]), prob], dim=1)     # prepend 1 for P(y > -1)
    p_le = torch.cat([prob, torch.zeros_like(prob[:, :1])], dim=1)    # append 0 for P(y > K-1)
    class_probs = p_gt - p_le                                         # [B, K]
    class_probs = class_probs / class_probs.sum(dim=1, keepdim=True).clamp_min(1e-8)

    # --- Predicted class = argmax(probabilities) ---
    preds = class_probs.argmax(dim=1)

    return loss, class_probs, preds
