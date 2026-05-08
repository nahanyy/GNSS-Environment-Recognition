import torch
import torch.nn.functional as F


def distillation_loss(
    logits,
    hard_targets,
    soft_targets=None,
    soft_mask=None,
    alpha=0.2,
    temperature=2.0,
):
    hard_loss = F.cross_entropy(logits, hard_targets)

    if soft_targets is None or soft_mask is None:
        return hard_loss

    valid_mask = soft_mask > 0.5

    if valid_mask.sum().item() == 0:
        return hard_loss

    logits_soft = logits[valid_mask]
    targets_soft = soft_targets[valid_mask]

    targets_soft = torch.clamp(targets_soft, min=1e-8)
    targets_soft = targets_soft / targets_soft.sum(dim=1, keepdim=True)

    log_probs = F.log_softmax(logits_soft / temperature, dim=1)

    soft_loss = F.kl_div(
        log_probs,
        targets_soft,
        reduction="batchmean",
    ) * (temperature ** 2)

    return (1.0 - alpha) * hard_loss + alpha * soft_loss