import torch
import torch.nn.functional as F


def tta_loss(
    logits,
    llm_soft_targets,
    original_targets,
    temperature=2.0,
    llm_weight=0.5,
):
    llm_soft_targets = torch.clamp(llm_soft_targets, min=1e-8)
    llm_soft_targets = llm_soft_targets / llm_soft_targets.sum(
        dim=1, keepdim=True
    )

    original_targets = torch.clamp(original_targets, min=1e-8)
    original_targets = original_targets / original_targets.sum(
        dim=1, keepdim=True
    )

    log_probs = F.log_softmax(logits / temperature, dim=1)

    loss_llm = F.kl_div(
        log_probs,
        llm_soft_targets,
        reduction="batchmean",
    ) * (temperature ** 2)

    loss_original = F.kl_div(
        log_probs,
        original_targets,
        reduction="batchmean",
    ) * (temperature ** 2)

    return llm_weight * loss_llm + (1.0 - llm_weight) * loss_original


def freeze_for_tta(model, head_only=True):
    if head_only:
        for param in model.parameters():
            param.requires_grad = False

        for param in model.head.parameters():
            param.requires_grad = True
    else:
        for param in model.parameters():
            param.requires_grad = True