import torch


def matching_loss(probabilities, gt_idx, is_occluded, label_smoothing=0.1):
    """
    Args:
        probabilities: (K + 1,) output of TargetMatcher
        gt_idx: matched index within the filtered candidate set, or -1 if filtered out
        is_occluded: whether the target is absent in image 2
    Returns:
        loss, status string
    """
    if probabilities is None:
        return torch.tensor(0.0, requires_grad=True), "empty"

    k_plus_one = int(probabilities.numel())
    dustbin_idx = k_plus_one - 1

    if gt_idx == -1 and not is_occluded:
        return probabilities.new_tensor(0.0, requires_grad=True), "filtered"

    target_idx = dustbin_idx if is_occluded else int(gt_idx)
    log_probs = torch.log(probabilities.clamp_min(1e-8))

    if label_smoothing > 0:
        smooth = label_smoothing / max(k_plus_one - 1, 1)
        target = torch.full_like(probabilities, smooth)
        target[target_idx] = 1.0 - label_smoothing
        loss = -(target * log_probs).sum()
    else:
        loss = -log_probs[target_idx]

    return loss, "occluded" if is_occluded else "match"


def compute_gt_idx_in_filtered(gt_mask, filtered_masks, iou_threshold=0.5):
    best_iou = 0.0
    best_idx = -1

    gt_bool = gt_mask.bool()
    for idx, mask in enumerate(filtered_masks):
        mask_bool = mask.bool()
        intersection = (gt_bool & mask_bool).sum().float()
        union = (gt_bool | mask_bool).sum().float()
        iou = float((intersection / union.clamp_min(1e-6)).item())
        if iou > best_iou:
            best_iou = iou
            best_idx = idx

    if best_iou < iou_threshold:
        return -1
    return best_idx
