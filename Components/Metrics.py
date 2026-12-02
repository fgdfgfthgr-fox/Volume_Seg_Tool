import math
import torch

import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import find_objects
from numba import njit, prange


class BinaryMetrics(nn.Module):
    """Binary segmentation loss + hard metrics.

    Loss modes:
        "dice"          soft Dice++ loss
        "focal"         focal BCE loss
        "dice+bce"      soft Dice++ + BCE
        "bce_no_dice"   BCE only (scaled 0.2x, used for unsupervised refinement).
                        All metric outputs are NaN.

    The returned ``intersection`` and ``union`` are hard (thresholded)
    quantities, intended for logging only.
    """

    _VALID_MODES = ("focal", "dice", "dice+bce", "bce_no_dice")

    def __init__(self, loss_mode: str, smooth: float = 1024.0, gamma: float = 2.0):
        # gamma controls the degree of penalisation for FN/FP in DicePlusPlus. Higher values favour low confidence predictions (default 2.0).
        super().__init__()
        if loss_mode not in self._VALID_MODES:
            raise ValueError(
                f"loss_mode must be one of {self._VALID_MODES}, got {loss_mode!r}"
            )
        self.loss_mode = loss_mode
        self.smooth = smooth
        self.gamma = gamma

    def forward(
        self,
        predict: torch.Tensor,
        target: torch.Tensor,
        sparse_label: bool = False,
    ):
        """
        Calculate binary classification metrics and loss based on the provided inputs and targets.

        Args:
            predict (torch.Tensor): The predicted binary classification values (B, 1, D, H, W).
            target (torch.Tensor): The target labels (B, 1, D, H, W).
                When `sparse_label` is True: 0 for unlabeled, 1 for foreground, 2 for background
                When `sparse_label` is False: 0.0 for background, 1.0 for foreground
            sparse_label (bool): A flag indicating whether the target labels are sparse (default is False).
            If true, will force to dice loss.

        Returns:
            loss (torch.Tensor): The calculated loss value based on the chosen loss function.
            intersection (torch.Tensor)
            union (torch.Tensor)
            true_positives (torch.Tensor)
            false_negatives (torch.Tensor)
            true_negatives (torch.Tensor)
            false_positives (torch.Tensor)
        """
        if sparse_label:
            predict, target = self._sparse_to_dense(predict, target)
        else:
            predict = predict.reshape(-1)
            target = target.reshape(-1)

        nan = predict.new_full((), float("nan"))

        if self.loss_mode == "bce_no_dice":
            loss = 0.2 * F.binary_cross_entropy_with_logits(
                predict, target, reduction="mean"
            )
            return loss, nan, nan, nan, nan, nan, nan, nan

        probs = torch.sigmoid(predict)
        hard_pred = probs >= 0.5

        loss = self._compute_loss(predict, probs, target)

        with torch.no_grad():
            intersection, union = self._hard_dice(target, hard_pred)
            tp, fn, tn, fp, ecs = self._hard_metrics(probs, target, hard_pred)

        return loss, intersection, union, tp, fn, tn, fp, ecs

    def _compute_loss(self, logits, probs, target):
        if self.loss_mode == "focal":
            return self._focal_loss(logits, target)
        if self.loss_mode == "dice":
            return self._soft_dice_loss(probs, target)
        # "dice+bce"
        return self._soft_dice_loss(probs, target) + F.binary_cross_entropy_with_logits(
            logits, target, reduction="mean"
        )

    def _focal_loss(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        focal_weight = (1.0 - torch.exp(-bce)) ** 1.333
        return (focal_weight * bce).mean()

    def _soft_dice_loss(self, probs, target):
        tp = torch.dot(target, probs)
        fn = ((target * (1.0 - probs)) ** self.gamma).sum()
        fp = (((1.0 - target) * probs) ** self.gamma).sum()
        dice = (2.0 * tp + self.smooth) / (2.0 * tp + fn + fp + self.smooth)
        return 1.0 - dice

    # Metric helpers
    @staticmethod
    @torch.compiler.disable()
    def _sparse_to_dense(predict, target):
        # Target semantics: 0 = unlabelled, 1 = foreground, 2 = background.
        # Output target: 1 = foreground, 0 = background.
        predict = predict.reshape(-1)
        target = target.reshape(-1)
        valid = target != 0
        predict = predict[valid]
        target = (target[valid] == 1).to(predict.dtype)
        return predict, target

    @torch.compiler.disable()
    def _hard_dice(self, target, hard_pred):
        tp_hard = target[hard_pred].sum()
        intersection = 2.0 * tp_hard
        union = hard_pred.sum().to(target.dtype) + target.sum()
        return intersection.detach(), union.detach()

    @torch.compiler.disable()
    def _hard_metrics(self, probs, target, hard_pred):
        target_sum = target.sum()
        pred_sum = hard_pred.sum().to(target.dtype)
        tp = target[hard_pred].sum()
        fn = target_sum - tp
        fp = pred_sum - tp
        tn = target.numel() - target_sum - pred_sum + tp
        ecs = self._ece(probs, target)
        return tp.detach(), fn.detach(), tn.detach(), fp.detach(), ecs

    @staticmethod
    @torch.compiler.disable()
    def _ece(probs, target, n_bins: int = 10):
        conf = torch.maximum(probs, 1.0 - probs)
        pred = probs >= 0.5
        acc = (pred == target).to(conf.dtype)
        bins = torch.clamp((conf * n_bins).long(), 0, n_bins - 1)

        count = torch.bincount(bins, minlength=n_bins).to(conf.dtype)
        conf_sum = torch.bincount(bins, weights=conf, minlength=n_bins)
        acc_sum = torch.bincount(bins, weights=acc, minlength=n_bins)

        prop = count / count.sum().clamp(min=1)
        return (torch.abs(conf_sum - acc_sum) / count.clamp(min=1) * prop).sum()


@njit(parallel=True, fastmath=True)
def compute_iou_matrix(gt_bboxes, pred_bboxes, gt_volumes, pred_volumes,
                       gt_labels, pred_labels, gt_map, pred_map, iou_matrix):
    """
    Fill iou_matrix with IoU values for all GT-pred pairs whose bounding boxes overlap.
    Non-overlapping pairs get IoU = 0.
    """
    n_gt = gt_bboxes.shape[0]
    n_pred = pred_bboxes.shape[0]

    for i in prange(n_gt):
        for j in range(n_pred):
            # Quick bounding box overlap check
            if (pred_bboxes[j, 3] < gt_bboxes[i, 0] or pred_bboxes[j, 0] > gt_bboxes[i, 3] or
                pred_bboxes[j, 4] < gt_bboxes[i, 1] or pred_bboxes[j, 1] > gt_bboxes[i, 4] or
                pred_bboxes[j, 5] < gt_bboxes[i, 2] or pred_bboxes[j, 2] > gt_bboxes[i, 5]):
                iou_matrix[i, j] = 0.0
                continue

            # Compute intersection over the overlapping region
            z_min = max(gt_bboxes[i, 0], pred_bboxes[j, 0])
            z_max = min(gt_bboxes[i, 3], pred_bboxes[j, 3])
            y_min = max(gt_bboxes[i, 1], pred_bboxes[j, 1])
            y_max = min(gt_bboxes[i, 4], pred_bboxes[j, 4])
            x_min = max(gt_bboxes[i, 2], pred_bboxes[j, 2])
            x_max = min(gt_bboxes[i, 5], pred_bboxes[j, 5])

            intersection = 0
            for z in range(z_min, z_max + 1):
                for y in range(y_min, y_max + 1):
                    for x in range(x_min, x_max + 1):
                        if gt_map[z, y, x] == gt_labels[i] and pred_map[z, y, x] == pred_labels[j]:
                            intersection += 1

            union = gt_volumes[i] + pred_volumes[j] - intersection
            iou_matrix[i, j] = intersection / union if union > 0 else 0.0


def instance_segmentation_metrics(pred_map, gt_map, iou_threshold):
    """
    Simple metrics for evaluating instance segmentation. Based on the following principles:
    An instance in the result is considered as a TP if it overlaps with an instance in the ground truth and if this overlapping,
    which is measured by an IOU metric voxel-wise, is higher than a selected threshold.
    If we have multiple instances for one ground truth object,
    the one with the highest IOU is considered as the TP and all the others are counted as FP.

    Args:
        pred_map (np.ndarray): Predicted segmentation map, shape (D, H, W), integer labels.
        gt_map (np.ndarray): Ground truth map, same shape, integer labels.
        iou_threshold (float): IoU threshold for a prediction to be considered a true positive.

    Returns:
        tuple: (tpr, fpr, fnr, precision, recall) as Python floats.
    """
    assert pred_map.shape == gt_map.shape, "Prediction and ground truth maps size mismatch!"

    # Get unique object labels (0 is background)
    gt_labels = np.unique(gt_map)
    gt_labels = gt_labels[gt_labels != 0]
    pred_labels = np.unique(pred_map)
    pred_labels = pred_labels[pred_labels != 0]

    n_gt = len(gt_labels)
    n_pred = len(pred_labels)

    # If no ground truth objects, all metrics are zero
    if n_gt == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # If no predicted objects, every GT is a false negative
    if n_pred == 0:
        return 0.0, 0.0, 1.0, 0.0, 0.0

    # Get bounding box slices for each object
    gt_slices = find_objects(gt_map)
    pred_slices = find_objects(pred_map)

    # Build arrays: bounding boxes (min/max inclusive), volumes, labels
    gt_bboxes = np.zeros((n_gt, 6), dtype=np.int64)
    gt_volumes = np.zeros(n_gt, dtype=np.int64)
    for idx, label in enumerate(gt_labels):
        sl = gt_slices[label - 1]
        # sl is a tuple of slices (z, y, x)
        gt_bboxes[idx, 0] = sl[0].start  # min depth
        gt_bboxes[idx, 1] = sl[1].start  # min height
        gt_bboxes[idx, 2] = sl[2].start  # min width
        gt_bboxes[idx, 3] = sl[0].stop - 1  # max depth (inclusive)
        gt_bboxes[idx, 4] = sl[1].stop - 1  # max height
        gt_bboxes[idx, 5] = sl[2].stop - 1  # max width
        gt_volumes[idx] = np.sum(gt_map[sl] == label)

    pred_bboxes = np.zeros((n_pred, 6), dtype=np.int64)
    pred_volumes = np.zeros(n_pred, dtype=np.int64)
    for idx, label in enumerate(pred_labels):
        sl = pred_slices[label - 1]
        pred_bboxes[idx, 0] = sl[0].start
        pred_bboxes[idx, 1] = sl[1].start
        pred_bboxes[idx, 2] = sl[2].start
        pred_bboxes[idx, 3] = sl[0].stop - 1
        pred_bboxes[idx, 4] = sl[1].stop - 1
        pred_bboxes[idx, 5] = sl[2].stop - 1
        pred_volumes[idx] = np.sum(pred_map[sl] == label)

    # Compute pairwise IoU matrix (parallelized with Numba)
    iou_matrix = np.zeros((n_gt, n_pred), dtype=np.float64)
    compute_iou_matrix(gt_bboxes, pred_bboxes, gt_volumes, pred_volumes,
                       gt_labels, pred_labels, gt_map, pred_map, iou_matrix)

    # Sequential greedy matching (same logic as original PyTorch version)
    tp = 0
    fp = 0
    matched_pred_to_gt = {}  # pred_idx -> (iou, gt_idx)

    for i in range(n_gt):
        best_iou = 0.0
        best_pred_idx = -1

        for j in range(n_pred):
            iou = iou_matrix[i, j]
            if iou > best_iou:
                best_iou = iou
                best_pred_idx = j

        if best_iou > iou_threshold:
            if best_pred_idx not in matched_pred_to_gt:
                tp += 1
                matched_pred_to_gt[best_pred_idx] = (best_iou, i)
            else:
                fp += 1
                stored_iou, _ = matched_pred_to_gt[best_pred_idx]
                if best_iou > stored_iou:
                    matched_pred_to_gt[best_pred_idx] = (best_iou, i)
        else:
            if best_pred_idx != -1:  # there was at least some positive overlap
                fp += 1

    fn = n_gt - tp

    # Compute final metrics
    tpr = tp / n_gt if n_gt > 0 else 0.0
    fpr = fp / (fp + tp) if (fp + tp) > 0 else 0.0
    fnr = fn / n_gt if n_gt > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return tpr, fpr, fnr, precision, recall
