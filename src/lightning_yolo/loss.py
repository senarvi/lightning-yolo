from typing import Literal

import torch
from torch import Tensor
from torch.nn.functional import binary_cross_entropy_with_logits, cross_entropy

from .matching_result import DenseMatchingResult, MatchingResult, SparseMatchingResult
from .types import DetectionLossContribution, DistributionalDistancePredictions, OverlapFunc, PredictionDict
from .utils import box_overlap, boxes_to_distance_offsets, validate_class_labels

type _PredKey = Literal["boxes", "confidences", "class_logits"]


def _size_compensation(targets: Tensor, image_size: Tensor) -> Tensor:
    """Calculates the size compensation factor for the overlap loss.

    The overlap losses for each target should be multiplied by the returned weight. The returned value is
    `2 - (unit_width * unit_height)`, which is large for small boxes (the maximum value is 2) and small for large boxes
    (the minimum value is 1).

    Args:
        targets: Target `(x1, y1, x2, y2)` coordinates in a tensor shaped ``[..., 4]``.
        image_size: Image size, which is used to scale the target boxes to unit coordinates.

    Returns:
        The size compensation factor, shaped like ``targets`` without the last dimension.

    """
    unit_wh = (targets[..., 2:] - targets[..., :2]) / image_size
    return 2 - (unit_wh[..., 0] * unit_wh[..., 1])


def _confidence_targets(
    overlap: Tensor, predict_overlap: float, *, dtype: torch.dtype | None = None, weights: Tensor | None = None
) -> Tensor:
    """Interpolates between objectness and overlap for foreground confidence targets.

    Args:
        overlap: Overlaps between predicted and target boxes.
        predict_overlap: Weight of the overlap, from 0.0 for objectness to 1.0 for overlap.
        dtype: Data type of unit-weight targets.
        weights: Optional per-prediction assignment weights.

    Returns:
        Confidence targets with the same shape as ``overlap``.

    """
    # The overlap is a training target for the confidence, so the confidence loss must not propagate gradients to the
    # box predictions. GIoU, DIoU, and CIoU can be negative, but a confidence target has to be in the range [0, 1].
    overlap = overlap.detach().clamp(min=0)
    if weights is not None:
        return weights * (1 - predict_overlap) + weights * predict_overlap * overlap
    targets = torch.ones_like(overlap, dtype=dtype) - predict_overlap
    targets += predict_overlap * overlap
    return targets


def _foreground_confidence_loss(preds: Tensor, overlap: Tensor, predict_overlap: float | None) -> Tensor:
    """Calculates the sum of the confidence losses for foreground anchors and their matched targets.

    If ``predict_overlap`` is ``None``, the target confidence will be 1. If ``predict_overlap`` is 1.0, ``overlap`` will
    be used as the target confidence. Otherwise this parameter defines a balance between these two targets.

    Args:
        preds: A vector of predicted confidences.
        overlap: A vector of overlaps between matched target and predicted bounding boxes.
        predict_overlap: Balance between binary confidence targets and predicting the overlap. 0.0 means that the target
            confidence is 1, and 1.0 means that the target confidence is the overlap.

    Returns:
        The sum of the confidence losses for foreground anchors.

    """
    if predict_overlap is None:
        targets = torch.ones_like(preds)
    else:
        targets = _confidence_targets(overlap, predict_overlap, dtype=preds.dtype)
    return binary_cross_entropy_with_logits(preds, targets, reduction="sum")


def _target_labels_to_probs(targets: Tensor, class_logits: Tensor, label_smoothing: float | None = None) -> Tensor:
    """Converts class indices or class masks to target probabilities shaped like the class logits.

    Class indices and boolean masks produce binary targets when label smoothing is disabled. Smoothing maps zero to
    `label_smoothing / 2` and one to `label_smoothing / 2 + 1 - label_smoothing`, corresponding to two-category label
    smoothing for multi-label classification.

    Args:
        targets: Class indices shaped ``[..., N]`` or class targets shaped ``[..., N, classes]``.
        class_logits: Predicted class logits shaped ``[..., N, classes]``, defining the output shape and dtype.
        label_smoothing: The epsilon parameter (weight) for label smoothing. 0.0 means no smoothing (binary targets),
            and 1.0 means that the target probabilities are always 0.5.

    Returns:
        Target class probabilities shaped ``[..., N, classes]``.

    """
    if targets.ndim == class_logits.ndim - 1:
        if targets.shape != class_logits.shape[:-1]:
            raise ValueError("Class-index targets must have the same leading shape as the class logits.")
        target_probs = class_logits.new_zeros(class_logits.shape)
        indices = validate_class_labels(targets, class_logits)
        targets = target_probs.scatter_(-1, indices.unsqueeze(-1), 1.0)
    else:
        targets = validate_class_labels(targets, class_logits)
        if targets.shape != class_logits.shape:
            raise ValueError("Class targets must have the same shape as the class logits.")
        targets = targets.to(dtype=class_logits.dtype)
    if label_smoothing is not None:
        targets = (label_smoothing / 2) + targets * (1.0 - label_smoothing)
    return targets


def dfl_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Calculates distribution focal loss for point-to-box distances.

    Half-precision targets are promoted to float32 so the upper clipping bound stays below the final bin and
    interpolation weights retain their precision under autocast.

    Args:
        logits: Raw distance-bin logits shaped ``[..., 4, B]``, where ``B`` is the number of distance bins.
        targets: Fractional distance targets shaped ``[..., 4]``.

    Returns:
        One loss value per foreground point, shaped like ``targets`` without the final side dimension.

    """
    if logits.ndim < 2:
        raise ValueError("DFL logits must have at least side and bin dimensions.")
    if logits.shape[-2] != 4:
        raise ValueError(f"DFL logits must have four box sides, got shape {tuple(logits.shape)}.")
    if targets.shape != logits.shape[:-1]:
        raise ValueError(f"DFL targets must have shape {tuple(logits.shape[:-1])}, got {tuple(targets.shape)}.")

    num_bins = logits.shape[-1]
    if num_bins < 2:
        raise ValueError("DFL loss requires at least two distance bins.")

    clipped_targets: Tensor = targets.float() if targets.dtype in (torch.float16, torch.bfloat16) else targets
    clipped_targets = clipped_targets.clamp(0, num_bins - 1 - 0.01)
    left_bins = clipped_targets.floor().to(torch.int64)
    right_bins = left_bins + 1
    right_weights = clipped_targets - left_bins.to(clipped_targets.dtype)
    left_weights = 1.0 - right_weights

    flat_logits = logits.reshape(-1, num_bins)
    flat_left = left_bins.reshape(-1)
    flat_right = right_bins.reshape(-1)
    left_loss = cross_entropy(flat_logits, flat_left, reduction="none").view_as(targets)
    right_loss = cross_entropy(flat_logits, flat_right, reduction="none").view_as(targets)
    return (left_loss * left_weights + right_loss * right_weights).mean(-1)


class YOLOLoss:
    """A class for calculating the YOLO losses from predictions and targets.

    If label smoothing is enabled, the target class probabilities will be ``(label_smoothing / 2)`` or
    ``(label_smoothing / 2) + (1.0 - label_smoothing)``, instead of 0 or 1. That corresponds to label smoothing with two
    categories, since the YOLO model does multi-label classification.

    Args:
        overlap_func: The overlap measure that is used for calculating the overlap loss: "iou", "giou", "diou", or
            "ciou" (default).
        predict_overlap: Balance between binary confidence targets and predicting the overlap. 0.0 means that the target
            confidence is 1 if there's an object, and 1.0 means that the target confidence is the overlap.
        label_smoothing: The epsilon parameter (weight) for class label smoothing. 0.0 means no smoothing (binary
            targets), and 1.0 means that the target probabilities are always 0.5.
        overlap_multiplier: Overlap loss will be scaled by this value.
        confidence_multiplier: Confidence loss will be scaled by this value.
        class_multiplier: Classification loss will be scaled by this value.

    """

    def __init__(
        self,
        overlap_func: OverlapFunc = "ciou",
        predict_overlap: float | None = None,
        label_smoothing: float | None = None,
        overlap_multiplier: float = 5.0,
        confidence_multiplier: float = 1.0,
        class_multiplier: float = 1.0,
    ) -> None:
        self.overlap_func = overlap_func
        self.predict_overlap = predict_overlap
        self.label_smoothing = label_smoothing
        self.overlap_multiplier = overlap_multiplier
        self.confidence_multiplier = confidence_multiplier
        self.class_multiplier = class_multiplier

    def __call__(
        self, preds: PredictionDict, matching: MatchingResult, image_size: Tensor
    ) -> DetectionLossContribution:
        """Computes summed training losses from the predictions assigned by ``matching``.

        Args:
            preds: Predicted boxes shaped ``[batch_size, N, 4]``, confidences shaped ``[batch_size, N]``, and class
                logits shaped ``[batch_size, N, classes]``.
            matching: The target assignments produced by a matcher.
            image_size: Width and height used for box-size weighting.

        Returns:
            The overlap, confidence, and classification loss sums with their normalizers.

        """
        if isinstance(matching, DenseMatchingResult):
            overlap_loss, confidence_loss, class_loss = self._dense_sums(matching, preds, image_size)
        elif isinstance(matching, SparseMatchingResult):
            overlap_loss, confidence_loss, class_loss = self._sparse_sums(matching, preds, image_size)
        else:
            raise TypeError(f"Unsupported matching result type: {type(matching)!r}")
        loss_sums = torch.stack((
            overlap_loss * self.overlap_multiplier,
            confidence_loss * self.confidence_multiplier,
            class_loss * self.class_multiplier,
        ))
        normalizers = matching.assignment_weight_sum.expand_as(loss_sums).to(loss_sums.dtype)
        return DetectionLossContribution(sums=loss_sums, normalizers=normalizers)

    def _dense_sums(
        self, matching: DenseMatchingResult, preds: PredictionDict, image_size: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Calculates loss sums from dense batched target assignments.

        The losses are calculated for every prediction and masked, instead of selecting the foreground predictions,
        because boolean indexing would synchronize with the host.

        Args:
            matching: Fixed-shape batched target assignments.
            preds: Batched predictions of every anchor.
            image_size: Width and height used for box-size weighting.

        Returns:
            Unscaled loss sums for overlap, confidence, and classification.

        """
        foreground = matching.foreground
        background = matching.background
        assignment_weights = matching.assignment_weights.to(preds["boxes"].dtype)

        # Background predictions do not need an overlap. Use valid dummy geometry on both sides so even a decoded
        # zero-area box cannot produce NaN gradients before its loss is masked out.
        dummy_boxes = preds["boxes"].new_tensor([0.0, 0.0, 1.0, 1.0])
        target_boxes = torch.where(foreground.unsqueeze(-1), matching.target_boxes, dummy_boxes)
        prediction_boxes = torch.where(foreground.unsqueeze(-1), preds["boxes"], dummy_boxes)
        overlap = box_overlap(prediction_boxes, target_boxes, self.overlap_func)
        overlap = torch.where(foreground, overlap, 0.0)
        weights = _size_compensation(target_boxes, image_size) * assignment_weights
        overlap_loss = ((1.0 - overlap) * weights).sum()

        confidence_targets = assignment_weights
        if self.predict_overlap is not None:
            confidence_targets = _confidence_targets(overlap, self.predict_overlap, weights=assignment_weights)
        confidence_values = binary_cross_entropy_with_logits(preds["confidences"], confidence_targets, reduction="none")
        background_values = binary_cross_entropy_with_logits(
            preds["confidences"], torch.zeros_like(preds["confidences"]), reduction="none"
        )
        confidence_loss = torch.where(foreground, confidence_values, 0.0).sum()
        confidence_loss = confidence_loss + torch.where(background, background_values, 0.0).sum()

        target_probs = _target_labels_to_probs(matching.target_labels, preds["class_logits"], self.label_smoothing)
        class_targets = torch.where(foreground.unsqueeze(-1), target_probs * assignment_weights.unsqueeze(-1), 0.0)
        class_values = binary_cross_entropy_with_logits(preds["class_logits"], class_targets, reduction="none")
        class_loss = torch.where(foreground.unsqueeze(-1), class_values, 0.0).sum()

        return overlap_loss, confidence_loss, class_loss

    def _sparse_sums(
        self, matching: SparseMatchingResult, preds: PredictionDict, image_size: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Calculates loss sums from per-image sparse target assignments.

        Args:
            matching: Per-image foreground assignments and background masks.
            preds: Batched predictions of every anchor.
            image_size: Width and height used for box-size weighting.

        Returns:
            Unscaled loss sums for overlap, confidence, and classification.

        """

        def gather(selectors: list[Tensor], keys: tuple[_PredKey, ...]) -> dict[str, Tensor]:
            """Gathers the selected predictions of every image.

            Args:
                selectors: Per-image masks or indices.
                keys: Prediction fields to gather.

            Returns:
                Concatenated tensors for the requested fields.

            """
            return {
                key: torch.cat([
                    image_preds[selector] for image_preds, selector in zip(preds[key], selectors, strict=True)
                ])
                for key in keys
            }

        foreground = gather([image.foreground for image in matching.images], ("boxes", "confidences", "class_logits"))
        background = gather([image.background for image in matching.images], ("confidences",))
        target_boxes = torch.cat([image.target_boxes for image in matching.images])
        target_labels = torch.cat([image.target_labels for image in matching.images])

        overlap = box_overlap(foreground["boxes"], target_boxes, self.overlap_func)
        overlap_loss = ((1.0 - overlap) * _size_compensation(target_boxes, image_size)).sum()

        confidence_loss = _foreground_confidence_loss(foreground["confidences"], overlap, self.predict_overlap)
        confidence_loss = confidence_loss + binary_cross_entropy_with_logits(
            background["confidences"], torch.zeros_like(background["confidences"]), reduction="sum"
        )

        target_probs = _target_labels_to_probs(target_labels, foreground["class_logits"], self.label_smoothing)
        class_loss = binary_cross_entropy_with_logits(foreground["class_logits"], target_probs, reduction="sum")

        return overlap_loss, confidence_loss, class_loss


class DistributionalDistanceLoss:
    """Criterion for distributional-distance heads without a confidence output.

    Args:
        overlap_func: The overlap measure that is used for calculating the overlap loss: "iou", "giou", "diou", or
            "ciou" (default).
        label_smoothing: The epsilon parameter for foreground class target smoothing. 0.0 means no smoothing, and 1.0
            means foreground target probabilities are always 0.5 before assignment weighting.
        overlap_multiplier: Gain applied to the foreground box-overlap loss.
        class_multiplier: Gain applied to the all-points binary classification loss.
        dfl_multiplier: Gain applied to the foreground distribution focal loss.
        num_dfl_bins: Number of discrete distance bins predicted for each box side.

    """

    def __init__(
        self,
        overlap_func: OverlapFunc = "ciou",
        label_smoothing: float | None = None,
        overlap_multiplier: float = 7.5,
        class_multiplier: float = 0.5,
        dfl_multiplier: float = 1.5,
        num_dfl_bins: int = 16,
    ) -> None:
        if overlap_multiplier < 0 or class_multiplier < 0 or dfl_multiplier < 0:
            raise ValueError("Loss multipliers must be nonnegative.")
        if num_dfl_bins < 2:
            raise ValueError("DFL loss requires at least two distance bins.")

        self.overlap_func = overlap_func
        self.overlap_multiplier = overlap_multiplier
        self.class_multiplier = class_multiplier
        self.dfl_multiplier = dfl_multiplier
        self.num_dfl_bins = num_dfl_bins
        self.label_smoothing = label_smoothing

    def __call__(
        self, preds: DistributionalDistancePredictions, matching: DenseMatchingResult
    ) -> DetectionLossContribution:
        """Computes overlap, classification, and DFL losses for one detection head.

        Args:
            preds: Predictions of the distributional-distance head, including the raw distance-bin logits.
            matching: Dense target assignments produced from ``preds``.

        Returns:
            Scaled loss sums, normalizers, and names ordered as ``(overlap, class, dfl)``.

        """
        anchor_preds = preds.preds
        class_logits = anchor_preds.preds["class_logits"]
        pred_boxes = anchor_preds.preds["boxes"]
        batch_size = class_logits.shape[0]
        target_scores = _target_labels_to_probs(matching.target_labels, class_logits, self.label_smoothing)
        assignment_weights = matching.assignment_weights.to(target_scores.dtype)
        target_scores = target_scores * assignment_weights.unsqueeze(-1)
        target_scores = target_scores * matching.foreground.unsqueeze(-1)

        normalizer = target_scores.sum().clamp_min(1.0)
        classification_loss = binary_cross_entropy_with_logits(class_logits, target_scores, reduction="sum")

        foreground = matching.foreground
        if foreground.any():
            score_weights = target_scores.sum(-1)[foreground]
            target_boxes = matching.target_boxes[foreground]
            overlap_loss = (
                (1.0 - box_overlap(pred_boxes[foreground], target_boxes, self.overlap_func)) * score_weights
            ).sum()

            # The distance targets are in grid cell units.
            strides = anchor_preds.strides.expand(batch_size, -1, -1)[foreground]
            anchor_points = anchor_preds.anchor_points.expand(batch_size, -1, -1)[foreground]
            distance_targets = boxes_to_distance_offsets(
                target_boxes / strides.repeat(1, 2), anchor_points / strides, self.num_dfl_bins
            )
            foreground_logits = preds.dfl_logits[foreground].reshape(-1, 4, self.num_dfl_bins)
            dfl_loss_sum = (dfl_loss(foreground_logits, distance_targets) * score_weights).sum()
        else:
            overlap_loss = pred_boxes.sum() * 0.0
            dfl_loss_sum = preds.dfl_logits.sum() * 0.0

        loss_sums = torch.stack((
            overlap_loss * self.overlap_multiplier,
            classification_loss * self.class_multiplier,
            dfl_loss_sum * self.dfl_multiplier,
        ))
        return DetectionLossContribution(
            sums=loss_sums, normalizers=normalizer.expand_as(loss_sums), names=("overlap", "class", "dfl")
        )
