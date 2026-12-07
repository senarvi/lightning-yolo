from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

import torch
from torch import Tensor


@dataclass(frozen=True)
class DetectionLossContribution:
    """Unnormalized detection loss contribution from one detection head.

    Contributions remain additive across feature levels and auxiliary heads: their sums and normalizers must be
    combined before normalization to preserve the correct weighting.

    Attributes:
        sums: Scaled loss sums shaped ``[components]``.
        normalizers: Normalizers for ``sums``, shaped ``[components]``.
        names: Component names in the same order as ``sums`` and ``normalizers``.

    """

    sums: Tensor
    normalizers: Tensor
    names: tuple[str, ...] = ("overlap", "confidence", "class")

    def scaled(self, scale: float) -> DetectionLossContribution:
        """Scales the loss sums and normalizers by the same factor.

        Args:
            scale: Multiplier applied to this contribution in the global loss average.

        """
        return DetectionLossContribution(sums=self.sums * scale, normalizers=self.normalizers * scale, names=self.names)


@dataclass(frozen=True)
class DetectionLoss:
    """Normalized detection loss components used for optimization and logging.

    Attributes:
        values: Normalized, scaled loss components shaped ``[components]``.
        names: Component names in the same order as ``values``.

    """

    values: Tensor
    names: tuple[str, ...]

    @property
    def total(self) -> Tensor:
        """Returns the sum of the normalized loss components."""
        return self.values.sum()

    @classmethod
    def from_contributions(cls, contributions: Sequence[DetectionLossContribution]) -> DetectionLoss:
        """Combines and normalizes detection-head contributions.

        Args:
            contributions: Contributions with matching component names.

        Returns:
            The normalized detection loss.

        """
        if not contributions:
            raise ValueError("Expected at least one detection loss contribution.")

        names = contributions[0].names
        if any(contribution.names != names for contribution in contributions):
            raise ValueError("Cannot aggregate detection loss contributions with different component names.")

        return cls(
            values=torch.stack([contribution.sums for contribution in contributions]).sum(0)
            / torch.stack([contribution.normalizers for contribution in contributions]).sum(0).clamp_min(1),
            names=names,
        )


@dataclass(frozen=True)
class AnchorPredictions:
    """Batched training predictions and the geometry of the anchors that produced them.

    This is the common input of the matchers that assign targets globally across all feature levels
    (:class:`~lightning_yolo.target_matching.SimOTAMatching` and :class:`~lightning_yolo.target_matching.TALMatching`).
    Every detection head produces it, so that any head can be combined with any global matcher. An anchor is a
    reference point on the feature grid, together with a prior shape in prior-shape heads (YOLOv3 through YOLOv7).
    Heads without prior shapes, such as the YOLOv8 distributional-distance head, use only the grid points as anchors.

    The predictions of one feature level can be concatenated with the predictions of the other levels using
    :meth:`cat`, so that matchers and losses can process all levels at once.

    Attributes:
        preds: Boxes shaped ``[batch_size, N, 4]``, confidences shaped ``[batch_size, N]``, and class logits shaped
            ``[batch_size, N, classes]``. Confidences are logits for prior-shape heads and constant ones for
            distributional-distance heads, which do not predict objectness.
        anchor_points: Centers of the anchor grid cells in image coordinates, shaped ``[N, 2]``.
        strides: Widths and heights of the anchor grid cells in image coordinates, shaped ``[N, 2]``.
        prior_shapes: Prior box widths and heights of the anchors, shaped ``[N, 2]``, or ``None`` if the head
            doesn't use prior shapes.

    """

    preds: PredictionDict
    anchor_points: Tensor
    strides: Tensor
    prior_shapes: Tensor | None

    @classmethod
    def cat(cls, levels: Sequence[AnchorPredictions]) -> AnchorPredictions:
        """Concatenates the predictions of multiple feature levels along the anchor dimension.

        Args:
            levels: Predictions of each feature level.

        Returns:
            Predictions of all anchors, ordered by feature level.

        """
        prior_shapes = [level.prior_shapes for level in levels if level.prior_shapes is not None]
        if prior_shapes and len(prior_shapes) != len(levels):
            raise ValueError("Cannot concatenate feature levels with and without prior shapes.")
        return cls(
            preds={
                "boxes": torch.cat([level.preds["boxes"] for level in levels], dim=1),
                "confidences": torch.cat([level.preds["confidences"] for level in levels], dim=1),
                "class_logits": torch.cat([level.preds["class_logits"] for level in levels], dim=1),
            },
            anchor_points=torch.cat([level.anchor_points for level in levels]),
            strides=torch.cat([level.strides for level in levels]),
            prior_shapes=torch.cat(prior_shapes) if prior_shapes else None,
        )


@dataclass(frozen=True)
class PriorShapeLevelPredictions:
    """Decoded predictions of one prior-shape detection layer (YOLOv3 through YOLOv7 and the Darknet configurations).

    A prior-shape layer serves two kinds of matchers. The global matchers concatenate the ``preds`` of all levels.
    The shape matchers (:class:`~lightning_yolo.target_matching.ShapeMatching`) match each level separately and need to
    know the grid cell and prior shape of each anchor, so ``grid_shape`` is kept for :meth:`as_grid`.

    Attributes:
        preds: Pixel-space boxes, confidence logits, and class logits, together with anchor geometry for matching and
            loss computation.
        grid_shape: Feature grid height, width, and anchors per cell.

    """

    preds: AnchorPredictions
    grid_shape: tuple[int, int, int]

    def as_output(self) -> Tensor:
        """Packs pixel-space boxes and probability scores for output.

        Returns:
            Boxes, confidence probabilities, and class probabilities shaped ``[batch_size, N, classes + 5]``.

        """
        preds = self.preds.preds
        return torch.cat(
            (preds["boxes"], preds["confidences"].sigmoid().unsqueeze(-1), preds["class_logits"].sigmoid()), dim=-1
        )

    def as_grid(self) -> list[PredictionDict]:
        """Returns per-image prediction dictionaries with tensors shaped by grid cell and anchor.

        Returns:
            For each image, boxes shaped ``[height, width, anchors_per_cell, 4]``, confidences shaped
            ``[height, width, anchors_per_cell]``, and class logits shaped
            ``[height, width, anchors_per_cell, classes]``.

        """
        height, width, anchors_per_cell = self.grid_shape
        preds = self.preds.preds
        return [
            {
                "boxes": boxes.view(height, width, anchors_per_cell, 4),
                "confidences": confidences.view(height, width, anchors_per_cell),
                "class_logits": class_logits.view(height, width, anchors_per_cell, -1),
            }
            for boxes, confidences, class_logits in zip(
                preds["boxes"], preds["confidences"], preds["class_logits"], strict=True
            )
        ]


@dataclass(frozen=True)
class DistributionalDistancePredictions:
    """Decoded predictions of the distributional-distance detection head (as in YOLOv8).

    The head predicts the distance from the anchor point to each box edge as a distribution over discrete bins. The
    distribution focal loss needs these logits in addition to the common anchor predictions, which is why this head
    has its own structure.

    Attributes:
        preds: Pixel-space boxes, confidence scores of one, and class logits, together with anchor geometry for matching
            and loss computation.
        dfl_logits: Raw distance-bin logits shaped ``[batch_size, N, 4 * bins]``.

    """

    preds: AnchorPredictions
    dfl_logits: Tensor

    def as_output(self) -> Tensor:
        """Packs pixel-space boxes and probability scores for output.

        Returns:
            Boxes, confidence scores of one, and class probabilities shaped ``[batch_size, N, classes + 5]``.

        """
        preds = self.preds.preds
        return torch.cat((preds["boxes"], preds["confidences"].unsqueeze(-1), preds["class_logits"].sigmoid()), dim=-1)


class PredictionDict(TypedDict):
    """Decoded predictions for a single image or, with a leading batch dimension, for a batch of images.

    This is the common prediction format of all detection heads that the losses and matchers consume.

    Attributes:
        boxes: Predicted boxes shaped ``[..., N, 4]`` in ``xyxy`` coordinates.
        confidences: Confidence logits, or constant ones for distributional-distance heads, shaped ``[..., N]``.
        class_logits: Class logits shaped ``[..., N, classes]``.

    """

    boxes: Tensor
    confidences: Tensor
    class_logits: Tensor


class TargetDict(TypedDict):
    """Ground-truth detection targets for a single image.

    This is the format of the samples produced by the datasets and the transforms, the input of the evaluation metrics,
    and the input of the shape matchers, which match each image separately.

    Attributes:
        boxes: Target boxes shaped ``[N, 4]`` in ``xyxy`` pixel coordinates.
        labels: Class indices shaped ``[N]``, or a boolean class mask shaped ``[N, classes]`` for multi-label
            targets.
        iscrowd: Optional crowd flags shaped ``[N]``. A nonzero value marks a region that evaluation may ignore.
            The field name matches the mean average precision metric.

    """

    boxes: Tensor
    labels: Tensor
    iscrowd: NotRequired[Tensor]


class PackedTargetDict(TypedDict):
    """Targets for a whole batch concatenated into flat tensors.

    This is the batch format of all models. The data module produces it via :func:`collate_packed_batch`. Packing
    avoids Python-level looping over images and removes the need for padding to the largest target count, so it can
    also carry evaluation metadata, such as the crowd flags, which the batched matchers don't need.

    Attributes:
        boxes: Concatenated boxes shaped ``[targets, 4]`` in ``xyxy`` pixel coordinates, where ``targets`` is
            the total number of targets across the batch.
        labels: Concatenated class indices shaped ``[targets]``, or a boolean class mask shaped
            ``[targets, classes]`` for multi-label targets.
        sample_idxs: Image index for each target row, shaped ``[targets]``. Used for scatter-style operations
            over the packed tensors.
        counts: Number of targets per image, one entry per image in the batch. ``len(counts)`` is the batch size.
            Unlike ``sample_idxs``, this encodes images with zero targets and is used to split the packed tensors
            back into per-image lists via ``Tensor.split(counts)``.
        iscrowd: Optional crowd flags shaped ``[targets]``. Packing adds an all-zero field when input samples omit it.

    """

    boxes: Tensor
    labels: Tensor
    sample_idxs: Tensor
    counts: list[int]
    iscrowd: NotRequired[Tensor]


@dataclass(frozen=True)
class PaddedTargets:
    """Training targets of a batch, padded to the same number of targets in every image.

    The global matchers (SimOTA and TAL) create this from the packed targets using :func:`pad_targets`, so that they can
    calculate the costs of all images in one batched tensor operation. The tensors have at least one target column, even
    if the batch has no targets, so that reductions over the targets are always well defined.

    Attributes:
        boxes: Target boxes shaped ``[batch_size, max_targets, 4]`` in `xyxy` pixel coordinates. Padding uses valid
            dummy boxes ``[0, 0, 1, 1]`` so overlap calculations stay finite; only the mask identifies real targets.
        labels: Class indices shaped ``[batch_size, max_targets]``, or boolean class masks shaped
            ``[batch_size, max_targets, classes]``. Padding is zeros.
        mask: Boolean mask shaped ``[batch_size, max_targets]`` that is ``True`` for real targets and ``False`` for
            padding.

    """

    boxes: Tensor
    labels: Tensor
    mask: Tensor

    def select(self, target_idxs: Tensor) -> tuple[Tensor, Tensor]:
        """Selects a target for every prediction.

        Args:
            target_idxs: Index of the target selected for each prediction, shaped ``[batch_size, N]``.

        Returns:
            The selected target boxes shaped ``[batch_size, N, 4]`` and labels shaped ``[batch_size, N]`` or
            ``[batch_size, N, classes]``.

        """
        boxes = self.boxes.gather(1, target_idxs.unsqueeze(-1).expand(-1, -1, 4))
        if self.labels.ndim == 3:
            labels = self.labels.gather(1, target_idxs.unsqueeze(-1).expand(-1, -1, self.labels.shape[-1]))
        else:
            labels = self.labels.gather(1, target_idxs)
        return boxes, labels


# Per-image predictions of one feature level, shaped by grid cell and anchor, for the shape matchers.
type GridPredictions = Sequence[PredictionDict]
type PriorShapes = list[tuple[float, float]]
# How to decode the raw width and height predicted by the model. "exp" can represent arbitrarily large boxes;
# "square_sigmoid" approaches 4 times the prior shape.
type ShapeTransform = Literal["exp", "square_sigmoid"]
type OverlapFunc = Literal["iou", "giou", "diou", "ciou"]
type Batch = tuple[Tensor, PackedTargetDict]
type NetworkOutput = tuple[list[Tensor], list[DetectionLossContribution]]
