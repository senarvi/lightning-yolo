from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn.functional import softplus
from torchvision.ops import box_convert

from .batching import pad_targets, split_targets
from .matching_result import DenseMatchingResult, ImageMatch, SparseMatchingResult
from .types import (
    AnchorPredictions,
    GridPredictions,
    OverlapFunc,
    PackedTargetDict,
    PredictionDict,
    PriorShapes,
    TargetDict,
)
from .utils import aligned_iou, box_overlap, box_size_ratio, class_scores_of_targets, iou_below, is_inside_box


class ShapeMatching(ABC):
    """Selects which anchors are used to predict each target, by comparing the shape of the target box to a set of prior
    shapes.

    Most YOLO variants match targets to anchors based on prior shapes that are assigned to the anchors in the model
    configuration. The subclasses of ``ShapeMatching`` implement matching rules that compare the width and height of
    the targets to each prior shape (regardless of the location where the target is). When the model includes multiple
    detection layers, different shapes are defined for each layer. Usually there are three detection layers and three
    prior shapes per layer.

    The assignment weight sum returned by these hard-assignment matchers is the number of selected foreground anchors.
    It is used as the confidence loss normalizer.

    Args:
        prior_shapes: Prior box dimensions for all detection layers.
        prior_shape_idxs: Indices of the prior shapes used by this layer.
        ignore_bg_threshold: An unmatched prediction whose box has IoU greater than this threshold with any target is
            ignored when calculating the confidence loss.

    """

    def __init__(
        self, prior_shapes: PriorShapes, prior_shape_idxs: Sequence[int], ignore_bg_threshold: float = 0.7
    ) -> None:
        self._prior_shapes = tuple(prior_shapes)
        self._level_prior_shapes = tuple(prior_shapes[idx] for idx in prior_shape_idxs)
        self._prior_shape_map = tuple(
            prior_shape_idxs.index(idx) if idx in prior_shape_idxs else -1 for idx in range(len(prior_shapes))
        )
        self.ignore_bg_threshold = ignore_bg_threshold
        self._prior_shape_tensor_cache: dict[tuple[torch.dtype, torch.device], tuple[Tensor, Tensor, Tensor]] = {}

    def _prior_shape_tensors(self, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        """Returns the global and per-level prior shapes and their index map on a device.

        The tensors are cached per data type and device to avoid host-to-device transfers on each training step.

        Args:
            dtype: Data type of the prior shapes.
            device: Device on which to create the tensors.

        Returns:
            All prior shapes, the shapes used by this level, and the global-to-level prior-shape index map.

        """
        key = (dtype, device)
        if key not in self._prior_shape_tensor_cache:
            # Tensors created under inference mode cannot be used in autograd. If validation calls this first, the
            # cached tensors would break the following training steps.
            with torch.inference_mode(False):
                self._prior_shape_tensor_cache[key] = (
                    torch.tensor(self._prior_shapes, dtype=dtype, device=device),
                    torch.tensor(self._level_prior_shapes, dtype=dtype, device=device),
                    torch.tensor(self._prior_shape_map, dtype=torch.int64, device=device),
                )
        return self._prior_shape_tensor_cache[key]

    def __call__(
        self,
        preds: GridPredictions,
        targets: PackedTargetDict,
        image_size: Tensor,
    ) -> SparseMatchingResult:
        """For each target, selects predictions from the same grid cell, where the center of the target box is.

        Typically there are three predictions per grid cell. Subclasses implement ``match()``, which selects the
        predictions within the grid cell.

        Args:
            preds: Predictions for each image.
            targets: Training targets for each image.
            image_size: Input image width and height.
        Returns:
            Per-image foreground assignments for the whole batch.

        """
        image_targets = split_targets(targets)
        images = [
            self._match_image(image_preds, image_targets, image_size)
            for image_preds, image_targets in zip(preds, image_targets, strict=True)
        ]
        return SparseMatchingResult(images)

    def _match_image(self, preds: PredictionDict, targets: TargetDict, image_size: Tensor) -> ImageMatch:
        """Selects the predictions of one image, from the grid cells where the target centers are.

        Args:
            preds: Predictions of one image, shaped by grid cell and anchor, e.g. boxes shaped
                ``[height, width, anchors_per_cell, 4]``.
            targets: Training targets of the image.
            image_size: Input image width and height.

        Returns:
            Sparse assignments for the image, with the anchors indexed in the flattened grid order.

        """
        height, width, anchors_per_cell = preds["boxes"].shape[:3]
        # This multiplier scales image coordinates to feature map coordinates.
        grid_size = torch.tensor([width, height], device=preds["boxes"].device)
        image_to_grid = torch.true_divide(grid_size, image_size)

        # Bounding box center coordinates are converted to the feature map dimensions so that the whole number tells the
        # cell index and the fractional part tells the location inside the cell.
        xywh = box_convert(targets["boxes"], in_fmt="xyxy", out_fmt="cxcywh")
        grid_xy = xywh[:, :2] * image_to_grid
        cell_i = grid_xy[:, 0].to(torch.int64).clamp(0, width - 1)
        cell_j = grid_xy[:, 1].to(torch.int64).clamp(0, height - 1)

        target_idxs, prior_idxs = self.match(xywh[:, 2:])
        cell_i = cell_i[target_idxs]
        cell_j = cell_j[target_idxs]

        # Background mask is used to select anchors that are not responsible for predicting any object, for
        # calculating the part of the confidence loss with zero as the target confidence. It is set to False, if a
        # predicted box overlaps any target significantly, or if a prediction is matched to a target.
        background_mask = iou_below(preds["boxes"], targets["boxes"], self.ignore_bg_threshold)
        background_mask[cell_j, cell_i, prior_idxs] = False

        # Flatten the grid selectors into anchor indices, ordered to match the selected targets.
        foreground = (cell_j * width + cell_i) * anchors_per_cell + prior_idxs

        return ImageMatch(
            foreground=foreground,
            background=background_mask.reshape(-1),
            target_boxes=targets["boxes"][target_idxs],
            target_labels=targets["labels"][target_idxs],
        )

    @abstractmethod
    def match(self, target_shapes: Tensor) -> tuple[Tensor, Tensor]:
        """Selects prior shapes for each target.

        Args:
            target_shapes: Target widths and heights shaped ``[num_targets, 2]``.

        Returns:
            Indices of matched targets and the corresponding prior-shape indices within this detection layer, both
            shaped ``[num_matches]``.

        """
        pass


class HighestIoUMatching(ShapeMatching):
    """For each target, select the prior shape that gives the highest IoU.

    This is the original YOLO matching rule.

    Args:
        prior_shapes: A list of all the prior box dimensions. The list should contain (width, height) tuples in the
            network input resolution.
        prior_shape_idxs: List of indices to ``prior_shapes`` that is used to select the (usually 3) prior shapes that
            this layer uses.
        ignore_bg_threshold: An unmatched prediction whose box has IoU greater than this threshold with any target is
            ignored when calculating the confidence loss.

    """

    def match(self, target_shapes: Tensor) -> tuple[Tensor, Tensor]:
        """Selects the best prior shape for each target when it belongs to this layer.

        Args:
            target_shapes: Target widths and heights shaped ``[num_targets, 2]``.

        Returns:
            Indices of matched targets and their prior shapes within this layer.

        """
        prior_shapes, _, prior_shape_map = self._prior_shape_tensors(target_shapes.dtype, target_shapes.device)
        ious = aligned_iou(target_shapes, prior_shapes)
        best_prior_idxs = prior_shape_map[ious.max(1).indices]
        target_idxs = (best_prior_idxs >= 0).nonzero(as_tuple=True)[0]
        return target_idxs, best_prior_idxs[target_idxs]


class IoUThresholdMatching(ShapeMatching):
    """For each target, select all prior shapes that give a high enough IoU.

    Args:
        prior_shapes: A list of all the prior box dimensions. The list should contain (width, height) tuples in the
            network input resolution.
        prior_shape_idxs: List of indices to ``prior_shapes`` that is used to select the (usually 3) prior shapes that
            this layer uses.
        threshold: IoU threshold for matching.
        ignore_bg_threshold: An unmatched prediction whose box has IoU greater than this threshold with any target is
            ignored when calculating the confidence loss.

    """

    def __init__(
        self,
        prior_shapes: PriorShapes,
        prior_shape_idxs: Sequence[int],
        threshold: float,
        ignore_bg_threshold: float = 0.7,
    ) -> None:
        super().__init__(prior_shapes, prior_shape_idxs, ignore_bg_threshold)
        self.threshold = threshold

    def match(self, target_shapes: Tensor) -> tuple[Tensor, Tensor]:
        """Selects prior shapes whose IoU with a target exceeds the threshold.

        Args:
            target_shapes: Target widths and heights shaped ``[num_targets, 2]``.

        Returns:
            Indices of matched targets and their prior shapes within this layer.

        """
        _, prior_shapes, _ = self._prior_shape_tensors(target_shapes.dtype, target_shapes.device)
        ious = aligned_iou(target_shapes, prior_shapes)
        target_idxs, prior_idxs = (ious > self.threshold).nonzero(as_tuple=True)
        return target_idxs, prior_idxs


class SizeRatioMatching(ShapeMatching):
    """For each target, select those prior shapes, whose width and height relative to the target is below given ratio.

    The rule, originally used by Ultralytics YOLOv5, compares target dimensions with prior-shape dimensions and assigns
    anchors when every width and height ratio in either direction is below the configured threshold.

    Args:
        prior_shapes: A list of all the prior box dimensions. The list should contain (width, height) tuples in the
            network input resolution.
        prior_shape_idxs: List of indices to ``prior_shapes`` that is used to select the (usually 3) prior shapes that
            this layer uses.
        threshold: Size ratio threshold for matching.
        ignore_bg_threshold: An unmatched prediction whose box has IoU greater than this threshold with any target is
            ignored when calculating the confidence loss.

    """

    def __init__(
        self,
        prior_shapes: PriorShapes,
        prior_shape_idxs: Sequence[int],
        threshold: float,
        ignore_bg_threshold: float = 0.7,
    ) -> None:
        super().__init__(prior_shapes, prior_shape_idxs, ignore_bg_threshold)
        self.threshold = threshold

    def match(self, target_shapes: Tensor) -> tuple[Tensor, Tensor]:
        """Selects prior shapes whose size ratio with a target is below the threshold.

        Args:
            target_shapes: Target widths and heights shaped ``[num_targets, 2]``.

        Returns:
            Indices of matched targets and their prior shapes within this layer.

        """
        _, prior_shapes, _ = self._prior_shape_tensors(target_shapes.dtype, target_shapes.device)
        target_idxs, prior_idxs = (box_size_ratio(target_shapes[:, None], prior_shapes[None]) < self.threshold).nonzero(
            as_tuple=True
        )
        return target_idxs, prior_idxs


def _sim_ota_costs(preds: PredictionDict, targets: TargetDict) -> tuple[Tensor, Tensor]:
    """Calculates the SimOTA assignment costs.

    For each class `c`, let `s_c = sqrt(sigmoid(confidence_logit) * sigmoid(class_logit_c))` and let `y_c` be the target
    value (one-hot for an index label). The cost of a pair is
    `sum_c[-y_c * log(s_c) - (1 - y_c) * log(1 - s_c)] - 3 * log(IoU + 1e-8)`.

    Args:
        preds: Boxes, confidence logits, and class logits shaped ``[batch_size, N, 4]``, ``[batch_size, N]``, and
            ``[batch_size, N, classes]``.
        targets: Target boxes shaped ``[batch_size, M, 4]`` and class labels shaped ``[batch_size, M]`` (or class-target
            vectors shaped ``[batch_size, M, classes]``).

    Returns:
        Assignment costs and IoUs, each shaped ``[batch_size, N, M]``.

    """
    # Matching is discrete, so keep its costs in float32; float16 rounding can change assignment decisions.
    with torch.autocast(device_type=preds["boxes"].device.type, enabled=False):
        ious = box_overlap(preds["boxes"].unsqueeze(-2), targets["boxes"].unsqueeze(-3), "iou")
        confidences = preds["confidences"].float().sigmoid().unsqueeze(-1)
        scores = (confidences * preds["class_logits"].float().sigmoid()).sqrt()
        # With z = logit(s), BCE(s, y) = softplus(z) - y * z. Sum the first term once per prediction and subtract the
        # target-weighted logits, avoiding a [batch_size, N, M, classes] tensor. The logit is infinite at score 0 or 1,
        # so the scores are clamped.
        score_logits = torch.logit(scores, eps=1e-7)
        class_costs = softplus(score_logits).sum(-1, keepdim=True) - class_scores_of_targets(
            score_logits, targets["labels"]
        )
        # A zero IoU would make the logarithmic box cost undefined.
        costs = class_costs - 3.0 * torch.log(ious + 1e-8)
    return costs, ious


def _sim_ota_match(costs: Tensor, ious: Tensor, dynamic_k_topk: int) -> tuple[Tensor, Tensor]:
    """Implements the SimOTA matching rule.

    The number of units supplied by each supplier (training target) needs to be decided in the Optimal Transport
    problem. "Dynamic k Estimation" uses the sum of the ``dynamic_k_topk`` highest IoUs (cast to int) between the target
    and predicted boxes.

    Prediction-target pairs that must not be matched (for example predictions that are not candidates for any target
    and padding targets) are marked by an infinite cost.

    Args:
        costs: A ``[batch_size, N, max_targets]`` tensor of assignment costs.
        ious: A ``[batch_size, N, max_targets]`` tensor of IoUs between the predicted and target boxes.
        dynamic_k_topk: Number of highest IoUs that are summed to estimate k for each target.

    Returns:
        A ``[batch_size, N]`` mask of matched predictions and a ``[batch_size, N]`` tensor that contains the index of
        the target selected for each prediction. The target index is meaningful only for matched predictions.

    """
    num_preds = costs.shape[1]
    max_k = min(dynamic_k_topk, num_preds)
    allowed = costs.isfinite()

    # For each target, k is the sum of the highest IoUs. If there are fewer than ``dynamic_k_topk`` allowed predictions,
    # the IoUs of the other predictions are replaced by zeros.
    top_ious = ious.masked_fill(~allowed, -torch.inf).topk(max_k, dim=1).values
    ks = top_ious.nan_to_num(neginf=0.0).sum(1).int().clip(min=1, max=max_k)
    ks = torch.where(allowed.any(1), ks, 0)

    # For each target, select k predictions with the lowest cost.
    best_preds = costs.topk(max_k, dim=1, largest=False).indices
    selected_ranks = torch.arange(max_k, device=costs.device)[None, :, None] < ks[:, None, :]
    matching_matrix = torch.zeros_like(costs, dtype=torch.bool).scatter_(1, best_preds, selected_ranks)

    # If there's more than one match for some prediction, match it with the best target. Now we consider all targets,
    # regardless of whether they were originally matched with the prediction or not.
    num_matches = matching_matrix.sum(2)
    foreground = num_matches > 0
    target_idxs = torch.where(num_matches > 1, costs.argmin(2), matching_matrix.int().argmax(2))
    return foreground, target_idxs


def _tal_match(
    align_metric: Tensor, overlaps: Tensor, inside_selector: Tensor, target_mask: Tensor, topk: int, eps: float = 1e-9
) -> tuple[Tensor, Tensor, Tensor]:
    """Implements the TAL matching rule.

    For each target, this method considers only anchors whose center point is inside the target box, ranks them using
    the TAL alignment score, and marks the ``topk`` highest-scoring anchors as matched. If an anchor is selected by
    more than one target, it is assigned to the selecting target with the highest overlap.

    Args:
        align_metric: ``[batch_size, N, max_targets]`` alignment scores.
        overlaps: ``[batch_size, N, max_targets]`` overlap values.
        inside_selector: ``[batch_size, N, max_targets]`` bool — True when an anchor center is inside the target box.
        target_mask: ``[batch_size, max_targets]`` bool — True for real targets, False for padding.
        topk: Maximum number of anchors to select per target.
        eps: Small constant added to the denominator when normalizing the alignment weights.

    Returns:
        foreground ``[batch_size, N]``, target_idxs ``[batch_size, N]`` (meaningful only where foreground is True),
        and assignment_weights ``[batch_size, N]`` used for loss normalization.

    """
    num_preds = align_metric.shape[1]

    # Only the anchors that are inside a real (not padding) target box are candidates for the target. Keep the
    # alignment metrics of the other anchors at zero, then filter the selected top-k indices below.
    candidates = inside_selector & target_mask[:, None, :]
    masked_metric = align_metric.masked_fill(~candidates, 0.0)

    # For each target, select top-k anchors by the alignment metric among the candidates.
    metrics_by_target = masked_metric.permute(0, 2, 1)  # [batch_size, max_targets, N]
    k = min(topk, num_preds)
    _, topk_indices = torch.topk(metrics_by_target, k=k, dim=2)  # [batch_size, max_targets, k]

    # This gather is what makes zeroing (rather than setting to -1) the masked metrics above safe: top-k may pick
    # non-candidate anchors when a target has fewer than k candidates (or the target is padding), so re-check the
    # candidates here and drop those selections before they enter the matching matrix.
    selected_candidates = torch.gather(candidates.permute(0, 2, 1), 2, topk_indices)

    # Scatter topk selections back into the [batch_size, N, max_targets] matching matrix.
    # topk_indices: [batch_size, max_targets, k] → transpose to [batch_size, k, max_targets] for scatter on dim 1.
    selected_idxs = topk_indices.permute(0, 2, 1)  # [batch_size, k, max_targets]
    selected_candidates = selected_candidates.permute(0, 2, 1)  # [batch_size, k, max_targets]
    matching_matrix = torch.zeros_like(align_metric, dtype=torch.bool)
    matching_matrix.scatter_(1, selected_idxs, selected_candidates)

    # If there is more than one match for some prediction, keep only the best target based on overlap.
    conflicting = matching_matrix.sum(dim=2) > 1  # [batch_size, N]
    best_targets = overlaps.masked_fill(~matching_matrix, -torch.inf).argmax(dim=2, keepdim=True)
    best_matches = torch.zeros_like(matching_matrix).scatter_(2, best_targets, True)
    matching_matrix = torch.where(conflicting.unsqueeze(-1), best_matches, matching_matrix)

    # For those predictions that were matched, get the index of the target.
    foreground = matching_matrix.any(dim=2)  # [batch_size, N]
    target_idxs = matching_matrix.int().argmax(dim=2)  # [batch_size, N]

    # Normalize each matched alignment score by the best matched alignment score for the same target, then scale it by
    # that target's best matched overlap.
    matched_metric = align_metric * matching_matrix.float()
    best_align = matched_metric.amax(dim=1, keepdim=True)  # [batch_size, 1, max_targets]
    best_overlap = (overlaps * matching_matrix.float()).amax(dim=1, keepdim=True)  # [batch_size, 1, max_targets]
    assignment_weights = (matched_metric * best_overlap / (best_align + eps)).amax(dim=2)  # [batch_size, N]

    return foreground, target_idxs, assignment_weights


class SimOTAMatching:
    """Selects which anchors are used to predict each target using the SimOTA matching rule.

    SimOTA was introduced by YOLOX. It does one global assignment per image over the anchors of every feature level, so
    dynamic-k selection ranks candidates across all levels jointly instead of one level at a time. A detection head
    concatenates the predictions of all levels using :meth:`AnchorPredictions.cat` and calls this matcher once.

    The candidates of a target are the anchors that are close to the target and whose prior shape is similar to the
    target shape. With a head that doesn't use prior shapes, the candidates are selected by location only. YOLOv7 also
    trains an auxiliary head, using a wider candidate area. :meth:`match_with_aux` creates the assignments for both
    heads, calculating the assignment costs only once.

    The assignment weight sum is the number of anchors selected by dynamic-k matching after conflict resolution, with
    one unit per matched foreground anchor.

    The matching cost is class BCE on the geometric mean of the confidence and the class probabilities, plus three
    times the negative log IoU. Candidate anchors are restricted to the configured center region and prior-shape
    filter, as in YOLOv7. Unlike YOLOX, this matcher does not add a geometry penalty to the cost for predictions
    outside a target's center region.

    Args:
        spatial_range: Candidates are restricted to anchors within an `N × N` grid cell area centered at the target,
            where `N` is this value.
        size_range: Candidates are restricted to anchors whose prior-shape dimensions are between `1/N` and `N` times
            the target dimensions, where `N` is this value.
        dynamic_k_topk: The number of anchors matched to a target is estimated by summing this many highest IoUs
            between the target and the predictions.
        ignore_bg_threshold: An unmatched prediction whose box has IoU greater than this threshold with any target is
            ignored when calculating the confidence loss.

    """

    def __init__(
        self,
        spatial_range: float = 5.0,
        size_range: float = 4.0,
        dynamic_k_topk: int = 10,
        ignore_bg_threshold: float = 0.7,
    ) -> None:
        self.spatial_range = spatial_range
        self.size_range = size_range
        self.dynamic_k_topk = dynamic_k_topk
        self.ignore_bg_threshold = ignore_bg_threshold

    def __call__(self, anchor_preds: AnchorPredictions, targets: PackedTargetDict) -> DenseMatchingResult:
        """Assigns targets across all feature levels for every image in the batch.

        Args:
            anchor_preds: Predictions and anchor geometry of all feature levels.
            targets: Packed training targets for the whole batch.

        Returns:
            Dense assignments for the whole batch.

        """
        [result] = self._match(anchor_preds, targets, (self.spatial_range,))
        return result

    def match_with_aux(
        self, anchor_preds: AnchorPredictions, targets: PackedTargetDict
    ) -> tuple[DenseMatchingResult, DenseMatchingResult]:
        """Assigns targets for a lead head and an auxiliary head, using the lead head predictions.

        The candidate area of the auxiliary head is one grid cell wider than the candidate area of the lead head, as in
        YOLOv7.

        Args:
            anchor_preds: Predictions and anchor geometry of all feature levels of the lead head.
            targets: Packed training targets for the whole batch.

        Returns:
            Dense assignments for the lead head and for the auxiliary head.

        """
        lead_result, aux_result = self._match(anchor_preds, targets, (self.spatial_range, self.spatial_range + 1.0))
        return lead_result, aux_result

    # Matching decisions are discrete and only determine which predictions train against which targets; save memory by
    # not retaining an autograd graph.
    @torch.no_grad()
    def _match(
        self, anchor_preds: AnchorPredictions, targets: PackedTargetDict, spatial_ranges: Sequence[float]
    ) -> list[DenseMatchingResult]:
        """Assigns targets once for each candidate area size, sharing the assignment costs.

        Args:
            anchor_preds: Predictions and anchor geometry of all feature levels.
            targets: Packed training targets for the whole batch.
            spatial_ranges: Sizes of the candidate areas in grid cells.

        Returns:
            For each spatial range, dense assignments for the whole batch.

        """
        preds = anchor_preds.preds
        padded = pad_targets(targets)
        costs, ious = _sim_ota_costs(preds, {"boxes": padded.boxes, "labels": padded.labels})
        background = ious.masked_fill(~padded.mask[:, None], -torch.inf).amax(2) <= self.ignore_bg_threshold

        # Create a [batch_size, N, max_targets] tensor for selecting the anchors whose prior shape is close enough to
        # the target dimensions. Exclude padding explicitly. Without prior shapes, candidates are selected by
        # location only.
        xywh = box_convert(padded.boxes, in_fmt="xyxy", out_fmt="cxcywh")
        xy = xywh[..., :2]
        shape_selector = padded.mask[:, None]
        if anchor_preds.prior_shapes is not None:
            shape_selector = shape_selector & (
                box_size_ratio(anchor_preds.prior_shapes[:, None], xywh[:, None, :, 2:]) < self.size_range
            )

        results = []
        for spatial_range in spatial_ranges:
            # Set the width and height of all target bounding boxes to `spatial_range` grid cells and select nearby
            # anchors with a compatible prior shape.
            half_wh = spatial_range * anchor_preds.strides[:, None] / 2
            close_boxes = torch.cat((xy[:, None] - half_wh, xy[:, None] + half_wh), -1)
            close_selector = is_inside_box(anchor_preds.anchor_points[:, None], close_boxes) & shape_selector

            # YOLOv7 restricts the candidate set to nearby anchors; unlike YOLOX, it does not add a per-target
            # geometry penalty for candidates that are outside that target's center region.
            candidates = close_selector.any(2)
            candidate_costs = costs.masked_fill(~candidates[..., None] | ~padded.mask[:, None], torch.inf)

            foreground, target_idxs = _sim_ota_match(candidate_costs, ious, self.dynamic_k_topk)
            target_boxes, target_labels = padded.select(target_idxs)
            results.append(
                DenseMatchingResult(
                    foreground=foreground,
                    background=background & ~foreground,
                    target_boxes=target_boxes,
                    target_labels=target_labels,
                    assignment_weights=foreground.to(target_boxes.dtype),
                )
            )
        return results


class TALMatching:
    """Selects which anchors are used to predict each target using task-aligned matching.

    This matcher uses the same alignment idea as Ultralytics YOLOv8 TAL: class confidence and overlap are combined into
    a task-aligned score. For each target, the top-k predictions (by the alignment score) are selected from those whose
    anchor point lies inside the target box (possibly expanded to the minimum candidate box size). The original target
    box is used to calculate overlaps and regression targets.

    Task-aligned matching selects the top candidates across all feature levels at once, so it is global: native
    architectures concatenate the predictions and anchor geometry of all levels before calling this matcher. It is
    therefore not usable in the per-level path of Darknet configurations, which process one detection layer at a time.
    The prior shapes are not used, so it works with heads both with and without prior shapes.

    The assignment weight sum is the sum of normalized alignment scores for the matched foreground anchors.

    Args:
        topk: Number of anchors to select per target.
        alpha: Exponent for the classification score in the alignment metric.
        beta: Exponent for overlap in the alignment metric.
        overlap_func: The overlap measure used both for matching and for the background decision.
        ignore_bg_threshold: A non-foreground point is supervised as background unless its best overlap with a target
            exceeds this threshold. Defaults to 1.0, meaning that every non-foreground point is supervised as
            background.
        eps: Small constant added to the denominator when normalizing the alignment weights.
        min_candidate_box_size: Minimum width and height in pixels of the search box used to select candidate anchors.
            Defaults to 16 pixels.

    """

    def __init__(
        self,
        topk: int = 10,
        alpha: float = 0.5,
        beta: float = 6.0,
        overlap_func: OverlapFunc = "ciou",
        ignore_bg_threshold: float = 1.0,
        eps: float = 1e-9,
        min_candidate_box_size: float = 16.0,
    ) -> None:
        self.topk = topk
        self.alpha = alpha
        self.beta = beta
        self.min_candidate_box_size = min_candidate_box_size
        self.overlap_func = overlap_func
        self.ignore_bg_threshold = ignore_bg_threshold
        self.eps = eps

    @torch.no_grad()
    def __call__(self, anchor_preds: AnchorPredictions, targets: PackedTargetDict) -> DenseMatchingResult:
        """Selects predictions for a batch using task-aligned matching.

        Args:
            anchor_preds: Batched predictions and anchor geometry of all feature levels.
            targets: Packed training targets for the whole batch.
        Returns:
            Dense assignments for the whole batch.

        """
        preds = anchor_preds.preds
        pred_probs = preds["class_logits"].sigmoid()
        padded = pad_targets(targets)
        if padded.labels.ndim == pred_probs.ndim and padded.labels.dtype != torch.bool:
            raise ValueError("Class-mask targets must use the bool dtype.")

        # Select the anchors that are inside the target boxes. Small target boxes are expanded to the minimum candidate
        # box size. Pad the edges rather than recomputing the boxes, so edges that need no padding stay exact.
        target_wh = padded.boxes[..., 2:] - padded.boxes[..., :2]
        padding = (self.min_candidate_box_size - target_wh).clamp(min=0) / 2
        candidate_boxes = torch.cat((padded.boxes[..., :2] - padding, padded.boxes[..., 2:] + padding), -1)
        inside_selector = is_inside_box(anchor_preds.anchor_points[:, None], candidate_boxes[:, None])

        overlaps = box_overlap(preds["boxes"][:, :, None], padded.boxes[:, None], self.overlap_func).clamp(min=0)
        class_scores = class_scores_of_targets(pred_probs, padded.labels)
        align_metric = class_scores.pow(self.alpha) * overlaps.pow(self.beta)
        foreground, target_idxs, assignment_weights = _tal_match(
            align_metric, overlaps, inside_selector, padded.mask, self.topk, self.eps
        )
        target_boxes, target_labels = padded.select(target_idxs)

        best_overlaps = overlaps.masked_fill(~padded.mask[:, None], -torch.inf).amax(2)
        return DenseMatchingResult(
            foreground=foreground,
            background=(best_overlaps <= self.ignore_bg_threshold) & ~foreground,
            target_boxes=target_boxes,
            target_labels=target_labels,
            assignment_weights=assignment_weights,
        )
