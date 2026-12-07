from collections.abc import Callable, Sequence
from functools import lru_cache, update_wrapper

import torch
from torch import Tensor
from torchvision.ops import box_iou, complete_box_iou, distance_box_iou, generalized_box_iou

from .types import OverlapFunc

_OVERLAP_FUNCTIONS: dict[OverlapFunc, Callable[[Tensor, Tensor], Tensor]] = {
    "iou": box_iou,
    "giou": generalized_box_iou,
    "diou": distance_box_iou,
    "ciou": complete_box_iou,
}


type GeometryFactory = Callable[[int, int, torch.device], Tensor]


class _GeometryCache:
    """Caches a tensor that depends only on a grid or image size and a device.

    Grid geometry is needed by every detection layer on every forward pass, but it depends only on the feature map size
    and device. The tensors are built once per combination instead of creating and transferring them on every call. The
    cache is bounded, so that it doesn't grow without limit when training with many input resolutions.

    The tensors are created outside inference mode, so that a tensor cached during validation can be used in training.
    While tracing or exporting, the factory is called directly, so that fake tensors never enter the cache.

    Args:
        factory: A function that creates the tensor from the width, height, and device.

    """

    def __init__(self, factory: GeometryFactory) -> None:
        update_wrapper(self, factory)
        self._factory = factory
        self._cached_factory = lru_cache(maxsize=32)(self._create)

    def __call__(self, width: int, height: int, device: torch.device) -> Tensor:
        """Returns the tensor for the given size and device.

        Args:
            width: Grid or image width.
            height: Grid or image height.
            device: Device on which to create the tensor.

        Returns:
            The tensor created by the factory.

        """
        if torch.compiler.is_compiling():
            return self._factory(width, height, device)
        return self._cached_factory(width, height, device)

    def _create(self, width: int, height: int, device: torch.device) -> Tensor:
        """Creates a tensor outside inference mode.

        Args:
            width: Grid or image width.
            height: Grid or image height.
            device: Device on which to create the tensor.

        Returns:
            The tensor created by the factory.

        """
        with torch.inference_mode(False):
            return self._factory(width, height, device)


@_GeometryCache
def grid_offsets(width: int, height: int, device: torch.device) -> Tensor:
    """Returns the offsets of the grid cells.

    Args:
        width: Grid width.
        height: Grid height.
        device: Device on which to create the grid.

    Returns:
        A ``[height, width, 2]`` tensor containing the grid cell `(x, y)` offsets.

    """
    x_range = torch.arange(width, device=device)
    y_range = torch.arange(height, device=device)
    grid_y, grid_x = torch.meshgrid([y_range, x_range], indexing="ij")
    return torch.stack((grid_x, grid_y), -1)


# Cached separately, so that the addition doesn't allocate a new tensor on every forward pass.
@_GeometryCache
def grid_centers(width: int, height: int, device: torch.device) -> Tensor:
    """Returns the center coordinates of the grid cells.

    Args:
        width: Grid width.
        height: Grid height.
        device: Device on which to create the grid.

    Returns:
        A ``[height, width, 2]`` tensor containing coordinates to the centers of the grid cells.

    """
    return grid_offsets(width, height, device) + 0.5


def global_xy(xy: Tensor, image_size: Tensor) -> Tensor:
    """Adds offsets to the predicted box center coordinates to obtain global coordinates to the image.

    The predicted coordinates are interpreted as coordinates inside a grid cell whose width and height is 1. Adding
    offset to the cell, dividing by the grid size, and multiplying by the image size, we get global coordinates in the
    image scale.

    Args:
        xy: The predicted center coordinates before scaling. Values from zero to one in a tensor sized
            ``[batch_size, height, width, boxes_per_cell, 2]``.
        image_size: Width and height in a vector that will be used to scale the coordinates.

    Returns:
        Global coordinates scaled to the size of the network input image, in a tensor with the same shape as the input
        tensor.

    """
    height = xy.shape[1]
    width = xy.shape[2]
    offset = grid_offsets(width, height, xy.device).unsqueeze(2)  # [height, width, 1, 2]
    scale = torch.stack((image_size[0] / width, image_size[1] / height))
    return (xy + offset) * scale


def box_overlap(boxes1: Tensor, boxes2: Tensor, overlap_func: OverlapFunc = "iou") -> Tensor:
    """Calculates the overlap between boxes using a measure from the IoU family.

    The boxes are compared elementwise after broadcasting, so the inputs can contain aligned pairs of boxes, or pairwise
    overlaps can be calculated by inserting singleton dimensions, e.g. ``box_overlap(boxes1[:, None], boxes2[None])``.
    Torchvision computes each pair as singleton box sets with broadcasted batch dimensions. Calculations are done in
    float32 for lower-precision inputs. Boxes must have positive width and height; padded targets must use valid dummy
    geometry and be excluded by a separate mask.

    Args:
        boxes1: Box `(x1, y1, x2, y2)` coordinates in a tensor shaped ``[..., 4]``.
        boxes2: Box `(x1, y1, x2, y2)` coordinates in a tensor shaped ``[..., 4]``, broadcastable with ``boxes1``.
        overlap_func: The overlap measure: "iou" (intersection over union), "giou" (generalized IoU), "diou"
            (distance IoU), or "ciou" (complete IoU).

    Returns:
        A tensor of overlaps, shaped like the broadcasted inputs without the last dimension.

    """
    try:
        overlap = _OVERLAP_FUNCTIONS[overlap_func]
    except KeyError as error:
        raise ValueError(f"Unknown overlap function '{overlap_func}'.") from error

    if boxes1.dtype in (torch.float16, torch.bfloat16):
        boxes1 = boxes1.float()
    if boxes2.dtype in (torch.float16, torch.bfloat16):
        boxes2 = boxes2.float()

    return overlap(boxes1.unsqueeze(-2), boxes2.unsqueeze(-2)).squeeze(-1).squeeze(-1)


def anchor_points_and_strides(feature_maps: Sequence[Tensor], image_size: Tensor) -> tuple[Tensor, Tensor]:
    """Generate one anchor point per feature-map location.

    Args:
        feature_maps: Feature tensors shaped ``[B, C, H, W]``.
        image_size: Input image width and height.

    Returns:
        Anchor points (grid cell centers) in image coordinates shaped ``[N, 2]`` and grid cell widths and heights in
        image coordinates shaped ``[N, 2]``.

    """
    if len(feature_maps) == 0:
        raise ValueError("At least one feature map is required.")

    anchor_points = []
    strides = []
    for feature_map in feature_maps:
        if feature_map.ndim != 4:
            raise ValueError(f"Feature maps must be shaped [B, C, H, W], got {tuple(feature_map.shape)}.")
        height, width = feature_map.shape[-2:]
        # On large grids, float16 and bfloat16 can round neighboring half-cell centers to the same coordinate.
        geometry_dtype: torch.dtype = (
            torch.float32 if feature_map.dtype in (torch.float16, torch.bfloat16) else feature_map.dtype
        )
        feature_image_size = image_size.to(device=feature_map.device, dtype=geometry_dtype)
        stride_xy = feature_image_size / torch.tensor([width, height], device=feature_map.device, dtype=geometry_dtype)
        level_points = grid_centers(width, height, feature_map.device).view(-1, 2).to(geometry_dtype)
        anchor_points.append(level_points * stride_xy)
        strides.append(stride_xy.expand(level_points.shape[0], 2))

    return torch.cat(anchor_points), torch.cat(strides)


def distance_offsets_to_boxes(distance_offsets: Tensor, anchor_points: Tensor) -> Tensor:
    """Convert left/top/right/bottom distances from anchor points to corner-format boxes.

    Args:
        distance_offsets: Distances shaped ``[..., N, 4]`` or ``[N, 4]``.
        anchor_points: Point coordinates shaped ``[N, 2]``.

    Returns:
        Corner-format boxes shaped like ``distance_offsets``.

    """
    left_top = distance_offsets[..., :2]
    right_bottom = distance_offsets[..., 2:]
    return torch.cat((anchor_points - left_top, anchor_points + right_bottom), dim=-1)


def boxes_to_distance_offsets(boxes: Tensor, anchor_points: Tensor, num_dfl_bins: int) -> Tensor:
    """Convert corner-format boxes to point-relative left/top/right/bottom distances.

    Args:
        boxes: Corner-format boxes shaped ``[..., N, 4]`` or ``[N, 4]``.
        anchor_points: Point coordinates shaped ``[N, 2]``.
        num_dfl_bins: Number of distance bins used by the regression distribution.

    Returns:
        Clipped distance offsets shaped like ``boxes``.

    """
    if num_dfl_bins < 2:
        raise ValueError("Distance targets require at least two DFL bins.")
    left_top = anchor_points - boxes[..., :2]
    right_bottom = boxes[..., 2:] - anchor_points
    return torch.cat((left_top, right_bottom), dim=-1).clamp(0, num_dfl_bins - 1 - 0.01)


def aligned_iou(wh1: Tensor, wh2: Tensor) -> Tensor:
    """Calculates a matrix of intersections over union from box dimensions, assuming that the boxes are located at the
    same coordinates.

    Args:
        wh1: An ``[N, 2]`` matrix of box shapes (width and height).
        wh2: An ``[M, 2]`` matrix of box shapes (width and height).

    Returns:
        An ``[N, M]`` matrix of pairwise IoU values for every element in ``wh1`` and ``wh2``

    """
    area1 = wh1[:, 0] * wh1[:, 1]  # [N]
    area2 = wh2[:, 0] * wh2[:, 1]  # [M]

    inter_wh = torch.min(wh1[:, None, :], wh2)  # [N, M, 2]
    inter = inter_wh[:, :, 0] * inter_wh[:, :, 1]  # [N, M]
    union = area1[:, None] + area2 - inter  # [N, M]

    return inter / union


def iou_below(pred_boxes: Tensor, target_boxes: Tensor, threshold: float) -> Tensor:
    """Creates a binary mask whose value will be ``True``, unless the predicted box overlaps any target significantly
    (IoU greater than ``threshold``).

    Args:
        pred_boxes: The predicted corner coordinates. Tensor of size ``[height, width, boxes_per_cell, 4]``.
        target_boxes: Corner coordinates of the target boxes. Tensor of size ``[num_targets, 4]``.

    Returns:
        A boolean tensor sized ``[height, width, boxes_per_cell]``, with ``False`` where the predicted box overlaps a
        target significantly and ``True`` elsewhere.

    """
    shape = pred_boxes.shape[:-1]
    if target_boxes.shape[0] == 0:
        return torch.ones(shape, dtype=torch.bool, device=pred_boxes.device)

    pred_boxes = pred_boxes.view(-1, 4)
    ious = box_overlap(pred_boxes[:, None], target_boxes[None])
    best_iou = ious.max(-1).values
    below_threshold = best_iou <= threshold
    return below_threshold.view(shape)


def is_inside_box(points: Tensor, boxes: Tensor) -> Tensor:
    """Checks whether points are strictly inside boxes.

    The points and boxes are compared elementwise after broadcasting. Pairwise truth values can be calculated by
    inserting singleton dimensions, e.g. ``is_inside_box(points[:, None], boxes[None])``.

    Args:
        points: Point `(x, y)` coordinates in a tensor shaped ``[..., 2]``.
        boxes: Box `(x1, y1, x2, y2)` coordinates in a tensor shaped ``[..., 4]``, broadcastable with ``points``.

    Returns:
        A boolean tensor, shaped like the broadcasted inputs without the last dimension, that is ``True`` where the
        point is inside the box.

    """
    lt = points - boxes[..., :2]
    rb = boxes[..., 2:] - points
    return torch.cat((lt, rb), -1).amin(-1) > 0.0


def box_size_ratio(wh1: Tensor, wh2: Tensor) -> Tensor:
    """Compares the dimensions of boxes.

    For each pair of boxes, calculates the largest ratio that can be obtained by dividing the widths with each other or
    dividing the heights with each other. The boxes are compared elementwise after broadcasting. Pairwise ratios can be
    calculated by inserting singleton dimensions, e.g. ``box_size_ratio(wh1[:, None], wh2[None])``.

    Args:
        wh1: Box widths and heights in a tensor shaped ``[..., 2]``.
        wh2: Box widths and heights in a tensor shaped ``[..., 2]``, broadcastable with ``wh1``.

    Returns:
        The ratios of width or height dimensions, whichever is larger, shaped like the broadcasted inputs without the
        last dimension.

    """
    wh_ratio = wh1 / wh2
    wh_ratio = torch.max(wh_ratio, 1.0 / wh_ratio)
    return wh_ratio.amax(-1)


def validate_class_labels(target_labels: Tensor, class_scores: Tensor) -> Tensor:
    """Checks that class labels are compatible with the predicted class scores.

    Class indices must have an integer dtype. They are converted to int64 and clamped to the last predicted class, so
    that they can be used with ``gather()`` and ``scatter()`` without checking the range, which would synchronize with
    the host. Class targets, such as multi-label masks, must have one value per predicted class.

    Args:
        target_labels: Class indices shaped ``[..., M]`` or class targets shaped ``[..., M, classes]``.
        class_scores: Predicted class scores shaped ``[..., N, classes]``.

    Returns:
        Class indices clamped to the last predicted class and converted to int64, or the unchanged class targets.

    """
    num_classes = class_scores.shape[-1]
    if target_labels.ndim == class_scores.ndim - 1:
        if torch.is_floating_point(target_labels):
            raise ValueError("Class-index targets must use an integer dtype.")
        # Some implementations of scatter_() and gather() require int64 indices.
        return target_labels.to(torch.int64).clamp(max=num_classes - 1)
    if target_labels.ndim != class_scores.ndim:
        raise ValueError("Class targets must have one fewer dimension than class scores, or the same number.")
    if target_labels.shape[-1] != num_classes:
        raise ValueError(
            f"The number of classes in the data ({target_labels.shape[-1]}) doesn't match the number of classes "
            f"predicted by the model ({num_classes})."
        )
    return target_labels


def class_scores_of_targets(class_scores: Tensor, target_labels: Tensor) -> Tensor:
    """Selects the predicted class scores for the classes of the targets.

    For class-index labels, returns the score predicted for the target class. For class-target vectors, returns the
    weighted sum of predicted scores, using the target values as weights.

    Args:
        class_scores: Predicted class scores (logits or probabilities) shaped ``[..., N, classes]``.
        target_labels: Target class indices shaped ``[..., M]``, or class-target vectors shaped
            ``[..., M, classes]``. Leading dimensions must match ``class_scores``.

    Returns:
        A ``[..., N, M]`` tensor of scores for every prediction and target.

    """
    target_labels = validate_class_labels(target_labels, class_scores)
    if target_labels.ndim == class_scores.ndim - 1:
        target_labels = target_labels.unsqueeze(-2).expand(*class_scores.shape[:-1], -1)
        return class_scores.gather(-1, target_labels)

    return class_scores @ target_labels.to(class_scores.dtype).transpose(-1, -2)


# The cache is keyed by the function arguments, so we don't want the image tensor itself as an argument.
@_GeometryCache
def _image_size_tensor(width: int, height: int, device: torch.device) -> Tensor:
    """Creates an image-size tensor.

    Args:
        width: Image width.
        height: Image height.
        device: Device on which to create the tensor.

    Returns:
        A two-element ``[width, height]`` tensor.

    """
    return torch.tensor([width, height], device=device)


def get_image_size(images: Tensor) -> Tensor:
    """Get the image size from an input tensor.

    Args:
        images: An image batch to take the width and height from.

    Returns:
        A tensor that contains the image width and height.

    """
    return _image_size_tensor(images.shape[3], images.shape[2], images.device)
