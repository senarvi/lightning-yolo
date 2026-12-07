import warnings
from collections.abc import Callable

import pytest
import torch
from lightning.pytorch.utilities.warnings import PossibleUserWarning
from torchvision.ops import (
    box_iou,
    complete_box_iou,
    complete_box_iou_loss,
    distance_box_iou,
    distance_box_iou_loss,
    generalized_box_iou,
    generalized_box_iou_loss,
)

from lightning_yolo.types import OverlapFunc
from lightning_yolo.utils import (
    _image_size_tensor,
    aligned_iou,
    anchor_points_and_strides,
    box_overlap,
    box_size_ratio,
    boxes_to_distance_offsets,
    class_scores_of_targets,
    distance_offsets_to_boxes,
    get_image_size,
    global_xy,
    grid_centers,
    grid_offsets,
    iou_below,
    is_inside_box,
)


@pytest.mark.parametrize(("width", "height"), [(10, 5)])
def test_grid_offsets(width: int, height: int):
    offsets = grid_offsets(width, height, torch.device("cpu"))
    assert offsets.shape == (height, width, 2)
    assert torch.equal(offsets[0, :, 0], torch.arange(width, dtype=offsets.dtype))
    assert torch.equal(offsets[0, :, 1], torch.zeros(width, dtype=offsets.dtype))
    assert torch.equal(offsets[:, 0, 0], torch.zeros(height, dtype=offsets.dtype))
    assert torch.equal(offsets[:, 0, 1], torch.arange(height, dtype=offsets.dtype))


@pytest.mark.parametrize(("width", "height"), [(10, 5)])
def test_grid_centers(width: int, height: int):
    centers = grid_centers(width, height, torch.device("cpu"))
    assert centers.shape == (height, width, 2)
    assert torch.equal(centers[0, :, 0], 0.5 + torch.arange(width, dtype=torch.float))
    assert torch.equal(centers[0, :, 1], 0.5 * torch.ones(width))
    assert torch.equal(centers[:, 0, 0], 0.5 * torch.ones(height))
    assert torch.equal(centers[:, 0, 1], 0.5 + torch.arange(height, dtype=torch.float))


def test_grid_centers_export() -> None:
    """Checks eager geometry after exporting a model with cold caches."""

    class Geometry(torch.nn.Module):
        """Uses grid geometry and image size during export."""

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            """Combines grid centers with the image size.

            Args:
                images: Input image batch.

            Returns:
                Grid centers offset by the image size.

            """
            height, width = images.shape[-2:]
            return grid_centers(width, height, images.device) + get_image_size(images)

    caches = (grid_offsets, grid_centers, _image_size_tensor)
    for cache in caches:
        cache._cached_factory.cache_clear()

    images = torch.zeros((1, 3, 4, 8))
    torch.export.export(Geometry(), (images,))
    actual = Geometry()(images)

    assert type(actual) is torch.Tensor
    x, y = torch.meshgrid(
        torch.arange(8, dtype=torch.float) + 8.5,
        torch.arange(4, dtype=torch.float) + 4.5,
        indexing="xy",
    )
    torch.testing.assert_close(actual, torch.stack((x, y), dim=-1))
    for cache in caches:
        cache._cached_factory.cache_clear()


def test_global_xy():
    xy = torch.ones((2, 4, 4, 3, 2)) * 0.5  # 4x4 grid of coordinates to the center of the cell.
    image_size = torch.tensor([400, 200])
    xy = global_xy(xy, image_size)
    assert xy.shape == (2, 4, 4, 3, 2)
    assert torch.all(xy[:, :, 0, :, 0] == 50)
    assert torch.all(xy[:, 0, :, :, 1] == 25)
    assert torch.all(xy[:, :, 1, :, 0] == 150)
    assert torch.all(xy[:, 1, :, :, 1] == 75)
    assert torch.all(xy[:, :, 2, :, 0] == 250)
    assert torch.all(xy[:, 2, :, :, 1] == 125)
    assert torch.all(xy[:, :, 3, :, 0] == 350)
    assert torch.all(xy[:, 3, :, :, 1] == 175)


def test_anchor_points_and_strides() -> None:
    feature_maps = [torch.zeros((1, 8, 2, 2), dtype=torch.float64), torch.zeros((1, 16, 1, 1), dtype=torch.float64)]

    points, strides = anchor_points_and_strides(feature_maps, torch.tensor([16.0, 16.0]))

    expected_points = torch.tensor(
        [[4.0, 4.0], [12.0, 4.0], [4.0, 12.0], [12.0, 12.0], [8.0, 8.0]], dtype=torch.float64
    )
    torch.testing.assert_close(points, expected_points)
    expected_strides = torch.tensor([[8.0, 8.0], [8.0, 8.0], [8.0, 8.0], [8.0, 8.0], [16.0, 16.0]], dtype=torch.float64)
    torch.testing.assert_close(strides, expected_strides)

    low_precision_map = torch.empty((1, 1, 300, 300), dtype=torch.bfloat16)
    low_precision_points, low_precision_strides = anchor_points_and_strides(
        [low_precision_map], torch.tensor([300.0, 300.0])
    )
    expected_x = torch.arange(300, dtype=torch.float32) + 0.5
    assert low_precision_points.dtype == torch.float32
    assert torch.equal(low_precision_points[:300, 0], expected_x)
    assert low_precision_points[:300, 0].unique().numel() == 300
    torch.testing.assert_close(low_precision_strides, torch.ones((90_000, 2)))


def test_distance_offsets_to_boxes() -> None:
    anchor_points = torch.tensor([[2.0, 3.0], [5.0, 7.0]])
    distances = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0]]])

    boxes = distance_offsets_to_boxes(distances, anchor_points)

    expected = torch.tensor([[[1.0, 1.0, 5.0, 7.0], [5.0, 6.0, 7.0, 10.0]]])
    torch.testing.assert_close(boxes, expected)


def test_boxes_to_distance_offsets() -> None:
    anchor_points = torch.tensor([[2.0, 3.0], [5.0, 7.0]])
    boxes = torch.tensor([[1.0, 1.0, 5.0, 7.0], [6.0, 8.0, 20.0, 30.0]])
    original_boxes = boxes.clone()

    distances = boxes_to_distance_offsets(boxes, anchor_points, num_dfl_bins=4)

    torch.testing.assert_close(boxes, original_boxes)
    torch.testing.assert_close(
        distances, torch.tensor([[1.0, 2.0, 3.0 - 0.01, 3.0 - 0.01], [0.0, 0.0, 3.0 - 0.01, 3.0 - 0.01]])
    )


@pytest.mark.parametrize(
    ("dims1", "dims2", "expected_ious"),
    [
        (
            torch.tensor([[1.0, 1.0], [10.0, 1.0], [100.0, 10.0]]),
            torch.tensor([[1.0, 10.0], [2.0, 20.0]]),
            torch.tensor([[1.0 / 10.0, 1.0 / 40.0], [1.0 / 19.0, 2.0 / 48.0], [10.0 / 1000.0, 20.0 / 1020.0]]),
        )
    ],
)
def test_aligned_iou(dims1, dims2, expected_ious):
    warnings.filterwarnings(
        "ignore", message=".*does not have many workers which may be a bottleneck.*", category=PossibleUserWarning
    )

    torch.testing.assert_close(aligned_iou(dims1, dims2), expected_ious)


def test_iou_below():
    tl = torch.rand((10, 10, 3, 2)) * 100
    br = tl + 10
    pred_boxes = torch.cat((tl, br), -1)
    target_boxes = torch.stack((pred_boxes[1, 1, 0], pred_boxes[3, 5, 1]))
    result = iou_below(pred_boxes, target_boxes, 0.9)
    assert result.shape == (10, 10, 3)
    assert not result[1, 1, 0]
    assert not result[3, 5, 1]

    result = iou_below(pred_boxes, torch.empty((0, 4)), 0.9)
    assert result.shape == (10, 10, 3)
    assert result.all()


def test_is_inside_box():
    """
    centers:
        [[1,1; 3,1; 5,1; 7,1; 9,1; 11,1; 13,1; 15,1; 17,1; 19,1]
         [1,3; 3,3; 5,3; 7,3; 9,3; 11,3; 13,3; 15,3; 17,3; 19,3]
         [1,5; 3,5; 5,5; 7,5; 9,5; 11,5; 13,5; 15,5; 17,5; 19,5]
         [1,7; 3,7; 5,7; 7,7; 9,7; 11,7; 13,7; 15,7; 17,7; 19,7]
         [1,9; 3,9; 5,9; 7,9; 9,9; 11,9; 13,9; 15,9; 17,9; 19,9]]

    is_inside[..., 0]:
        [[F, F, F, F, F, F, F, F, F, F]
         [F, T, T, F, F, F, F, F, F, F]
         [F, T, T, F, F, F, F, F, F, F]
         [F, F, F, F, F, F, F, F, F, F]
         [F, F, F, F, F, F, F, F, F, F]]

    is_inside[..., 1]:
        [[F, F, F, F, F, F, F, F, F, F]
         [F, F, F, F, F, F, F, F, F, F]
         [F, F, F, F, F, F, F, F, F, F]
         [F, F, F, F, F, F, F, F, F, F]
         [F, F, F, F, F, F, F, T, T, F]]
    """
    centers = grid_centers(10, 5, torch.device("cpu")) * 2.0
    centers = centers.view(-1, 2)
    boxes = torch.tensor([[2, 2, 6, 6], [14, 8, 18, 10]])
    is_inside = is_inside_box(centers[:, None], boxes[None]).view(5, 10, 2)
    assert torch.count_nonzero(is_inside) == 6
    assert torch.all(is_inside[1:3, 1:3, 0])
    assert torch.all(is_inside[4, 7:9, 1])


def test_box_size_ratio():
    wh1 = torch.tensor([[24, 11], [12, 25], [26, 27], [15, 17]])
    wh2 = torch.tensor([[10, 30], [15, 9]])
    result = box_size_ratio(wh1[:, None], wh2[None])
    assert result.shape == (4, 2)
    assert result[0, 0] == 30 / 11
    assert result[0, 1] == 24 / 15
    assert result[1, 0] == 12 / 10
    assert result[1, 1] == 25 / 9
    assert result[2, 0] == 26 / 10
    assert result[2, 1] == 27 / 9
    assert result[3, 0] == 30 / 17
    assert result[3, 1] == 17 / 9


@pytest.mark.parametrize(
    ("overlap_func", "pairwise_func", "loss_func"),
    [
        ("iou", box_iou, lambda boxes1, boxes2: 1 - box_iou(boxes1, boxes2).diagonal(dim1=-2, dim2=-1)),
        ("giou", generalized_box_iou, generalized_box_iou_loss),
        ("diou", distance_box_iou, distance_box_iou_loss),
        ("ciou", complete_box_iou, complete_box_iou_loss),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_shape", [(), (2,)])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")),
    ],
)
def test_box_overlap(
    overlap_func: OverlapFunc,
    pairwise_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    loss_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    dtype: torch.dtype,
    batch_shape: tuple[int, ...],
    device: str,
) -> None:
    """Checks broadcast shapes, precision, and overlap-loss gradients against Torchvision.

    Args:
        overlap_func: Overlap measure.
        pairwise_func: Torchvision reference for pairwise overlaps.
        loss_func: Torchvision reference for aligned overlap losses.
        dtype: Input box dtype.
        batch_shape: Leading batch dimensions.
        device: Device on which to calculate overlaps and gradients.

    """
    boxes1 = torch.tensor(
        [[0.0, 0.0, 2.0, 3.0], [1.0, 1.0, 5.0, 4.0], [6.0, 1.0, 8.0, 5.0]], dtype=dtype, device=device
    )
    boxes2 = torch.tensor(
        [[1.0, 1.0, 3.0, 4.0], [0.0, 1.0, 4.0, 5.0], [7.0, 0.0, 9.0, 4.0]], dtype=dtype, device=device
    )
    boxes1 = boxes1.expand(*batch_shape, 3, 4).clone().requires_grad_()
    boxes2 = boxes2.expand(*batch_shape, 3, 4).clone().requires_grad_()
    reference_boxes1 = boxes1.float() if dtype in (torch.float16, torch.bfloat16) else boxes1
    reference_boxes2 = boxes2.float() if dtype in (torch.float16, torch.bfloat16) else boxes2

    overlaps = box_overlap(boxes1.unsqueeze(-2), boxes2.unsqueeze(-3), overlap_func)
    assert overlaps.shape == (*batch_shape, 3, 3)
    torch.testing.assert_close(overlaps, pairwise_func(reference_boxes1, reference_boxes2))

    aligned_overlaps = box_overlap(boxes1, boxes2, overlap_func)
    assert aligned_overlaps.shape == (*batch_shape, 3)
    assert aligned_overlaps.dtype == reference_boxes1.dtype
    assert aligned_overlaps.device == boxes1.device
    loss = (1.0 - aligned_overlaps).sum()
    grads = torch.autograd.grad(loss, (boxes1, boxes2))
    expected_loss = loss_func(reference_boxes1, reference_boxes2).sum()
    expected_grads = torch.autograd.grad(expected_loss, (boxes1, boxes2))
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(grads, expected_grads)

    empty_overlaps = box_overlap(boxes1[..., :0, :].unsqueeze(-2), boxes2.unsqueeze(-3), overlap_func)
    assert empty_overlaps.shape == (*batch_shape, 0, 3)


@pytest.mark.parametrize(
    ("target_labels", "expected"),
    [
        # The second target label is clamped to the last class.
        (torch.tensor([1, 5]), torch.tensor([[0.9, 0.2], [0.3, 0.4]])),
        # The scores of the target classes are summed.
        (torch.tensor([[True, False, True], [False, True, True]]), torch.tensor([[0.3, 1.1], [1.2, 0.7]])),
        (torch.tensor([[0.25, 0.0, 0.75], [0.0, 0.5, 0.5]]), torch.tensor([[0.175, 0.55], [0.5, 0.35]])),
    ],
    ids=["integer-labels", "boolean-class-mask", "probability-targets"],
)
def test_class_scores_of_targets(target_labels: torch.Tensor, expected: torch.Tensor) -> None:
    """Checks class-index, multi-label, and weighted class-target scores.

    Args:
        target_labels: Target labels or class-target vectors.
        expected: Expected scores for each prediction/target pair.

    """
    class_scores = torch.tensor([[0.1, 0.9, 0.2], [0.8, 0.3, 0.4]])

    torch.testing.assert_close(class_scores_of_targets(class_scores, target_labels), expected)
