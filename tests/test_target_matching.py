import pytest
import torch
from torch.nn.functional import binary_cross_entropy
from torchvision.ops import box_convert, box_iou, complete_box_iou

from lightning_yolo.batching import pack_targets
from lightning_yolo.matching_result import ImageMatch
from lightning_yolo.target_matching import (
    HighestIoUMatching,
    IoUThresholdMatching,
    SimOTAMatching,
    SizeRatioMatching,
    TALMatching,
    _sim_ota_costs,
    _sim_ota_match,
    _tal_match,
)
from lightning_yolo.types import AnchorPredictions, PredictionDict, TargetDict
from lightning_yolo.utils import box_size_ratio, grid_centers, iou_below, is_inside_box


def _random_anchor_preds(
    batch_size: int, level_shapes: list[tuple[int, int]], prior_shapes: list[tuple[float, float]], image_size: float
) -> AnchorPredictions:
    """Creates random predictions for anchors on multiple feature levels.

    Args:
        batch_size: Number of images.
        level_shapes: Feature grid `(height, width)` of each level.
        prior_shapes: Prior shapes that are used at every grid cell of every level.
        image_size: Width and height of the square image.

    Returns:
        Random box, confidence, and class predictions with the anchor geometry of all levels.

    """
    levels = []
    for height, width in level_shapes:
        num_cells = height * width
        num_anchors = num_cells * len(prior_shapes)
        stride = torch.tensor([image_size / width, image_size / height])
        xy = torch.rand(batch_size, num_anchors, 2) * 24
        wh = torch.rand(batch_size, num_anchors, 2) * 8 + 1
        levels.append(
            AnchorPredictions(
                preds={
                    "boxes": torch.cat((xy, xy + wh), dim=-1),
                    "confidences": torch.randn(batch_size, num_anchors),
                    "class_logits": torch.randn(batch_size, num_anchors, 3),
                },
                anchor_points=(grid_centers(width, height, torch.device("cpu")).view(-1, 2) * stride).repeat_interleave(
                    len(prior_shapes), dim=0
                ),
                strides=stride.expand(num_anchors, 2),
                prior_shapes=torch.tensor(prior_shapes).repeat(num_cells, 1),
            )
        )
    return AnchorPredictions.cat(levels)


def _without_prior_shapes(preds: PredictionDict, anchor_points: torch.Tensor) -> AnchorPredictions:
    """Creates predictions whose anchors have no prior shapes, for testing matchers that don't use the strides.

    Args:
        preds: Batched predictions, with ``N`` predictions per image.
        anchor_points: Anchor points in image coordinates, shaped ``[N, 2]``.

    Returns:
        The predictions with the anchor geometry.

    """
    return AnchorPredictions(
        preds=preds, anchor_points=anchor_points, strides=torch.ones_like(anchor_points), prior_shapes=None
    )


def _per_image_sim_ota(
    matcher: SimOTAMatching, anchor_preds: AnchorPredictions, image_idx: int, targets: TargetDict
) -> ImageMatch:
    """Runs SimOTA on the candidate anchors of a single image as a reference for the batched implementation.

    Unlike the batched implementation, this only calculates the costs for the candidates, so there's no need to mask the
    other anchors and padding targets.

    Args:
        matcher: SimOTA configuration to test.
        anchor_preds: Predictions and anchor geometry of the whole batch.
        image_idx: Index of the image whose predictions are matched.
        targets: Targets for the image.

    Returns:
        Sparse assignments for the image.

    """
    preds = {key: value[image_idx] for key, value in anchor_preds.preds.items()}
    background = iou_below(preds["boxes"], targets["boxes"], matcher.ignore_bg_threshold)
    if not len(targets["boxes"]):
        return ImageMatch(torch.empty(0, dtype=torch.int64), background, targets["boxes"], targets["labels"])

    xywh = box_convert(targets["boxes"], in_fmt="xyxy", out_fmt="cxcywh")
    shape_selector = box_size_ratio(anchor_preds.prior_shapes[:, None], xywh[None, :, 2:]) < matcher.size_range
    half_wh = matcher.spatial_range * anchor_preds.strides[:, None] / 2
    close_boxes = torch.cat((xywh[None, :, :2] - half_wh, xywh[None, :, :2] + half_wh), dim=-1)
    close = is_inside_box(anchor_preds.anchor_points[:, None], close_boxes) & shape_selector
    candidates = close.any(1).nonzero(as_tuple=True)[0]

    candidate_preds = {key: value[candidates] for key, value in preds.items()}
    batched_preds = {key: value[None] for key, value in candidate_preds.items()}
    costs, ious = _sim_ota_costs(batched_preds, {key: value[None] for key, value in targets.items()})
    candidate_foreground, candidate_target_idxs = _sim_ota_match(costs, ious, matcher.dynamic_k_topk)
    foreground = candidates[candidate_foreground[0]]
    target_idxs = candidate_target_idxs[0][candidate_foreground[0]]
    background[foreground] = False
    return ImageMatch(foreground, background, targets["boxes"][target_idxs], targets["labels"][target_idxs])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_highest_iou_matching(dtype: torch.dtype) -> None:
    """Checks global prior-shape selection and mapping into the layer's local order.

    Args:
        dtype: Data type of the target shapes.

    """
    matcher = HighestIoUMatching(prior_shapes=[(10, 10), (20, 20), (30, 30)], prior_shape_idxs=[2, 0])
    target_shapes = torch.tensor([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]], dtype=dtype)
    with torch.inference_mode():
        matcher.match(target_shapes)
    target_idxs, prior_idxs = matcher.match(target_shapes.requires_grad_())

    assert torch.equal(target_idxs, torch.tensor([0, 2]))
    assert torch.equal(prior_idxs, torch.tensor([1, 0]))

    if dtype == torch.float64:
        precise_matcher = HighestIoUMatching(
            prior_shapes=[(10.00000004, 10.0), (10.00000006, 10.0)], prior_shape_idxs=[0, 1]
        )
        _, precise_prior_idxs = precise_matcher.match(torch.tensor([[10.00000006, 10.0]], dtype=dtype))
        assert torch.equal(precise_prior_idxs, torch.tensor([1]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_iou_threshold_matching(dtype: torch.dtype) -> None:
    """Checks IoU-based selection of layer-local prior shapes.

    Args:
        dtype: Data type of the target shapes.

    """
    matcher = IoUThresholdMatching(prior_shapes=[(10, 10), (20, 20)], prior_shape_idxs=[0, 1], threshold=0.5)
    target_shapes = torch.tensor([[10.0, 10.0], [30.0, 30.0]], dtype=dtype)
    with torch.inference_mode():
        matcher.match(target_shapes)
    target_idxs, prior_idxs = matcher.match(target_shapes.requires_grad_())

    assert torch.equal(target_idxs, torch.tensor([0]))
    assert torch.equal(prior_idxs, torch.tensor([0]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_size_ratio_matching(dtype: torch.dtype) -> None:
    """Checks size-ratio selection of layer-local prior shapes.

    Args:
        dtype: Data type of the target shapes.

    """
    matcher = SizeRatioMatching(prior_shapes=[(10, 10), (20, 20)], prior_shape_idxs=[0, 1], threshold=1.5)
    target_shapes = torch.tensor([[10.0, 10.0], [20.0, 20.0]], dtype=dtype)
    with torch.inference_mode():
        matcher.match(target_shapes)
    target_idxs, prior_idxs = matcher.match(target_shapes.requires_grad_())

    assert torch.equal(target_idxs, torch.tensor([0, 1]))
    assert torch.equal(prior_idxs, torch.tensor([0, 1]))


@pytest.mark.parametrize(
    "labels", [torch.tensor([[0, 2]]), torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.25, 0.75]]])], ids=["index", "vector"]
)
@pytest.mark.parametrize("autocast_enabled", [False, True])
def test_sim_ota_costs(labels: torch.Tensor, autocast_enabled: bool) -> None:
    """Checks the YOLOX/YOLOv7 cost against binary cross entropy on the geometric-mean scores.

    Args:
        labels: Target class indices or class-target vectors.
        autocast_enabled: Whether CPU autocasting is enabled.

    """
    torch.manual_seed(3)
    preds = {
        "boxes": torch.tensor([[[0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 4.0], [0.0, 0.0, 1.0, 1.0]]]),
        "confidences": torch.randn(1, 3),
        "class_logits": torch.randn(1, 3, 3),
    }
    targets = {"boxes": torch.tensor([[[0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0]]]), "labels": labels}

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_enabled):
        costs, ious = _sim_ota_costs(preds, targets)

    assert costs.dtype == ious.dtype == torch.float32
    expected_ious = box_iou(preds["boxes"][0], targets["boxes"][0])[None]
    torch.testing.assert_close(ious, expected_ious)
    class_targets = labels if labels.ndim == 3 else torch.nn.functional.one_hot(labels, 3).float()
    scores = (preds["confidences"].sigmoid()[..., None] * preds["class_logits"].sigmoid()).sqrt()
    scores, class_targets = torch.broadcast_tensors(scores[:, :, None], class_targets[:, None])
    class_costs = binary_cross_entropy(scores, class_targets, reduction="none").sum(-1)
    torch.testing.assert_close(costs, class_costs - 3.0 * torch.log(expected_ious + 1e-8))


def test_sim_ota_match() -> None:
    """Checks dynamic-k estimation, cost-based selection, conflict resolution, and excluded pairs."""
    # For each of the two targets, k will be the sum of the IoUs. 2 and 1 predictions will be selected for the first and
    # the second target respectively.
    ious = torch.tensor([[0.1, 0.2], [0.1, 0.3], [0.9, 0.4], [0.9, 0.1]])
    # Costs will determine that the first and the last prediction will be selected for the first target, and the first
    # prediction will be selected for the second target. The first prediction was selected for two targets, but it will
    # be matched to the best target only (the second one).
    costs = torch.tensor([[0.3, 0.1], [0.5, 0.2], [0.4, 0.5], [0.3, 0.3]])
    # The second image is identical, except that the last prediction is excluded from the matching, and the second
    # target is padding. Now only one prediction is allowed for the first target, so k will be 1.
    excluded = torch.tensor([[False, True], [False, True], [False, True], [True, True]])
    matched_preds, matched_targets = _sim_ota_match(
        torch.stack((costs, costs.masked_fill(excluded, torch.inf))), torch.stack((ious, ious)), dynamic_k_topk=10
    )

    # The first and the last prediction were matched in the first image. The first prediction was matched in the second
    # image.
    assert torch.equal(matched_preds, torch.tensor([[True, False, False, True], [True, False, False, False]]))

    # In the first image, the first prediction was matched to the target 1 and the last prediction was matched to the
    # target 0. In the second image, the first prediction was matched to the target 0.
    assert matched_targets[0, 0] == 1
    assert matched_targets[0, 3] == 0
    assert matched_targets[1, 0] == 0


@pytest.mark.parametrize(
    ("align_metric", "inside_selector"),
    [
        # Target 2 contains prediction 0, but ranks prediction 1 higher.
        (
            torch.tensor([[0.9, 0.8, 0.6], [0.1, 0.2, 0.7], [0.3, 0.4, 0.5]]),
            torch.ones((3, 3), dtype=torch.bool),
        ),
        # Target 2 ranks prediction 0 higher, but prediction 0 is outside the target.
        (
            torch.tensor([[0.9, 0.8, 0.9], [0.1, 0.2, 0.7], [0.3, 0.4, 0.5]]),
            torch.tensor([[True, True, False], [True, True, True], [True, True, True]]),
        ),
    ],
    ids=["outranked", "outside"],
)
def test_tal_match(align_metric: torch.Tensor, inside_selector: torch.Tensor) -> None:
    # Targets 0 and 1 select prediction 0, and target 2 selects prediction 1. Prediction 0 overlaps target 2 the most,
    # but target 2 didn't select it, so prediction 0 is assigned to target 1, the selecting target with the highest IoU.
    # No target selects prediction 2.
    ious = torch.tensor([[0.5, 0.6, 0.9], [0.2, 0.3, 0.8], [0.4, 0.1, 0.3]])
    foreground, target_idxs, assignment_weights = _tal_match(
        align_metric.unsqueeze(0),
        ious.unsqueeze(0),
        inside_selector.unsqueeze(0),
        torch.tensor([[True, True, True]]),
        topk=1,
    )

    assert torch.equal(foreground[0], torch.tensor([True, True, False]))
    assert torch.equal(target_idxs[0][foreground[0]], torch.tensor([1, 2]))
    # Each target has only one match, so the weight of a matched prediction is its IoU with the target.
    torch.testing.assert_close(assignment_weights[0], torch.tensor([0.6, 0.8, 0.0]))


@pytest.mark.parametrize("prior_shapes", [torch.full((3, 2), 2.0), None], ids=["prior-shapes", "no-prior-shapes"])
def test_sim_ota_matching(prior_shapes: torch.Tensor | None) -> None:
    """Checks the dense assignments of a batch, including an image without targets and conflicting targets.

    Args:
        prior_shapes: Prior shapes of the anchors, or ``None`` if the anchors have no prior shapes.

    """
    # Three anchors with the same grid cell size and prior shape (if any), all predicting the target boxes. The first
    # anchor point is at the center of the target boxes and the second one is two grid cells to the right. The third
    # anchor point is far from the targets, but close to the dummy boxes that pad the targets.
    box = torch.tensor([[8.0, 0.0, 10.0, 2.0]])
    anchor_preds = AnchorPredictions(
        preds={
            "boxes": box.expand(3, 3, 4),
            "confidences": torch.zeros(3, 3),
            "class_logits": torch.tensor([2.0, -2.0]).expand(3, 3, 2),
        },
        anchor_points=torch.tensor([[9.0, 1.0], [13.0, 1.0], [1.0, 1.0]]),
        strides=torch.full((3, 2), 2.0),
        prior_shapes=prior_shapes,
    )
    # The first image has one target. The second image has no targets. The third image has two identical targets with
    # different labels.
    targets = pack_targets([
        {"boxes": box, "labels": torch.tensor([0])},
        {"boxes": torch.empty((0, 4)), "labels": torch.empty(0, dtype=torch.int64)},
        {"boxes": box.repeat(2, 1), "labels": torch.tensor([1, 0])},
    ])
    matcher = SimOTAMatching(spatial_range=6.0)
    result = matcher(anchor_preds, targets)

    # The first two anchors are candidates. Both have IoU 1 with the targets, so k is 2. Padding must not make the third
    # anchor a candidate.
    assert torch.equal(
        result.foreground, torch.tensor([[True, True, False], [False, False, False], [True, True, False]])
    )
    # The predictions overlap the targets, so they're not background even when they're not matched. An image without
    # targets is all background.
    assert torch.equal(
        result.background, torch.tensor([[False, False, False], [True, True, True], [False, False, False]])
    )
    assert torch.equal(result.target_boxes[0, :2], box.expand(2, 4))
    assert torch.equal(result.target_labels[0, :2], torch.tensor([0, 0]))
    # In the third image, both targets select both anchors. They're matched to the target whose label has a lower
    # classification cost.
    assert torch.equal(result.target_labels[2, :2], torch.tensor([0, 0]))
    assert result.assignment_weight_sum == 4


@pytest.mark.parametrize(
    ("spatial_range", "expected_foreground"), [(1.0, [[False, True]]), (5.0, [[True, True]])], ids=["narrow", "wide"]
)
def test_sim_ota_matching_spatial_range(spatial_range: float, expected_foreground: list[list[bool]]) -> None:
    """Checks that an anchor inside the target box is a candidate only if it's inside the center region.

    Args:
        spatial_range: Size of the center region in grid cells.
        expected_foreground: The expected foreground mask.

    """
    target_box = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    anchor_preds = AnchorPredictions(
        preds={
            "boxes": target_box.expand(1, 2, 4),
            "confidences": torch.zeros(1, 2),
            "class_logits": torch.zeros(1, 2, 1),
        },
        anchor_points=torch.tensor([[1.0, 1.0], [5.0, 5.0]]),
        strides=torch.full((2, 2), 2.0),
        prior_shapes=None,
    )
    targets = pack_targets([{"boxes": target_box, "labels": torch.tensor([0])}])
    matcher = SimOTAMatching(spatial_range=spatial_range, dynamic_k_topk=2)

    result = matcher(anchor_preds, targets)

    assert torch.equal(result.foreground, torch.tensor(expected_foreground))


@pytest.mark.parametrize("dynamic_k_topk", [10, 20])
def test_sim_ota_matching_dynamic_k_topk(dynamic_k_topk: int) -> None:
    """Checks the batched assignments against a per-image reference implementation.

    Args:
        dynamic_k_topk: Number of highest IoUs that are summed to estimate k for each target.

    """
    torch.manual_seed(29)
    image_size = 32.0
    anchor_preds = _random_anchor_preds(3, [(4, 4), (2, 2)], [(8.0, 8.0), (16.0, 16.0)], image_size)
    targets_by_image: list[TargetDict] = []
    for count in (2, 0, 3):
        xy = torch.rand(count, 2) * 24
        wh = torch.rand(count, 2) * 8 + 1
        targets_by_image.append({"boxes": torch.cat((xy, xy + wh), dim=-1), "labels": torch.randint(0, 3, (count,))})
    targets = pack_targets(targets_by_image)

    for spatial_range in (2.5, 5.0):
        matcher = SimOTAMatching(spatial_range=spatial_range, dynamic_k_topk=dynamic_k_topk)
        result = matcher(anchor_preds, targets)
        for image_idx, image_targets in enumerate(targets_by_image):
            reference = _per_image_sim_ota(matcher, anchor_preds, image_idx, image_targets)
            foreground = result.foreground[image_idx]
            assert torch.equal(foreground.nonzero(as_tuple=True)[0], reference.foreground)
            assert torch.equal(result.background[image_idx], reference.background)
            torch.testing.assert_close(result.target_boxes[image_idx, foreground], reference.target_boxes)
            torch.testing.assert_close(result.target_labels[image_idx, foreground], reference.target_labels)


def test_sim_ota_matching_match_with_aux() -> None:
    """Checks that the auxiliary assignments equal the assignments with a one grid cell wider center region."""
    torch.manual_seed(31)
    anchor_preds = _random_anchor_preds(2, [(4, 4), (2, 2)], [(8.0, 8.0), (16.0, 16.0)], 32.0)
    targets = pack_targets([
        {"boxes": torch.tensor([[4.0, 4.0, 12.0, 10.0], [14.0, 12.0, 26.0, 28.0]]), "labels": torch.tensor([0, 2])},
        {"boxes": torch.tensor([[2.0, 18.0, 9.0, 27.0]]), "labels": torch.tensor([1])},
    ])

    results = SimOTAMatching(spatial_range=2.0).match_with_aux(anchor_preds, targets)

    expected_results = (
        SimOTAMatching(spatial_range=2.0)(anchor_preds, targets),
        SimOTAMatching(spatial_range=3.0)(anchor_preds, targets),
    )
    for result, expected in zip(results, expected_results, strict=True):
        assert torch.equal(result.foreground, expected.foreground)
        assert torch.equal(result.background, expected.background)
        torch.testing.assert_close(result.target_boxes, expected.target_boxes)
        torch.testing.assert_close(result.target_labels, expected.target_labels)
        torch.testing.assert_close(result.assignment_weights, expected.assignment_weights)


def test_tal_matching() -> None:
    matcher = TALMatching(topk=1, alpha=0.5, beta=6.0, min_candidate_box_size=0.0)
    top5_matcher = TALMatching(topk=5, alpha=0.5, beta=6.0, min_candidate_box_size=0.0)
    top10_matcher = TALMatching(topk=10, alpha=0.5, beta=6.0, min_candidate_box_size=0.0)

    one_target_boxes = torch.tensor([[0.0, 0.0, 4.0, 4.0]])
    one_target = {"boxes": one_target_boxes, "labels": torch.tensor([0], dtype=torch.int64)}
    empty_targets = {"boxes": torch.empty((0, 4)), "labels": torch.empty(0, dtype=torch.int64)}
    two_inside_points = torch.tensor([[1.0, 1.0], [3.0, 3.0]])
    two_identical_boxes = torch.tensor([[[0.0, 0.0, 4.0, 4.0], [0.0, 0.0, 4.0, 4.0]]])
    two_point_preds = {
        "boxes": two_identical_boxes,
        "confidences": torch.ones((1, 2)),
        "class_logits": torch.full((1, 2, 1), 8.0),
    }

    # Unmatched valid points should be supervised as background.
    background_result = matcher(
        _without_prior_shapes(
            {
                "boxes": two_identical_boxes,
                "confidences": torch.ones((1, 2)),
                "class_logits": torch.tensor([[[8.0], [7.0]]]),
            },
            two_inside_points,
        ),
        pack_targets([one_target]),
    )
    assert background_result.foreground.sum() == 1
    assert torch.equal(background_result.background, ~background_result.foreground)

    # Complete IoU should be clamped and assignment outputs detached from autograd.
    clamp_result = matcher(
        _without_prior_shapes(
            {
                "boxes": torch.tensor([[[100.0, 100.0, 104.0, 104.0]]], requires_grad=True),
                "confidences": torch.ones((1, 1)),
                "class_logits": torch.tensor([[[8.0]]], requires_grad=True),
            },
            torch.tensor([[2.0, 2.0]]),
        ),
        pack_targets([one_target]),
    )
    assert clamp_result.foreground.item()
    torch.testing.assert_close(clamp_result.assignment_weights, torch.zeros_like(clamp_result.assignment_weights))
    assert not clamp_result.assignment_weights.requires_grad
    assert not clamp_result.target_boxes.requires_grad
    assert not clamp_result.target_labels.requires_grad

    # Only points strictly inside the target box can become foreground.
    five_point_preds = {
        "boxes": torch.tensor([[0.0, 0.0, 4.0, 4.0]]).expand(1, 5, 4),
        "confidences": torch.ones((1, 5)),
        "class_logits": torch.full((1, 5, 1), 8.0),
    }
    inside_result = top5_matcher(
        _without_prior_shapes(
            five_point_preds, torch.tensor([[0.0, 2.0], [2.0, 0.0], [4.0, 2.0], [2.0, 4.0], [2.0, 2.0]])
        ),
        pack_targets([one_target]),
    )
    torch.testing.assert_close(inside_result.foreground, torch.tensor([[False, False, False, False, True]]))
    assert torch.equal(inside_result.background, ~inside_result.foreground)

    # A real (non-padded) target with no points inside it must yield only background and finite, zero weights. This
    # guards the normalization by the target's best alignment score, which is zero when the target has no matches.
    no_inside_result = top5_matcher(
        _without_prior_shapes(
            five_point_preds, torch.tensor([[10.0, 10.0], [12.0, 8.0], [6.0, 6.0], [-1.0, 2.0], [2.0, -1.0]])
        ),
        pack_targets([one_target]),
    )
    assert not no_inside_result.foreground.any()
    assert no_inside_result.background.all()
    torch.testing.assert_close(no_inside_result.assignment_weights, torch.zeros((1, 5)))

    # When there are fewer valid points than top-k, every valid point is selected.
    topk_result = top10_matcher(_without_prior_shapes(two_point_preds, two_inside_points), pack_targets([one_target]))
    torch.testing.assert_close(topk_result.foreground, torch.tensor([[True, True]]))
    torch.testing.assert_close(topk_result.assignment_weights, torch.ones((1, 2)))

    # Ranking should follow complete IoU (not plain IoU) when selecting candidates.
    ranking_pred_boxes = torch.tensor([[[-4.0, -4.0, 2.0, 4.0], [1.5, 1.5, 2.5, 2.5]]])
    ordinary_overlaps = box_iou(ranking_pred_boxes[0], one_target_boxes).squeeze(1)
    complete_overlaps = complete_box_iou(ranking_pred_boxes[0], one_target_boxes).squeeze(1)
    ranking_result = matcher(
        _without_prior_shapes(
            {
                "boxes": ranking_pred_boxes,
                "confidences": torch.ones((1, 2)),
                "class_logits": torch.full((1, 2, 1), 8.0),
            },
            torch.tensor([[1.0, 2.0], [2.0, 2.0]]),
        ),
        pack_targets([one_target]),
    )
    assert ordinary_overlaps[0] > ordinary_overlaps[1]
    assert complete_overlaps[1] > complete_overlaps[0]
    torch.testing.assert_close(ranking_result.foreground, torch.tensor([[False, True]]))

    # If multiple targets select the same prediction, it's assigned to the target with the best overlap.
    conflicting_targets = {
        "boxes": torch.tensor([[0.0, 0.0, 4.0, 4.0], [0.0, 0.0, 6.0, 6.0]]),
        "labels": torch.tensor([0, 1], dtype=torch.int64),
    }
    conflict_result = matcher(
        _without_prior_shapes(
            {
                "boxes": torch.tensor([[[0.0, 0.0, 4.0, 4.0]]]),
                "confidences": torch.ones((1, 1)),
                "class_logits": torch.tensor([[[8.0, 8.0]]]),
            },
            torch.tensor([[2.0, 2.0]]),
        ),
        pack_targets([conflicting_targets]),
    )
    assert conflict_result.foreground.item()
    assert conflict_result.target_labels.item() == 0
    torch.testing.assert_close(conflict_result.target_boxes[0, 0], conflicting_targets["boxes"][0])

    # An image without targets is entirely background with zero assignment weight, even when batched together with an
    # image that has targets.
    mixed_batch_result = matcher(
        _without_prior_shapes(
            {key: value.expand(2, *value.shape[1:]) for key, value in two_point_preds.items()},
            torch.tensor([[2.0, 2.0], [6.0, 6.0]]),
        ),
        pack_targets([one_target, empty_targets]),
    )
    torch.testing.assert_close(mixed_batch_result.foreground[0], torch.tensor([True, False]))
    assert not mixed_batch_result.foreground[1].any()
    assert mixed_batch_result.background[1].all()
    assert mixed_batch_result.assignment_weights[1].sum() == 0


@pytest.mark.parametrize(
    ("min_candidate_box_size", "expected_foreground"),
    [(0.0, [True, False, False]), (16.0, [True, True, False])],
)
def test_tal_matching_min_candidate_box_size(min_candidate_box_size: float, expected_foreground: list[bool]) -> None:
    matcher = TALMatching(min_candidate_box_size=min_candidate_box_size)
    # The target box is wide enough, so only its height is expanded. Its left edge is one float32 step left of x=4.
    target_boxes = torch.tensor([[4.0, 5.0, 36.0, 8.0]])
    target_boxes[0, 0] = torch.nextafter(target_boxes[0, 0], torch.tensor(0.0))
    preds = {
        "boxes": target_boxes.expand(1, 3, 4),
        "confidences": torch.ones((1, 3)),
        "class_logits": torch.full((1, 3, 1), 8.0),
    }
    # The first point is just inside the target box. The second point is outside the target box, but inside the
    # 16-pixel high search box centered at the target. The third point is outside both.
    result = matcher(
        _without_prior_shapes(preds, torch.tensor([[4.0, 6.0], [20.0, 12.0], [20.0, 20.0]])),
        pack_targets([{"boxes": target_boxes, "labels": torch.tensor([0], dtype=torch.int64)}]),
    )

    assert torch.equal(result.foreground, torch.tensor([expected_foreground]))
    # The regression targets are the original target boxes, not the expanded search boxes.
    matched_boxes = result.target_boxes[result.foreground]
    assert torch.equal(matched_boxes, target_boxes.expand_as(matched_boxes))


@pytest.mark.parametrize(
    "target_labels",
    [torch.tensor([0, 1]), torch.tensor([[True, False], [False, True]])],
    ids=["integer-labels", "boolean-class-mask"],
)
def test_tal_matching_target_labels(target_labels: torch.Tensor) -> None:
    """Checks matching with class indices and class masks.

    Args:
        target_labels: Class indices or class masks for the two targets.

    """
    matcher = TALMatching(topk=1, alpha=0.5, beta=6.0)
    class_logits = torch.tensor([[[8.0, -8.0], [-8.0, 8.0]]], requires_grad=True)
    preds = {
        "boxes": torch.tensor([[[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 2.0, 1.0]]]),
        "confidences": torch.zeros((1, 2)),
        "class_logits": class_logits,
    }
    target_boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 2.0, 1.0]])
    result = matcher(
        _without_prior_shapes(preds, torch.tensor([[0.5, 0.5], [1.5, 0.5]])),
        pack_targets([{"boxes": target_boxes, "labels": target_labels, "polygons": torch.empty((0, 8))}]),
    )

    assert torch.equal(result.foreground, torch.tensor([[True, True]]))
    assert torch.equal(result.target_boxes[0], target_boxes)
    assert torch.equal(result.target_labels[0], target_labels)
    torch.testing.assert_close(result.assignment_weights.sum(), torch.tensor(2.0))
    assert not result.assignment_weights.requires_grad
    assert result.background.shape == torch.Size([1, 2])
    assert not result.background.any()
