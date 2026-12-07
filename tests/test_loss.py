import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from lightning_yolo.loss import (
    DistributionalDistanceLoss,
    YOLOLoss,
    _foreground_confidence_loss,
    _size_compensation,
    _target_labels_to_probs,
    dfl_loss,
)
from lightning_yolo.matching_result import DenseMatchingResult, ImageMatch, SparseMatchingResult
from lightning_yolo.types import (
    AnchorPredictions,
    DistributionalDistancePredictions,
)
from lightning_yolo.utils import box_overlap


def _distributional_predictions(
    class_logits: torch.Tensor, dfl_logits: torch.Tensor | None = None, pixel_boxes: torch.Tensor | None = None
) -> DistributionalDistancePredictions:
    """Creates distributional-distance predictions for two anchors with unit strides.

    Args:
        class_logits: Class logits shaped ``[1, 2, classes]``.
        dfl_logits: Distance-bin logits shaped ``[1, 2, 4 * bins]``. Zeros by default.
        pixel_boxes: Predicted boxes shaped ``[1, 2, 4]``. Equal to the matched target boxes by default.

    Returns:
        The predictions.

    """
    if dfl_logits is None:
        dfl_logits = torch.zeros((*class_logits.shape[:2], 16), dtype=class_logits.dtype, device=class_logits.device)
    if pixel_boxes is None:
        pixel_boxes = torch.tensor([[[0.0, 0.0, 2.0, 2.0], [3.0, 3.0, 5.0, 5.0]]], dtype=class_logits.dtype)
    anchor_preds = AnchorPredictions(
        preds={"boxes": pixel_boxes, "confidences": torch.ones(class_logits.shape[:2]), "class_logits": class_logits},
        anchor_points=torch.tensor([[1.0, 1.0], [4.0, 4.0]], dtype=class_logits.dtype),
        strides=torch.ones((2, 2), dtype=class_logits.dtype),
        prior_shapes=None,
    )
    return DistributionalDistancePredictions(
        preds=anchor_preds,
        dfl_logits=dfl_logits,
    )


def _distributional_matching(
    foreground: torch.Tensor, target_labels: torch.Tensor, assignment_weights: torch.Tensor
) -> DenseMatchingResult:
    """Creates a matching result for the two anchors of :func:`_distributional_predictions`.

    Args:
        foreground: Foreground mask shaped ``[1, 2]``. The other anchors are background.
        target_labels: Matched target labels shaped ``[1, 2]``.
        assignment_weights: Assignment weights shaped ``[1, 2]``.

    Returns:
        The matching result.

    """
    return DenseMatchingResult(
        foreground=foreground,
        background=~foreground,
        target_boxes=torch.tensor([[[0.0, 0.0, 2.0, 2.0], [3.0, 3.0, 5.0, 5.0]]]),
        target_labels=target_labels,
        assignment_weights=assignment_weights,
    )


def test_size_compensation() -> None:
    targets = torch.tensor([
        [0.0, 0.0, 10.0, 20.0],
        [0.0, 0.0, 40.0, 20.0],
        [90.0, 80.0, 100.0, 100.0],
    ])
    image_size = torch.tensor([100.0, 100.0])
    result = _size_compensation(targets, image_size)
    expected = torch.tensor([1.98, 1.92, 1.98])

    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("predict_overlap", [None, 0.25, 1.0])
def test_foreground_confidence_loss(predict_overlap: float | None) -> None:
    """Checks summed confidence loss for matched predictions.

    Args:
        predict_overlap: Weight of the overlap in the target confidence.

    """
    preds = torch.tensor([0.2, -0.3, 1.0])
    overlap = torch.tensor([0.7, -0.5, 0.2])
    result = _foreground_confidence_loss(preds, overlap, predict_overlap)
    targets = torch.ones_like(overlap)
    if predict_overlap is not None:
        targets = 1 - predict_overlap + predict_overlap * overlap.clamp(min=0)
    expected = binary_cross_entropy_with_logits(preds, targets, reduction="sum")

    torch.testing.assert_close(result, expected)


def test_target_labels_to_probs() -> None:
    """Checks batched indices, multi-label masks, and class-probability targets."""
    # In case a label is greater than the number of predicted classes, it will be mapped to the last class.
    labels = torch.tensor([[0, 2, 3], [2, 1, 0]])
    logits = torch.zeros((2, 3, 3))
    result = _target_labels_to_probs(labels, logits, label_smoothing=0.2)
    base = torch.tensor([
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    ])
    expected = 0.1 + 0.8 * base
    torch.testing.assert_close(result, expected)

    masks = torch.tensor([[[True, False, True], [False, True, False]]])
    mask_result = _target_labels_to_probs(masks, torch.zeros((1, 2, 3)), label_smoothing=0.2)
    torch.testing.assert_close(mask_result, 0.1 + 0.8 * masks.float())

    probs = torch.tensor([[1.0, 0.0], [0.2, 0.8]])
    assert torch.equal(_target_labels_to_probs(probs, torch.zeros((2, 2))), probs)

    narrow_labels = torch.tensor([2], dtype=torch.uint8)
    expected = torch.nn.functional.one_hot(narrow_labels.to(torch.int64), num_classes=300).float()
    torch.testing.assert_close(_target_labels_to_probs(narrow_labels, torch.zeros((1, 300))), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_bins", [5, 16, 32])
def test_dfl_loss(dtype: torch.dtype, num_bins: int) -> None:
    """Checks distance-bin interpolation, clipping, and gradients under mixed precision.

    Args:
        dtype: Floating-point dtype used for logits and distance targets.
        num_bins: Number of bins in each predicted distance distribution.

    """
    logits = torch.randn(2, 4, num_bins, dtype=dtype, requires_grad=True)
    uniform_logits = torch.zeros_like(logits, requires_grad=True)
    targets = torch.tensor(
        [[1.25, 0.5, 1.75, 0.0], [-2.0, num_bins - 1, num_bins + 8, num_bins - 1 - 0.01]], dtype=dtype
    )
    original_targets = targets.clone()

    # Fractional distances interpolate adjacent negative log probabilities; clip boundary targets in float32
    # so bfloat16 rounding cannot produce an out-of-range right bin.
    clipped_targets = targets.float().clamp(0, num_bins - 1 - 0.01)
    left_bins = clipped_targets.floor().to(torch.int64)
    right_weights = clipped_targets - left_bins
    log_probs = logits.detach().float().log_softmax(-1)
    left_loss = -log_probs.gather(-1, left_bins.unsqueeze(-1)).squeeze(-1)
    right_loss = -log_probs.gather(-1, (left_bins + 1).unsqueeze(-1)).squeeze(-1)
    expected = (left_loss * (1 - right_weights) + right_loss * right_weights).mean(-1)

    with torch.autocast("cpu", dtype=dtype, enabled=dtype != torch.float32):
        result = dfl_loss(logits, targets)
        uniform_result = dfl_loss(uniform_logits, targets)

    assert result.shape == (2,)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(targets, original_targets)

    # Uniform predictions have loss log(num_bins), regardless of the fractional or clipped target distances.
    torch.testing.assert_close(uniform_result, torch.full((2,), torch.log(torch.tensor(float(num_bins)))))

    # Both distributions must support backpropagation with finite gradients in every tested dtype.
    (result.sum() + uniform_result.sum()).backward()
    for prediction in (logits, uniform_logits):
        assert prediction.grad is not None
        assert torch.isfinite(prediction.grad).all()


def test_yolo_loss() -> None:
    loss_func = YOLOLoss("ciou")
    pred_boxes = torch.tensor(
        [
            [[0.0, 0.0, 2.0, 2.0], [2.0, 0.0, 4.0, 2.0], [4.0, 0.0, 6.0, 2.0]],
            [[3.0, 1.0, 3.0, 1.0], [2.0, 0.0, 4.0, 2.0], [4.0, 0.0, 6.0, 2.0]],
        ],
        requires_grad=True,
    )
    pred_class_logits = torch.tensor(
        [[[2.0, -1.0], [-1.0, 2.0], [0.5, -0.5]], [[0.2, -0.3], [-0.4, 0.6], [1.0, -1.5]]], requires_grad=True
    )
    image_size = torch.tensor([6.0, 2.0])

    # The first image has two foreground anchors; the second image has no targets. Background target geometry is
    # unused, even if a caller supplies zero-area boxes. One background prediction is also degenerate.
    target_boxes = torch.tensor([
        [[0.0, 0.0, 2.0, 2.0], [2.0, 0.0, 4.0, 2.0], [0.0, 0.0, 2.0, 2.0]],
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
    ])
    target_labels = torch.tensor([[0, 1, 0], [0, 0, 0]])
    foreground = torch.tensor([[True, True, False], [False, False, False]])
    dense = DenseMatchingResult(
        foreground=foreground,
        background=torch.tensor([[False, False, True], [True, True, True]]),
        target_boxes=target_boxes,
        target_labels=target_labels,
        assignment_weights=foreground.float(),
    )
    sparse = SparseMatchingResult([
        ImageMatch(
            foreground=torch.tensor([0, 1]),
            background=torch.tensor([False, False, True]),
            target_boxes=target_boxes[0, :2],
            target_labels=target_labels[0, :2],
        ),
        ImageMatch(
            foreground=torch.empty(0, dtype=torch.int64),
            background=torch.tensor([True, True, True]),
            target_boxes=torch.empty((0, 4)),
            target_labels=torch.empty(0, dtype=torch.int64),
        ),
    ])
    preds = {"boxes": pred_boxes, "confidences": torch.ones(2, 3), "class_logits": pred_class_logits}

    dense_sums = loss_func(preds, dense, image_size).sums
    sparse_sums = loss_func(preds, sparse, image_size).sums
    assert torch.isfinite(dense_sums).all()

    # Overlap loss covers only the foreground anchors.
    expected_overlap = 1.0 - box_overlap(target_boxes[0, :2], pred_boxes[0, :2], "ciou")
    expected_overlap = (
        expected_overlap * (2 - target_boxes[0, :2, 2] / image_size[0] * target_boxes[0, :2, 3] / image_size[1])
    ).sum()
    torch.testing.assert_close(dense_sums[0], expected_overlap * loss_func.overlap_multiplier)

    expected_confidence = binary_cross_entropy_with_logits(preds["confidences"], foreground.float(), reduction="sum")
    torch.testing.assert_close(dense_sums[1], expected_confidence)
    expected_foreground_class = binary_cross_entropy_with_logits(
        pred_class_logits[0:1, :2], torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]), reduction="sum"
    )
    torch.testing.assert_close(dense_sums[2], expected_foreground_class)

    # Background anchors do not contribute to the overlap gradient; all classification gradients are finite.
    grads = torch.autograd.grad(dense_sums[0] + dense_sums[2], (pred_boxes, pred_class_logits))
    assert torch.equal(grads[0][0, 2], torch.zeros_like(grads[0][0, 2]))
    assert torch.equal(grads[0][1], torch.zeros_like(grads[0][1]))
    assert torch.isfinite(grads[0]).all()
    assert torch.isfinite(grads[1]).all()

    # Dense and sparse matching produce identical loss sums.
    torch.testing.assert_close(dense_sums, sparse_sums)

    weighted_dense = DenseMatchingResult(
        foreground=foreground,
        background=torch.tensor([[False, False, True], [True, True, True]]),
        target_boxes=target_boxes,
        target_labels=target_labels,
        assignment_weights=torch.tensor([[0.25, 0.75, 0.0], [0.0, 0.0, 0.0]]),
    )
    weighted_sums = loss_func(preds, weighted_dense, image_size).sums
    expected_weighted_overlap = 1.0 - box_overlap(target_boxes[0, :2], pred_boxes[0, :2], "ciou")
    expected_weighted_overlap = (
        expected_weighted_overlap
        * (2 - target_boxes[0, :2, 2] / image_size[0] * target_boxes[0, :2, 3] / image_size[1])
        * torch.tensor([0.25, 0.75])
    ).sum()
    expected_weighted_foreground_class = binary_cross_entropy_with_logits(
        pred_class_logits[0:1, :2], torch.tensor([[[0.25, 0.0], [0.0, 0.75]]]), reduction="sum"
    )
    torch.testing.assert_close(weighted_sums[0], expected_weighted_overlap * loss_func.overlap_multiplier)
    torch.testing.assert_close(weighted_sums[2], expected_weighted_foreground_class)

    all_empty_dense = DenseMatchingResult(
        foreground=torch.tensor([[False, False, False]]),
        background=torch.tensor([[True, True, True]]),
        target_boxes=torch.zeros((1, 3, 4)),
        target_labels=torch.zeros((1, 3), dtype=torch.int64),
        assignment_weights=torch.zeros((1, 3)),
    )
    all_empty_preds = {key: value[1:] for key, value in preds.items()}
    all_empty_sums = loss_func(all_empty_preds, all_empty_dense, image_size).sums
    all_empty_grads = torch.autograd.grad(
        all_empty_sums[0] + all_empty_sums[2], (pred_boxes, pred_class_logits), allow_unused=True
    )
    assert all_empty_grads[0] is not None
    assert torch.equal(all_empty_grads[0], torch.zeros_like(pred_boxes))
    assert all_empty_grads[1] is not None
    assert torch.isfinite(all_empty_grads[1]).all()


@pytest.mark.parametrize("predict_overlap", [None, 0.0, 0.5, 1.0])
def test_yolo_loss_predict_overlap(predict_overlap: float | None) -> None:
    """Checks weighted foreground confidence targets and background confidence loss.

    Args:
        predict_overlap: Weight of the overlap in the target confidence.

    """
    pred_boxes = torch.tensor([[[0.0, 0.0, 2.0, 2.0], [3.0, 3.0, 4.0, 4.0], [6.0, 6.0, 8.0, 8.0]]])
    target_boxes = torch.tensor([[[0.0, 0.0, 2.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]])
    confidences = torch.tensor([[0.3, -0.5, 0.8]], requires_grad=True)
    preds = {"boxes": pred_boxes, "confidences": confidences, "class_logits": torch.zeros((1, 3, 1))}
    matching = DenseMatchingResult(
        foreground=torch.tensor([[True, True, False]]),
        background=torch.tensor([[False, False, True]]),
        target_boxes=target_boxes,
        target_labels=torch.zeros((1, 3), dtype=torch.int64),
        assignment_weights=torch.tensor([[0.25, 0.75, 0.0]]),
    )
    loss_func = YOLOLoss("ciou", predict_overlap=predict_overlap)
    result = loss_func(preds, matching, torch.tensor([8.0, 8.0])).sums[1]

    targets = matching.assignment_weights.clone()
    if predict_overlap is not None:
        foreground = matching.foreground
        overlaps = box_overlap(pred_boxes[foreground], target_boxes[foreground], "ciou").clamp(min=0)
        targets[foreground] *= (1 - predict_overlap) + predict_overlap * overlaps
    expected = binary_cross_entropy_with_logits(confidences, targets, reduction="sum")
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(torch.autograd.grad(result, confidences), torch.autograd.grad(expected, confidences))


def test_yolo_loss_multilabel() -> None:
    # A boolean class mask with one active class per box must match the equivalent integer class indices.
    loss_func = YOLOLoss("ciou")
    image_size = torch.tensor([6.0, 2.0])
    pred_boxes = torch.tensor([[[0.0, 0.0, 2.0, 2.0], [2.0, 0.0, 4.0, 2.0]]])
    pred_class_logits = torch.tensor([[[2.0, -1.0], [-1.0, 2.0]]])
    preds = {"boxes": pred_boxes, "confidences": torch.ones(1, 2), "class_logits": pred_class_logits}
    target_boxes = torch.tensor([[[0.0, 0.0, 2.0, 2.0], [2.0, 0.0, 4.0, 2.0]]])
    foreground = torch.tensor([[True, True]])
    background = torch.tensor([[False, False]])
    assignment_weights = foreground.float()

    index_matching = DenseMatchingResult(
        foreground=foreground,
        background=background,
        target_boxes=target_boxes,
        target_labels=torch.tensor([[0, 1]]),
        assignment_weights=assignment_weights,
    )
    mask_matching = DenseMatchingResult(
        foreground=foreground,
        background=background,
        target_boxes=target_boxes,
        target_labels=torch.tensor([[[True, False], [False, True]]]),
        assignment_weights=assignment_weights,
    )

    index_sums = loss_func(preds, index_matching, image_size).sums
    mask_sums = loss_func(preds, mask_matching, image_size).sums

    torch.testing.assert_close(index_sums, mask_sums)


def test_distributional_distance_loss() -> None:
    loss_func = DistributionalDistanceLoss(num_dfl_bins=4)

    # A matched foreground anchor should produce classification and DFL loss with finite gradients.
    class_logits = torch.zeros((1, 2, 2), requires_grad=True)
    dfl_logits = torch.zeros((1, 2, 16), requires_grad=True)
    pixel_boxes = torch.tensor([[[0.0, 0.0, 2.0, 2.0], [3.0, 3.0, 5.0, 5.0]]], requires_grad=True)
    preds = _distributional_predictions(class_logits, dfl_logits, pixel_boxes)
    matching = _distributional_matching(
        foreground=torch.tensor([[True, False]]),
        target_labels=torch.tensor([[0, 0]], dtype=torch.int64),
        assignment_weights=torch.tensor([[1.0, 0.0]]),
    )

    record = loss_func(preds, matching)
    losses = record.sums / record.normalizers

    expected_class = binary_cross_entropy_with_logits(
        class_logits.detach(), torch.tensor([[[1.0, 0.0], [0.0, 0.0]]]), reduction="sum"
    )
    torch.testing.assert_close(losses[0], torch.tensor(0.0))
    torch.testing.assert_close(losses[1], expected_class * 0.5)
    torch.testing.assert_close(losses[2], torch.log(torch.tensor(4.0)) * 1.5)

    losses.sum().backward()
    assert class_logits.grad is not None
    assert dfl_logits.grad is not None
    assert pixel_boxes.grad is not None
    assert torch.isfinite(class_logits.grad).all()
    assert torch.isfinite(dfl_logits.grad).all()
    assert torch.isfinite(pixel_boxes.grad).all()

    # Fractional assignment weights should scale the class targets and the shared denominator.
    class_logits = torch.tensor([[[1.0, -1.0], [0.5, -0.5]]])
    preds = _distributional_predictions(class_logits)
    matching = _distributional_matching(
        foreground=torch.tensor([[True, True]]),
        target_labels=torch.tensor([[0, 1]], dtype=torch.int64),
        assignment_weights=torch.tensor([[0.5, 1.0]]),
    )

    record = loss_func(preds, matching)
    losses = record.sums / record.normalizers

    expected_denominator = torch.tensor(1.5)
    expected_class_sum = binary_cross_entropy_with_logits(
        class_logits, torch.tensor([[[0.5, 0.0], [0.0, 1.0]]]), reduction="sum"
    )

    torch.testing.assert_close(record.normalizers, expected_denominator.expand_as(record.normalizers))
    torch.testing.assert_close(losses[0], torch.tensor(0.0))
    torch.testing.assert_close(losses[1], expected_class_sum * 0.5 / expected_denominator)
    torch.testing.assert_close(losses[2], torch.log(torch.tensor(4.0)) * 1.5)

    # With no foreground matches, only the classification branch should receive gradients.
    class_logits = torch.zeros((1, 2, 2), requires_grad=True)
    dfl_logits = torch.zeros((1, 2, 16), requires_grad=True)
    pixel_boxes = torch.tensor([[[0.0, 0.0, 2.0, 2.0], [3.0, 3.0, 5.0, 5.0]]], requires_grad=True)
    preds = _distributional_predictions(class_logits, dfl_logits, pixel_boxes)
    matching = _distributional_matching(
        foreground=torch.tensor([[False, False]]),
        target_labels=torch.tensor([[0, 0]], dtype=torch.int64),
        assignment_weights=torch.tensor([[0.0, 0.0]]),
    )

    record = loss_func(preds, matching)
    losses = record.sums / record.normalizers

    torch.testing.assert_close(losses[0], torch.tensor(0.0))
    torch.testing.assert_close(losses[2], torch.tensor(0.0))
    losses.sum().backward()
    assert class_logits.grad is not None
    assert dfl_logits.grad is not None
    assert pixel_boxes.grad is not None
    assert torch.isfinite(class_logits.grad).all()
    torch.testing.assert_close(dfl_logits.grad, torch.zeros_like(dfl_logits))
    torch.testing.assert_close(pixel_boxes.grad, torch.zeros_like(pixel_boxes))


@pytest.mark.parametrize(
    ("target_labels", "expected_targets"),
    [
        (torch.tensor([[0, 1]]), torch.tensor([[[0.45, 0.05], [0.1, 0.9]]])),
        (torch.tensor([[[True, False], [False, True]]]), torch.tensor([[[0.45, 0.05], [0.1, 0.9]]])),
        (torch.tensor([[[True, True], [False, True]]]), torch.tensor([[[0.45, 0.45], [0.1, 0.9]]])),
    ],
    ids=["indices", "class-mask", "multi-label"],
)
def test_distributional_distance_loss_label_smoothing(
    target_labels: torch.Tensor, expected_targets: torch.Tensor
) -> None:
    """Checks smoothing and assignment weights for class indices and masks.

    Args:
        target_labels: Matched class indices or class masks.
        expected_targets: Expected weighted classification targets.

    """
    class_logits = torch.tensor([[[1.0, -1.0], [0.5, -0.5]]])
    preds = _distributional_predictions(class_logits)
    loss_func = DistributionalDistanceLoss(label_smoothing=0.2, num_dfl_bins=4)
    matching = _distributional_matching(
        foreground=torch.tensor([[True, True]]),
        target_labels=target_labels,
        assignment_weights=torch.tensor([[0.5, 1.0]]),
    )

    record = loss_func(preds, matching)
    losses = record.sums / record.normalizers

    expected_class_sum = binary_cross_entropy_with_logits(class_logits, expected_targets, reduction="sum")
    normalizer = expected_targets.sum().clamp_min(1.0)
    torch.testing.assert_close(record.normalizers, normalizer.expand_as(record.normalizers))
    torch.testing.assert_close(losses[1], expected_class_sum * 0.5 / normalizer)
