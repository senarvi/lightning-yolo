import torch

from lightning_yolo.batching import collate_packed_batch, pack_targets, pad_targets, split_targets


def _targets() -> list[dict[str, torch.Tensor]]:
    return [
        {"boxes": torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 2.0, 2.0]]), "labels": torch.tensor([3, 5])},
        {"boxes": torch.empty((0, 4)), "labels": torch.empty((0,), dtype=torch.int64)},
        {"boxes": torch.tensor([[2.0, 2.0, 4.0, 4.0]]), "labels": torch.tensor([7])},
    ]


def test_pack_targets() -> None:
    packed = pack_targets(_targets())

    assert packed["boxes"].shape == (3, 4)
    assert torch.equal(packed["labels"], torch.tensor([3, 5, 7]))
    assert torch.equal(packed["sample_idxs"], torch.tensor([0, 0, 2]))
    assert packed["counts"] == [2, 0, 1]
    assert torch.equal(packed["iscrowd"], torch.zeros(3, dtype=torch.int64))

    partially_marked = _targets()
    partially_marked[0]["iscrowd"] = torch.tensor([1, 0])
    partially_marked_packed = pack_targets(partially_marked)
    assert torch.equal(partially_marked_packed["iscrowd"], torch.tensor([1, 0, 0]))

    # Empty batch.
    empty_targets = [
        {"boxes": torch.empty((0, 4)), "labels": torch.empty((0,), dtype=torch.int64)},
        {"boxes": torch.empty((0, 4)), "labels": torch.empty((0,), dtype=torch.int64)},
    ]
    empty_packed = pack_targets(empty_targets)

    assert empty_packed["boxes"].shape == (0, 4)
    assert empty_packed["labels"].shape == (0,)
    assert empty_packed["sample_idxs"].shape == (0,)
    assert empty_packed["counts"] == [0, 0]
    assert empty_packed["iscrowd"].shape == (0,)

    # Multi-label targets.
    multilabel_targets = [
        {"boxes": torch.tensor([[0.0, 0.0, 1.0, 1.0]]), "labels": torch.tensor([[True, False]])},
        {"boxes": torch.empty((0, 4)), "labels": torch.empty((0, 2), dtype=torch.bool)},
    ]
    multilabel_packed = pack_targets(multilabel_targets)

    assert multilabel_packed["labels"].shape == (1, 2)
    assert multilabel_packed["labels"].dtype == torch.bool


def test_pad_targets() -> None:
    """Checks real targets, valid dummy geometry, masks, and target selection."""
    padded = pad_targets(pack_targets(_targets()))

    assert torch.equal(padded.mask, torch.tensor([[True, True], [False, False], [True, False]]))
    assert torch.equal(padded.labels, torch.tensor([[3, 5], [0, 0], [7, 0]]))
    assert torch.equal(padded.boxes[0], _targets()[0]["boxes"])
    assert torch.equal(padded.boxes[2, 0], _targets()[2]["boxes"][0])
    padding_boxes = padded.boxes[~padded.mask]
    assert (padding_boxes[:, 2:] > padding_boxes[:, :2]).all()

    # Selecting a target for every prediction.
    boxes, labels = padded.select(torch.tensor([[1, 0, 1], [0, 0, 0], [0, 0, 1]]))
    assert torch.equal(labels, torch.tensor([[5, 3, 5], [0, 0, 0], [7, 7, 0]]))
    assert torch.equal(boxes[0, 0], _targets()[0]["boxes"][1])

    # An empty batch still has one padding target column.
    empty_padded = pad_targets(pack_targets([_targets()[1]]))
    assert empty_padded.boxes.shape == (1, 1, 4)
    assert not empty_padded.mask.any()
    assert (empty_padded.boxes[..., 2:] > empty_padded.boxes[..., :2]).all()


def test_split_targets_round_trip() -> None:
    targets = _targets()

    unpacked = split_targets(pack_targets(targets))

    assert len(unpacked) == len(targets)
    for original, restored in zip(unpacked, targets, strict=True):
        torch.testing.assert_close(original["boxes"], restored["boxes"])
        torch.testing.assert_close(original["labels"], restored["labels"])


def test_collate_packed_batch_stacks_images() -> None:
    batch = [(torch.zeros((3, 8, 8), dtype=torch.uint8), target) for target in _targets()]

    images, packed = collate_packed_batch(batch)

    assert isinstance(images, torch.Tensor)
    assert images.shape == (3, 3, 8, 8)
    assert images.dtype == torch.uint8
    assert packed["counts"] == [2, 0, 1]
