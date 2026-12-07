"""Batching helpers for detection dataloaders.

Images are stacked as one uint8 tensor so the batch moves to the GPU in one contiguous transfer and is normalized on the
target device. Target tensors are packed separately: per-image boxes and labels are concatenated into single tensors and
tagged with the image each row belongs to. This replaces dozens of tiny per-image host-to-device copies with a few
contiguous transfers and lets the batched matchers build their padded layout without a Python loop.

"""

import torch
from torch import Tensor

from .types import Batch, PackedTargetDict, PaddedTargets, TargetDict


def pack_targets(targets: list[TargetDict]) -> PackedTargetDict:
    """Concatenate per-image target dictionaries into a single packed target dictionary.

    Args:
        targets: Per-image target dictionaries, each with ``boxes`` shaped ``[N_i, 4]`` and ``labels`` shaped
            ``[N_i]`` or ``[N_i, C]``.

    Returns:
        A packed target dictionary with ``boxes`` shaped ``[T, 4]``, ``labels`` shaped ``[T]`` or ``[T, C]``,
        ``sample_idxs`` shaped ``[T]`` mapping each row to its image, and ``counts`` giving the per-image target
        count. ``T`` is the total number of targets in the batch. The packed ``iscrowd`` field is always present;
        samples without it contribute zero flags.

    """
    device = targets[0]["boxes"].device
    counts = [int(target["boxes"].shape[0]) for target in targets]
    total = sum(counts)

    if total:
        boxes = torch.cat([target["boxes"] for target in targets], dim=0)
        labels = torch.cat([target["labels"] for target in targets], dim=0)
        sample_idxs = torch.cat(
            [
                torch.full((count,), image_idx, dtype=torch.int64, device=device)
                for image_idx, count in enumerate(counts)
                if count
            ],
            dim=0,
        )
    else:
        first = targets[0]
        boxes = first["boxes"].new_zeros((0, 4))
        labels = first["labels"].new_zeros((0, *first["labels"].shape[1:]))
        sample_idxs = torch.zeros((0,), dtype=torch.int64, device=device)

    iscrowds = torch.cat(
        [
            target["iscrowd"].to(device=device, dtype=torch.int64)
            if "iscrowd" in target
            else boxes.new_zeros((count,), dtype=torch.int64)
            for target, count in zip(targets, counts, strict=True)
        ],
        dim=0,
    )

    return {"boxes": boxes, "labels": labels, "sample_idxs": sample_idxs, "counts": counts, "iscrowd": iscrowds}


def collate_packed_batch(batch: list[tuple[Tensor, TargetDict]]) -> Batch:
    """Collate image-target pairs into a stacked image tensor and packed targets.

    Args:
        batch: List of ``(image, target)`` pairs.

    Returns:
        A tuple ``(images, packed_targets)`` where ``images`` is a ``[B, C, H, W]`` tensor and ``packed_targets`` is the
        concatenated target dictionary produced by :func:`pack_targets`.

    """
    images, targets = zip(*batch, strict=True)
    return torch.stack(images, dim=0), pack_targets(list(targets))


def split_targets(targets: PackedTargetDict) -> list[TargetDict]:
    """Split packed targets back into per-image target dictionaries.

    Args:
        targets: Packed targets.

    Returns:
        A list of per-image target dictionaries.

    """
    counts = targets["counts"]
    boxes = targets["boxes"].split(counts)
    labels = targets["labels"].split(counts)
    iscrowds = targets["iscrowd"].split(counts) if "iscrowd" in targets else None
    result: list[TargetDict] = []
    for image_idx, (image_boxes, image_labels) in enumerate(zip(boxes, labels, strict=True)):
        target: TargetDict = {"boxes": image_boxes, "labels": image_labels}
        if iscrowds is not None:
            target["iscrowd"] = iscrowds[image_idx]
        result.append(target)
    return result


def pad_targets(targets: PackedTargetDict) -> PaddedTargets:
    """Pads the targets of each image to the same length, so that the whole batch can be processed with dense tensors.

    The positions are computed on the device from ``sample_idxs``, so this doesn't synchronize with the host.
    Padding uses valid dummy boxes ``[0, 0, 1, 1]`` to keep overlap calculations finite. The returned mask, not the
    dummy geometry, determines which targets are real.

    Args:
        targets: Packed targets.

    Returns:
        Padded targets with at least one (possibly padding) target column.

    """
    boxes = targets["boxes"]
    labels = targets["labels"]
    sample_idxs = targets["sample_idxs"]
    batch_size = len(targets["counts"])
    max_targets = max([1, *targets["counts"]])

    # Calculate the position of each target within its image, by subtracting the index of the first target of the image.
    counts = torch.zeros(batch_size, dtype=torch.int64, device=boxes.device)
    counts.scatter_add_(0, sample_idxs, torch.ones_like(sample_idxs))
    first_idxs = torch.cumsum(counts, dim=0) - counts
    positions = torch.arange(boxes.shape[0], device=boxes.device) - first_idxs[sample_idxs]

    padded_boxes = boxes.new_zeros((batch_size, max_targets, 4))
    padded_boxes[..., 2:] = 1
    padded_boxes[sample_idxs, positions] = boxes
    padded_labels = labels.new_zeros((batch_size, max_targets, *labels.shape[1:]))
    padded_labels[sample_idxs, positions] = labels
    mask = torch.arange(max_targets, device=boxes.device) < counts[:, None]
    return PaddedTargets(padded_boxes, padded_labels, mask)
