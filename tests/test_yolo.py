from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import onnx
import onnxruntime as ort
import pytest
import torch
from torch import nn
from torch.optim import SGD

import lightning_yolo.yolo as yolo_module
from lightning_yolo.batching import pack_targets
from lightning_yolo.initialization import detection_classprob_bias
from lightning_yolo.torch_networks import YOLOXHead
from lightning_yolo.types import DetectionLoss
from lightning_yolo.yolo import YOLO


def test_yolo_forward() -> None:
    module = YOLO(architecture="yolov8n", num_classes=3)
    module.eval()
    uint8_images = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
    float_images = uint8_images.to(torch.float32).div(255.0)

    torch.manual_seed(0)
    uint8_detections = module(uint8_images)
    torch.manual_seed(0)
    float_detections = module(float_images)

    assert uint8_detections.shape == (2, 84, 8)
    torch.testing.assert_close(uint8_detections, float_detections)


def test_yolo_forward_with_losses() -> None:
    module = YOLO(architecture="yolov8n", num_classes=3)
    images = torch.rand(1, 3, 64, 64)
    targets = pack_targets([{"boxes": torch.empty((0, 4)), "labels": torch.empty(0, dtype=torch.int64)}])

    detections, losses = module._forward_with_losses(images, targets)

    assert detections.shape == (1, 84, 8)
    assert losses.names == ("overlap", "class", "dfl")
    assert torch.isfinite(losses.values).all()
    assert losses.values.max() < 100


def test_yolo_forward_with_losses_multilabel() -> None:
    module = YOLO(architecture="yolov8n", num_classes=3)
    images = torch.rand(1, 3, 64, 64)
    # A boolean class mask assigns multiple classes to one box, exercising the multi-label training path.
    targets = pack_targets([
        {"boxes": torch.tensor([[8.0, 8.0, 40.0, 40.0]]), "labels": torch.tensor([[True, False, True]])}
    ])

    detections, losses = module._forward_with_losses(images, targets)

    assert detections.shape == (1, 84, 8)
    assert losses.names == ("overlap", "class", "dfl")
    assert torch.isfinite(losses.values).all()


def test_yolo_log_losses() -> None:
    module = YOLO(architecture="yolov8n", num_classes=3)
    logged: dict[str, tuple[torch.Tensor, dict[str, object]]] = {}

    def log(name: str, value: torch.Tensor, **kwargs) -> None:
        logged[name] = (value, kwargs)

    module.log = log  # type: ignore[assignment]
    losses = DetectionLoss(values=torch.tensor([2.0, 3.0, 5.0]), names=("overlap", "class", "dfl"))

    module._log_losses("val", losses, sync_dist=True, batch_size=4)

    torch.testing.assert_close(logged["val/overlap_loss"][0], torch.tensor(2.0))
    torch.testing.assert_close(logged["val/class_loss"][0], torch.tensor(3.0))
    torch.testing.assert_close(logged["val/dfl_loss"][0], torch.tensor(5.0))
    torch.testing.assert_close(logged["val/total_loss"][0], torch.tensor(10.0))
    assert all(kwargs["sync_dist"] is True for _, kwargs in logged.values())
    assert all(kwargs["batch_size"] == 4 for _, kwargs in logged.values())


def test_yolo_process_detections(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks confidence filtering, multi-label detections, and the NMS candidate limit.

    Args:
        monkeypatch: Pytest fixture for replacing the NMS operation.

    """
    module = YOLO(architecture="yolov8n", num_classes=2, detections_per_image=2)
    captured: dict[str, torch.Tensor | float] = {}

    def fake_batched_nms(
        boxes: torch.Tensor, scores: torch.Tensor, labels: torch.Tensor, nms_threshold: float
    ) -> torch.Tensor:
        """Captures NMS inputs and preserves candidate order.

        Args:
            boxes: Candidate bounding boxes.
            scores: Candidate scores.
            labels: Candidate class labels.
            nms_threshold: IoU threshold passed to NMS.

        Returns:
            Candidate indices in input order.

        """
        captured["boxes"] = boxes
        captured["scores"] = scores
        captured["labels"] = labels
        captured["nms_threshold"] = nms_threshold
        return torch.arange(scores.numel(), device=scores.device)

    monkeypatch.setattr(yolo_module, "batched_nms", fake_batched_nms)
    detections = torch.tensor([
        [
            [10.0, 20.0, 30.0, 40.0, 1.0, 0.2, 0.7],
            [50.0, 60.0, 70.0, 80.0, 0.75, 0.8, 0.1],
            [90.0, 100.0, 110.0, 120.0, 1.0, 0.6, 0.6],
            [130.0, 140.0, 150.0, 160.0, 0.5, 0.4, 0.1],
        ]
    ])

    processed = module.process_detections(detections, confidence_threshold=0.25)

    expected_nms_boxes = torch.tensor([
        [10.0, 20.0, 30.0, 40.0],
        [50.0, 60.0, 70.0, 80.0],
        [90.0, 100.0, 110.0, 120.0],
        [90.0, 100.0, 110.0, 120.0],
    ])
    torch.testing.assert_close(captured["boxes"], expected_nms_boxes)
    torch.testing.assert_close(captured["scores"], torch.tensor([0.7, 0.6, 0.6, 0.6]))
    torch.testing.assert_close(captured["labels"], torch.tensor([1, 0, 0, 1]))
    assert captured["nms_threshold"] == module.nms_threshold
    torch.testing.assert_close(processed[0]["boxes"], expected_nms_boxes[:2])
    torch.testing.assert_close(processed[0]["scores"], torch.tensor([0.7, 0.6]))
    torch.testing.assert_close(processed[0]["labels"], torch.tensor([1, 0]))

    many_detections = torch.zeros((1, 30_001, 7))
    many_detections[..., 4] = 1.0
    many_detections[0, :, 5] = torch.linspace(0.3, 1.0, 30_001)
    module.process_detections(many_detections, confidence_threshold=0.25)
    torch.testing.assert_close(captured["scores"], many_detections[0, 1:, 5].flip(0))


def test_yolo_process_targets() -> None:
    """Checks that crowd flags remain aligned when multi-label targets are expanded."""
    module = YOLO(architecture="yolov8n", num_classes=3)
    packed_targets = pack_targets([
        {
            "boxes": torch.tensor([[1.0, 1.0, 4.0, 4.0], [5.0, 5.0, 8.0, 8.0]]),
            "labels": torch.tensor([1, 2]),
            "iscrowd": torch.tensor([0, 1]),
        },
        {
            "boxes": torch.empty((0, 4)),
            "labels": torch.empty(0, dtype=torch.int64),
            "iscrowd": torch.empty(0, dtype=torch.int64),
        },
    ])

    targets = module.process_targets(packed_targets)

    assert torch.equal(targets[0]["iscrowd"], torch.tensor([0, 1]))
    assert torch.equal(targets[1]["iscrowd"], torch.empty(0, dtype=torch.int64))

    multi_label_targets = pack_targets([
        {
            "boxes": torch.tensor([[1.0, 1.0, 4.0, 4.0], [5.0, 5.0, 8.0, 8.0]]),
            "labels": torch.tensor([[True, False, True], [False, True, False]]),
            "iscrowd": torch.tensor([1, 0]),
        }
    ])
    expanded = module.process_targets(multi_label_targets)[0]
    assert torch.equal(expanded["labels"], torch.tensor([0, 2, 1]))
    assert torch.equal(expanded["boxes"], multi_label_targets["boxes"][[0, 0, 1]])
    assert torch.equal(expanded["iscrowd"], torch.tensor([1, 1, 0]))


def _check_yolo_evaluation_step(stage: Literal["validation", "test"], monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that an evaluation step passes all targets to loss and metrics.

    Args:
        stage: Evaluation stage to check.
        monkeypatch: Pytest fixture for replacing loss and metric operations.

    """
    module = YOLO(architecture="yolov8n", num_classes=2)
    packed_targets = pack_targets([
        {
            "boxes": torch.tensor([[1.0, 1.0, 4.0, 4.0], [5.0, 5.0, 8.0, 8.0]]),
            "labels": torch.tensor([0, 1]),
            "iscrowd": torch.tensor([1, 0]),
        }
    ])
    forward_with_losses = Mock(
        return_value=(torch.zeros((1, 1, 7)), DetectionLoss(torch.zeros(3), ("overlap", "class", "dfl")))
    )
    metric_update = Mock()
    monkeypatch.setattr(module, "_forward_with_losses", forward_with_losses)
    monkeypatch.setattr(module, "_log_losses", Mock())
    monkeypatch.setattr(module, "process_detections", Mock(return_value=[]))
    metric = module._val_map if stage == "validation" else module._test_map
    monkeypatch.setattr(metric, "update", metric_update)

    batch = (torch.zeros((1, 3, 64, 64)), packed_targets)
    if stage == "validation":
        module.validation_step(batch, 0)
    else:
        module.test_step(batch, 0)

    forward_with_losses.assert_called_once()
    metric_update.assert_called_once()
    loss_targets = forward_with_losses.call_args.args[1]
    metric_targets = metric_update.call_args.args[1]
    assert loss_targets["counts"] == [2]
    assert torch.equal(loss_targets["labels"], torch.tensor([0, 1]))
    assert torch.equal(loss_targets["iscrowd"], torch.tensor([1, 0]))
    assert torch.equal(metric_targets[0]["iscrowd"], torch.tensor([1, 0]))


def test_yolo_validation_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks validation targets passed to loss and metrics."""
    _check_yolo_evaluation_step("validation", monkeypatch)


def test_yolo_test_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks test targets passed to loss and metrics."""
    _check_yolo_evaluation_step("test", monkeypatch)


def test_yolo_init_yolov4_bias() -> None:
    module = YOLO(architecture="yolov4", num_classes=2)
    classprob_bias = detection_classprob_bias(2)
    output_convs = [
        conv
        for name, conv in module.network.named_modules()
        if isinstance(conv, nn.Conv2d) and any(part.startswith("outputs_") for part in name.split("."))
    ]

    assert output_convs
    for conv in output_convs:
        assert conv.bias is not None
        bias = conv.bias.view(-1, 7)
        assert torch.allclose(bias[:, :4], torch.zeros_like(bias[:, :4]))
        assert torch.all(bias[:, 4] < 0)
        assert torch.allclose(bias[:, 5:], torch.full_like(bias[:, 5:], classprob_bias))


def test_yolo_init_yolox_bias() -> None:
    module = YOLO(architecture="yolox-tiny", num_classes=2)
    classprob_bias = detection_classprob_bias(2)
    heads = [head for head in module.network.modules() if isinstance(head, YOLOXHead)]

    assert heads
    for head in heads:
        assert head.box.bias is not None
        assert head.confidence.bias is not None
        classprob_output = head.classprob[-1]
        assert isinstance(classprob_output, nn.Conv2d)
        assert classprob_output.bias is not None
        assert torch.allclose(head.box.bias, torch.zeros_like(head.box.bias))
        assert torch.all(head.confidence.bias < 0)
        assert torch.allclose(classprob_output.bias, torch.full_like(classprob_output.bias, classprob_bias))


def test_yolo_get_optimizer() -> None:
    """Checks the optimizer's weight-decay groups."""
    module = YOLO(architecture="yolov8n", num_classes=2)

    optimizer = module._get_optimizer()

    assert isinstance(optimizer, SGD)
    assert optimizer.defaults["momentum"] == 0.9
    assert optimizer.defaults["nesterov"] is True
    assert [group["weight_decay"] for group in optimizer.param_groups] == [0.0, 0.0005]
    no_decay = set(optimizer.param_groups[0]["params"])
    decay = set(optimizer.param_groups[1]["params"])
    convolution_weights = {
        layer.weight for layer in module.modules() if isinstance(layer, nn.Conv2d) and layer.weight.requires_grad
    }
    assert decay == convolution_weights
    assert no_decay.isdisjoint(decay)
    assert no_decay | decay == {parameter for parameter in module.parameters() if parameter.requires_grad}


@pytest.mark.parametrize(
    ("warmup_epochs", "expected_lrs"),
    [
        (0.0, (0.01, 0.0084, 0.0052, 0.002)),
        (3.0, (0.01 / 3, 0.01, 0.006, 0.002)),
        (10.0, (0.01 / 11, 0.03 / 11, 0.07 / 11, 0.01)),
    ],
)
def test_yolo_get_lr_scheduler(warmup_epochs: float, expected_lrs: tuple[float, ...]) -> None:
    """Checks linear warmup and decay, including runs without warmup or decay.

    Args:
        warmup_epochs: Number of warmup epochs.
        expected_lrs: Expected learning rates at steps 0, 2, 6, and 10.

    """
    module = YOLO(
        architecture="yolov8n",
        num_classes=2,
        lr=0.01,
        momentum=0.937,
        final_lr_multiplier=0.2,
        warmup_epochs=warmup_epochs,
    )
    optimizer = module._get_optimizer()
    scheduler = module._get_lr_scheduler(optimizer, total_steps=11, total_epochs=10)

    assert scheduler is not None
    for step, expected_lr in zip((0, 2, 6, 10), expected_lrs, strict=True):
        while scheduler.last_epoch < step:
            optimizer.step()
            scheduler.step()
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([expected_lr] * 2)
        assert all(group["momentum"] == pytest.approx(0.937) for group in optimizer.param_groups)


@pytest.mark.parametrize(("architecture", "expected_num_detections"), [("yolov4-tiny", 252), ("yolov8n", 84)])
def test_yolo_to_onnx(tmp_path: Path, architecture: str, expected_num_detections: int) -> None:
    """Checks dynamic ONNX exports against eager inference for both detection head types.

    Args:
        tmp_path: Temporary directory for the exported model.
        architecture: Built-in architecture to export.
        expected_num_detections: Number of predictions for a 64 by 64 image.

    """
    output_path = tmp_path / f"{architecture}.onnx"
    model = YOLO(architecture=architecture, num_classes=2)
    model.eval()
    images = torch.rand(1, 3, 64, 64)

    with torch.no_grad():
        eager_detections = model(images)
    assert eager_detections.shape == (1, expected_num_detections, 7)

    model.to_onnx(
        output_path,
        images,
        input_names=["images"],
        output_names=["detections"],
        opset_version=18,
        dynamo=True,
        external_data=False,
        dynamic_shapes={"images": {2: torch.export.Dim("height", min=32), 3: torch.export.Dim("width", min=32)}},
    )

    assert output_path.is_file()
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    assert onnx_model.graph.input[0].name == "images"
    image_shape = onnx_model.graph.input[0].type.tensor_type.shape.dim
    assert image_shape[2].dim_param == "height"
    assert image_shape[3].dim_param == "width"
    assert [output.name for output in onnx_model.graph.output] == ["detections"]
    output_shape = onnx_model.graph.output[0].type.tensor_type.shape.dim
    assert output_shape[2].dim_value == 7

    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    (exported_detections,) = session.run(["detections"], {"images": images.numpy()})

    torch.testing.assert_close(torch.from_numpy(exported_detections), eager_detections, rtol=1e-4, atol=1e-4)

    resized_images = torch.rand(1, 3, 96, 128)
    with torch.no_grad():
        resized_detections = model(resized_images)
    (exported_resized_detections,) = session.run(["detections"], {"images": resized_images.numpy()})
    torch.testing.assert_close(torch.from_numpy(exported_resized_detections), resized_detections, rtol=1e-4, atol=1e-4)
