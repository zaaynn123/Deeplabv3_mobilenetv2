"""CPU tests on synthetic images; no dataset download or GPU needed."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

import evaluate as evaluate_script
import predict as predict_script
import train as train_script
from deeplab import IGNORE_INDEX, NUM_CLASSES, build_model, load_checkpoint, save_checkpoint
from deeplab.data import SegmentationDataset, convert_label, eval_transform, train_transform
from deeplab.engine import build_loss
from deeplab.metrics import ConfusionMatrix


def make_record(height=64, width=128, seed=0):
    """Image with horizontal bands; each band has one dataset label (1-11),
    plus an unlabelled (0) strip at the bottom."""
    rng = np.random.default_rng(seed)
    label = np.zeros((height, width), dtype=np.uint8)
    band = height // 8
    for i in range(7):
        label[i * band : (i + 1) * band] = rng.integers(1, NUM_CLASSES + 1)
    image = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    image[label > 0] = (label[label > 0, None] * 20).astype(np.uint8)
    return {"image": Image.fromarray(image), "label": Image.fromarray(label)}


def test_convert_label_shifts_classes_and_ignores_unlabelled():
    label = np.array([[0, 1, 11, 12, 255]], dtype=np.uint8)
    assert convert_label(label).tolist() == [[IGNORE_INDEX, 0, 10, IGNORE_INDEX, IGNORE_INDEX]]


def test_train_transform_pads_mask_with_ignore_index():
    record = make_record(height=64, width=128)
    data = SegmentationDataset([record], train_transform(base_size=(64, 128), crop=256))
    image, mask = data[0]
    assert image.shape == (3, 256, 256)
    assert mask.shape == (256, 256)
    assert mask.dtype == torch.long
    assert (mask == IGNORE_INDEX).any()  # padding is ignored, not class 0
    assert set(mask.unique().tolist()) <= set(range(NUM_CLASSES)) | {IGNORE_INDEX}


def test_eval_transform_keeps_aspect_ratio():
    data = SegmentationDataset([make_record()], eval_transform(base_size=(64, 128)))
    image, mask = data[0]
    assert image.shape == (3, 64, 128)
    assert mask.shape == (64, 128)


def test_confusion_matrix_miou():
    target = torch.tensor([[0, 0, 1, 1, IGNORE_INDEX]])
    prediction = torch.tensor([[0, 1, 1, 1, 0]])
    cm = ConfusionMatrix(num_classes=2)
    cm.update(prediction, target)
    result = cm.compute()
    # class 0: TP 1, union 2 -> 0.5; class 1: TP 2, union 3 -> 2/3
    assert result["per_class_iou"]["road"] == pytest.approx(0.5)
    assert result["per_class_iou"]["sidewalk"] == pytest.approx(2 / 3)
    assert result["mIoU"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert result["pixel_accuracy"] == pytest.approx(3 / 4)


def test_model_output_shape():
    model = build_model(encoder_weights=None).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 64, 128))
    assert out.shape == (1, NUM_CLASSES, 64, 128)


def test_resumed_optimizer_updates_the_loaded_model(tmp_path):
    """Regression test: the original notebook replaced the model after
    creating the optimizer, so training never changed the loaded model."""
    torch.manual_seed(0)
    model = build_model(encoder_weights=None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    save_checkpoint(tmp_path / "ckpt.pth", model, optimizer, epoch=3)

    resumed = build_model(encoder_weights=None)
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
    state = load_checkpoint(tmp_path / "ckpt.pth", resumed, resumed_optimizer)
    assert state["epoch"] == 3
    for a, b in zip(model.state_dict().values(), resumed.state_dict().values(), strict=True):
        assert torch.equal(a, b)

    before = [p.detach().clone() for p in resumed.parameters()]
    images, targets = SegmentationDataset([make_record()], eval_transform((64, 128)))[0]
    resumed.train()
    loss = build_loss("dice")(resumed(torch.stack([images, images])), torch.stack([targets, targets]))
    loss.backward()
    resumed_optimizer.step()
    changed = any(not torch.equal(p0, p1) for p0, p1 in zip(before, resumed.parameters(), strict=True))
    assert changed


@pytest.mark.parametrize("loss_name", ["dice", "dice_ce"])
def test_loss_decreases_when_overfitting_one_batch(loss_name):
    torch.manual_seed(0)
    model = build_model(encoder_weights=None)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = build_loss(loss_name)
    data = SegmentationDataset([make_record(seed=1), make_record(seed=2)], eval_transform((64, 128)))
    images = torch.stack([data[0][0], data[1][0]])
    targets = torch.stack([data[0][1], data[1][1]])

    model.train()
    losses = []
    for _ in range(15):
        optimizer.zero_grad()
        loss = loss_fn(model(images), targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


@pytest.fixture
def synthetic_splits(monkeypatch):
    records = [make_record(height=128, width=256, seed=i) for i in range(4)]

    def fake_load_split(split, limit=None, start=0):
        return records[: limit or len(records)]

    for module in (train_script, evaluate_script):
        monkeypatch.setattr(module, "load_split", fake_load_split)
    return records


def test_train_resume_evaluate_predict_end_to_end(tmp_path, synthetic_splits, monkeypatch):
    monkeypatch.setattr(train_script, "eval_transform", lambda: eval_transform((128, 256)))
    monkeypatch.setattr(evaluate_script, "eval_transform", lambda: eval_transform((128, 256)))
    monkeypatch.setattr(predict_script, "eval_transform", lambda: eval_transform((128, 256)))
    out = tmp_path / "ckpt"
    common = ["--no-pretrained", "--batch-size", "2", "--crop", "128", "--workers", "0", "--output", str(out)]

    train_script.main(["--epochs", "1", *common])
    assert (out / "last.pth").exists() and (out / "best.pth").exists()

    train_script.main(["--epochs", "2", "--resume", str(out / "last.pth"), *common])
    history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert [h["epoch"] for h in history] == [1, 2]
    assert torch.load(out / "last.pth", weights_only=True)["epoch"] == 2

    evaluate_script.main([str(out / "best.pth"), "--workers", "0", "--json", str(tmp_path / "r.json")])
    assert "mIoU" in json.loads((tmp_path / "r.json").read_text())

    image_path = tmp_path / "street.png"
    synthetic_splits[0]["image"].save(image_path)
    predict_script.main([str(out / "best.pth"), str(image_path), "--output", str(tmp_path / "pred")])
    mask = np.asarray(Image.open(tmp_path / "pred" / "street_mask.png"))
    assert mask.shape == (128, 256, 3)
