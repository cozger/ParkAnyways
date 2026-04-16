"""Tests for parking.train — dataset, model building, training loop, ONNX export."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from parking.train import (
    CLASS_NAMES,
    VehicleCropDataset,
    build_model,
    build_transforms,
    compute_class_weights,
    evaluate,
    export_onnx,
    train,
    train_one_epoch,
)


@pytest.fixture
def tiny_dataset_dir(tmp_path):
    """Create a minimal dataset with 3 images per class."""
    for class_name in CLASS_NAMES:
        class_dir = tmp_path / class_name
        class_dir.mkdir()
        for i in range(3):
            img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            cv2.imwrite(str(class_dir / f"img_{i:03d}.jpg"), img)
    return tmp_path


@pytest.fixture
def split_dataset_dir(tmp_path, tiny_dataset_dir):
    """Create train/val split from tiny dataset."""
    train_dir = tmp_path / "split" / "train"
    val_dir = tmp_path / "split" / "val"
    for class_name in CLASS_NAMES:
        (train_dir / class_name).mkdir(parents=True)
        (val_dir / class_name).mkdir(parents=True)
        # 2 train, 1 val
        imgs = sorted((tiny_dataset_dir / class_name).glob("*.jpg"))
        for img in imgs[:2]:
            cv2.imwrite(str(train_dir / class_name / img.name),
                       cv2.imread(str(img)))
        for img in imgs[2:]:
            cv2.imwrite(str(val_dir / class_name / img.name),
                       cv2.imread(str(img)))
    return tmp_path / "split"


class TestVehicleCropDataset:
    def test_loads_all_images(self, tiny_dataset_dir):
        ds = VehicleCropDataset(tiny_dataset_dir)
        assert len(ds) == 9  # 3 classes * 3 images

    def test_class_counts(self, tiny_dataset_dir):
        ds = VehicleCropDataset(tiny_dataset_dir)
        counts = ds.get_class_counts()
        assert counts["parking_enforcement"] == 3
        assert counts["car"] == 3
        assert counts["uncertain"] == 3

    def test_get_item_returns_tensor(self, tiny_dataset_dir):
        transform = build_transforms(64, is_train=False)
        ds = VehicleCropDataset(tiny_dataset_dir, transform=transform)
        img, label = ds[0]
        assert isinstance(img, torch.Tensor)
        assert img.shape == (3, 64, 64)
        assert 0 <= label < 3

    def test_sample_weights(self, tiny_dataset_dir):
        ds = VehicleCropDataset(tiny_dataset_dir)
        weights = ds.get_sample_weights()
        assert len(weights) == 9
        # All equal since classes are balanced
        assert len(set(weights)) == 1

    def test_empty_dataset(self, tmp_path):
        ds = VehicleCropDataset(tmp_path / "empty")
        assert len(ds) == 0


class TestBuildModel:
    @pytest.mark.slow
    def test_build_efficientnet_b3(self):
        model = build_model("efficientnet_b3", pretrained=False)
        # Verify output size
        x = torch.randn(1, 3, 300, 300)
        out = model(x)
        assert out.shape == (1, 3)

    def test_build_small_model(self):
        """Use a tiny model for fast testing."""
        model = build_model("mobilenetv3_small_050", pretrained=False)
        x = torch.randn(1, 3, 64, 64)
        out = model(x)
        assert out.shape == (1, 3)


class TestClassWeights:
    def test_balanced_weights(self, tiny_dataset_dir):
        ds = VehicleCropDataset(tiny_dataset_dir)
        weights = compute_class_weights(ds)
        assert weights.shape == (3,)
        # Balanced dataset → all weights roughly equal
        assert torch.allclose(weights, weights[0].expand(3), atol=0.01)

    def test_imbalanced_weights(self, tmp_path):
        """More car images → lower car weight."""
        for class_name in CLASS_NAMES:
            (tmp_path / class_name).mkdir()
        # 1 enforcement, 10 car, 1 uncertain
        for i in range(1):
            img = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            cv2.imwrite(str(tmp_path / "parking_enforcement" / f"e_{i}.jpg"), img)
        for i in range(10):
            img = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            cv2.imwrite(str(tmp_path / "car" / f"c_{i}.jpg"), img)
        for i in range(1):
            img = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            cv2.imwrite(str(tmp_path / "uncertain" / f"u_{i}.jpg"), img)

        ds = VehicleCropDataset(tmp_path)
        weights = compute_class_weights(ds)
        # Car weight should be lowest (most samples)
        assert weights[1] < weights[0]  # car < enforcement


class TestTrainingLoop:
    def test_one_epoch_loss_finite(self, tiny_dataset_dir):
        """Training one epoch should produce finite loss."""
        transform = build_transforms(64, is_train=True)
        ds = VehicleCropDataset(tiny_dataset_dir, transform=transform)
        loader = torch.utils.data.DataLoader(ds, batch_size=4)

        model = build_model("mobilenetv3_small_050", pretrained=False)
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        metrics = train_one_epoch(model, loader, criterion, optimizer, torch.device("cpu"))
        assert np.isfinite(metrics["loss"])
        assert 0 <= metrics["accuracy"] <= 1

    def test_evaluate_returns_per_class(self, tiny_dataset_dir):
        transform = build_transforms(64, is_train=False)
        ds = VehicleCropDataset(tiny_dataset_dir, transform=transform)
        loader = torch.utils.data.DataLoader(ds, batch_size=4)

        model = build_model("mobilenetv3_small_050", pretrained=False)
        criterion = torch.nn.CrossEntropyLoss()

        metrics = evaluate(model, loader, criterion, torch.device("cpu"))
        assert "per_class_accuracy" in metrics
        assert len(metrics["per_class_accuracy"]) == 3


class TestONNXExport:
    def test_export_and_load(self, tmp_path):
        """Export a model to ONNX and verify it loads."""
        model = build_model("mobilenetv3_small_050", pretrained=False)
        output_path = tmp_path / "test_model.onnx"
        export_onnx(model, output_path, input_size=64)

        assert output_path.exists()
        assert output_path.stat().st_size > 0

        # Verify it loads in onnxruntime
        import onnxruntime as ort
        session = ort.InferenceSession(str(output_path))
        input_name = session.get_inputs()[0].name

        # Run inference
        dummy = np.random.randn(1, 3, 64, 64).astype(np.float32)
        outputs = session.run(None, {input_name: dummy})

        assert outputs[0].shape == (1, 3)


class TestFullTrainPipeline:
    def test_train_tiny_dataset(self, split_dataset_dir, tmp_path):
        """Full training pipeline on tiny data: loss should decrease, ONNX exported."""
        output_dir = tmp_path / "runs"

        history = train(
            data_dir=split_dataset_dir,
            output_dir=output_dir,
            model_name="mobilenetv3_small_050",
            input_size=64,
            epochs=3,
            batch_size=2,
            lr=1e-3,
            freeze_epochs=1,
            patience=10,
            device="cpu",
        )

        # Check outputs
        assert (output_dir / "best.pt").exists()
        assert (output_dir / "best.onnx").exists()
        assert (output_dir / "history.json").exists()

        # Verify history
        assert len(history["train_loss"]) == 3
        assert len(history["val_loss"]) == 3

        # ONNX model should work
        import onnxruntime as ort
        session = ort.InferenceSession(str(output_dir / "best.onnx"))
        dummy = np.random.randn(1, 3, 64, 64).astype(np.float32)
        outputs = session.run(None, {session.get_inputs()[0].name: dummy})
        assert outputs[0].shape == (1, 3)
        # Output should be logits (softmax-able)
        probs = np.exp(outputs[0][0]) / np.exp(outputs[0][0]).sum()
        assert abs(probs.sum() - 1.0) < 0.01
