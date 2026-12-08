"""Train a compact 3-class CNN for the Raspberry Pi rover.

Usage (on Windows laptop, after copying real run_* folders from Pi):
  python train_cnn.py --data "C:\\Users\\YOU\\Autonomous_Rover\\data\\raw"

Dependencies: torch, numpy, opencv-python, onnx.
Output: rover_cnn.onnx, rover_cnn.pt, model_info.json, training_results.json.
Use only real driving runs, never stationary controller test recordings.
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

LABELS = ["FORWARD", "LEFT", "RIGHT"]
LABEL_TO_ID = {name: index for index, name in enumerate(LABELS)}
WIDTH, HEIGHT = 128, 96
CROP_TOP = 0.20  # Discard the top 20% of the frame, keep the nearby track.


class RoverDataset(Dataset):
    def __init__(self, rows, augment=False):
        self.rows = rows
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        filename, label, _run = self.rows[index]
        frame = cv2.imread(str(filename), cv2.IMREAD_COLOR)
        if frame is None:
            raise OSError(f"Cannot read image: {filename}")
        # Keep the same BGR channel order as OpenCV's imread and the Pi's
        # RGB888 Picamera2 capture arrays passed to cv2.imencode in collect_data.py.
        top = int(frame.shape[0] * CROP_TOP)
        frame = frame[top:, :, :]
        frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        frame = frame.astype(np.float32) / 255.0
        if self.augment:
            # Gentle lighting changes only: mirror/shift could change LEFT/RIGHT labels.
            frame = np.clip(frame * random.uniform(0.85, 1.15), 0.0, 1.0)
        image = torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1)))
        return image, LABEL_TO_ID[label]


class RoverCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(48 * 3 * 4, 64), nn.ReLU(inplace=True),
            nn.Linear(64, len(LABELS)),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def load_samples(root, excluded):
    rows = []
    counts = Counter()
    for csv_path in sorted(root.glob("run_*/labels.csv")):
        run = csv_path.parent.name
        if run in excluded:
            print(f"Excluding run: {run}")
            continue
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for item in reader:
                label = (item.get("label") or "").strip().upper()
                rel_path = (item.get("filename") or "").strip()
                image_path = csv_path.parent / rel_path
                if label not in LABEL_TO_ID or not image_path.is_file():
                    continue
                rows.append((image_path, label, run))
                counts[label] += 1
    return rows, counts


def split_rows(rows, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for item in rows:
        groups[item[2]].append(item)
    runs = list(groups)
    rng.shuffle(runs)
    if len(runs) >= 3:
        n_test = max(1, int(round(len(runs) * 0.15)))
        n_val = max(1, int(round(len(runs) * 0.15)))
        test_runs = set(runs[:n_test])
        val_runs = set(runs[n_test:n_test + n_val])
        train_runs = set(runs[n_test + n_val:])
        train = [x for x in rows if x[2] in train_runs]
        val = [x for x in rows if x[2] in val_runs]
        test = [x for x in rows if x[2] in test_runs]
        print("Split by complete recording runs (reduces adjacent-frame leakage).")
        print("Train runs:", sorted(train_runs))
        print("Validation runs:", sorted(val_runs))
        print("Test runs:", sorted(test_runs))
    else:
        # First prototype only: image-level splitting is optimistic because
        # adjacent frames are nearly identical. Prefer >=3 recording runs.
        print("WARNING: Fewer than 3 runs. Image-level split risks data leakage.")
        shuffled = rows[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        train_end = max(1, int(n * 0.70))
        val_end = max(train_end + 1, int(n * 0.85))
        train, val, test = (shuffled[:train_end], shuffled[train_end:val_end],
                            shuffled[val_end:])
    if not train or not val or not test:
        raise RuntimeError("Not enough recorded images/runs to create train, validation, and test splits.")
    for name, subset in [("Train", train), ("Validation", val), ("Test", test)]:
        print(f"{name}: {len(subset)} images; labels: {dict(Counter(x[1] for x in subset))}")
    return train, val, test


def evaluate(model, loader, loss_fn, device):
    model.eval()
    loss_sum, total, correct = 0.0, 0, 0
    confusion = np.zeros((3, 3), dtype=np.int64)
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            scores = model(images)
            loss = loss_fn(scores, labels)
            predictions = scores.argmax(dim=1)
            count = len(labels)
            loss_sum += float(loss.item()) * count
            total += count
            correct += int((predictions == labels).sum().item())
            for truth, pred in zip(labels.cpu().tolist(), predictions.cpu().tolist()):
                confusion[truth, pred] += 1
    return loss_sum / total, correct / total, confusion.tolist()


def main():
    parser = argparse.ArgumentParser(description="Train the Raspberry Pi rover CNN")
    parser.add_argument("--data", type=Path, required=True,
                        help="Path containing run_*/labels.csv and images folders")
    parser.add_argument("--output", type=Path, default=Path("rover_model"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--exclude-run", action="append", default=[],
                        help="Name of a stationary test run to skip; can repeat")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    root = args.data.expanduser().resolve()
    rows, counts = load_samples(root, set(args.exclude_run))
    print("Data folder:", root)
    print("Total images:", len(rows), "Class counts:", dict(counts))
    if len(rows) < 90 or any(counts[label] < 15 for label in LABELS):
        raise RuntimeError("Need real training runs with at least ~90 total images and 15 per class; aim for 500+ varied frames.")
    train_rows, val_rows, test_rows = split_rows(rows, args.seed)

    train_loader = DataLoader(RoverDataset(train_rows, augment=True), batch_size=args.batch_size,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(RoverDataset(val_rows), batch_size=args.batch_size,
                            shuffle=False, num_workers=0)
    test_loader = DataLoader(RoverDataset(test_rows), batch_size=args.batch_size,
                             shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training on:", device)
    model = RoverCNN().to(device)
    train_class_counts = Counter(x[1] for x in train_rows)
    weights = [len(train_rows) / (3 * max(1, train_class_counts[label])) for label in LABELS]
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_val = float("inf")
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        seen, correct, running_loss = 0, 0, 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            scores = model(images)
            loss = loss_fn(scores, labels)
            loss.backward()
            optimizer.step()
            n = len(labels)
            running_loss += float(loss.item()) * n
            seen += n
            correct += int((scores.argmax(1) == labels).sum().item())
        val_loss, val_acc, _ = evaluate(model, val_loader, loss_fn, device)
        row = {"epoch": epoch, "train_loss": round(running_loss / seen, 4),
               "train_accuracy": round(correct / seen, 4),
               "validation_loss": round(val_loss, 4),
               "validation_accuracy": round(val_acc, 4)}
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} | train acc {correct/seen:.1%} "
              f"| val acc {val_acc:.1%} | val loss {val_loss:.4f}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    test_loss, test_acc, confusion = evaluate(model, test_loader, loss_fn, device)
    print("Held-out test accuracy:", f"{test_acc:.1%}")
    print("Confusion matrix rows=actual, columns=predicted, order FORWARD LEFT RIGHT:")
    for row in confusion:
        print(" ", row)

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "labels": LABELS,
                "input_size": [WIDTH, HEIGHT], "crop_top": CROP_TOP},
               output / "rover_cnn.pt")
    info = {"labels": LABELS, "input_width": WIDTH, "input_height": HEIGHT,
            "crop_top_fraction": CROP_TOP, "channel_order": "BGR",
            "pixel_scale": "0_to_1", "model": "rover_cnn.onnx"}
    (output / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (output / "training_results.json").write_text(
        json.dumps({"total_images": len(rows), "class_counts": dict(counts),
                    "test_accuracy": test_acc, "test_loss": test_loss,
                    "confusion_matrix": confusion, "history": history}, indent=2),
        encoding="utf-8")

    # ONNX can be loaded by OpenCV DNN on the Pi, so PyTorch isn't required there.
    try:
        cpu_model = model.cpu()
        dummy = torch.zeros(1, 3, HEIGHT, WIDTH)
        torch.onnx.export(cpu_model, dummy, str(output / "rover_cnn.onnx"),
                          input_names=["image"], output_names=["scores"],
                          opset_version=12, dynamo=False)
        print("Saved OpenCV-compatible ONNX model:", output / "rover_cnn.onnx")
    except Exception as exc:
        print("WARNING: ONNX export failed. PyTorch weights were saved.")
        print("Try: python -m pip install onnx")
        print("Export error:", exc)
    print("Saved model artifacts to:", output)
    print("REMINDER: Stationary test images must NOT be used as actual training data.")


if __name__ == "__main__":
    main()
