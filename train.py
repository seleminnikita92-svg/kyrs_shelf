import json
import os
from pathlib import Path
from shutil import copy2

from PIL import Image
import torch

APP_DIR = Path(__file__).resolve().parent
IMAGE_SIZE = 640


def calc_iou(box1, box2):
    inter_x1 = max(box1[0], box2[0])
    inter_y1 = max(box1[1], box2[1])
    inter_x2 = min(box1[2], box2[2])
    inter_y2 = min(box1[3], box2[3])
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter_area / (area1 + area2 - inter_area + 1e-6)


def evaluate_sizes(model, dataset_dir, confidence=0.40):
    width_errors, height_errors = [], []
    matched_count = 0

    for image_path in sorted((dataset_dir / "images" / "test").glob("*")):
        label_path = dataset_dir / "labels" / "test" / (image_path.stem + ".txt")
        if not label_path.exists():
            continue

        with Image.open(image_path) as img:
            image_width, image_height = img.size

        true_boxes = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                cx, cy, bw, bh = map(float, parts[1:])
                true_boxes.append([
                    (cx - bw / 2) * image_width,
                    (cy - bh / 2) * image_height,
                    (cx + bw / 2) * image_width,
                    (cy + bh / 2) * image_height,
                ])

        pred = model.predict(str(image_path), imgsz=IMAGE_SIZE, conf=confidence, iou=0.45, verbose=False)[0]
        pred_boxes = pred.boxes.xyxy.cpu().tolist() if pred.boxes is not None else []

        used_true = set()
        for pred_box in pred_boxes:
            best_iou, best_index = 0.0, -1
            for index, true_box in enumerate(true_boxes):
                if index in used_true:
                    continue
                iou = calc_iou(pred_box, true_box)
                if iou > best_iou:
                    best_iou, best_index = iou, index

            if best_iou >= 0.50:
                used_true.add(best_index)
                matched_count += 1
                true_box = true_boxes[best_index]
                pred_w, pred_h = pred_box[2] - pred_box[0], pred_box[3] - pred_box[1]
                true_w, true_h = true_box[2] - true_box[0], true_box[3] - true_box[1]
                width_errors.append(abs(pred_w - true_w))
                height_errors.append(abs(pred_h - true_h))

    return {
        "matched_objects": matched_count,
        "mae_width_px": round(sum(width_errors) / len(width_errors), 2) if width_errors else 0.0,
        "mae_height_px": round(sum(height_errors) / len(height_errors), 2) if height_errors else 0.0,
    }


if __name__ == "__main__":
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(APP_DIR / "runs" / "settings"))
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    batch_size = 16 if torch.cuda.is_available() else 4

    model = YOLO(APP_DIR / "weights" / "yolo26n.pt")
    model.train(
        data=str(APP_DIR / "dataset" / "data.yaml"),
        imgsz=IMAGE_SIZE,
        batch=batch_size,
        epochs=45,
        device=device,
        workers=0,
        plots=True,
        seed=42,
        degrees=10.0,
        scale=0.5,
        mosaic=0.4,
        hsv_v=0.4,
        project=str(APP_DIR / "runs"),
        name="empty_shelf",
        exist_ok=True,
    )

    best_weights = Path(model.trainer.best)
    best_model = YOLO(best_weights)
    val_result = best_model.val(
        data=str(APP_DIR / "dataset" / "data.yaml"),
        imgsz=IMAGE_SIZE,
        batch=batch_size,
        device=device,
        workers=0,
        split="test",
        project=str(APP_DIR / "runs"),
        name="empty_shelf_test",
        exist_ok=True,
    )

    metrics = {
        "mAP50": round(float(val_result.box.map50), 4),
        "precision": round(float(val_result.box.mp), 4),
        "recall": round(float(val_result.box.mr), 4),
        "sizes": evaluate_sizes(best_model, APP_DIR / "dataset"),
    }
    (APP_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(metrics)

    copy2(best_weights, APP_DIR / "weights" / "best.pt")
    onnx_path = Path(best_model.export(format="onnx", imgsz=IMAGE_SIZE, simplify=False))
    copy2(onnx_path, APP_DIR / "weights" / "best.onnx")
