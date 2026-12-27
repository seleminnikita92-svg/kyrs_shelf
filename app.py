import base64
from io import BytesIO
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont, ImageOps
import uvicorn

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "weights" / "best.onnx"

session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
input_size = int(session.get_inputs()[0].shape[2])

app = FastAPI(title="Детектирование и оценка размеров пустых участков полок", docs_url=None)
app.mount("/swagger", StaticFiles(directory=APP_DIR / "templates" / "swagger"), name="swagger")


def make_input(photo):
    image_width, image_height = photo.size
    ratio = min(input_size / image_width, input_size / image_height)
    scaled_width = int(round(image_width * ratio))
    scaled_height = int(round(image_height * ratio))
    resized = photo.resize((scaled_width, scaled_height), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (input_size, input_size), (114, 114, 114))
    pad_x = (input_size - scaled_width) // 2
    pad_y = (input_size - scaled_height) // 2
    canvas.paste(resized, (pad_x, pad_y))

    tensor = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    return np.expand_dims(tensor, axis=0), ratio, pad_x, pad_y


def nms(boxes, scores, iou_limit=0.45):
    keep = []
    order = scores.argsort()[::-1]
    while len(order) > 0:
        best = int(order[0])
        keep.append(best)
        if len(order) == 1:
            break
        rest = order[1:]
        inter_x1 = np.maximum(boxes[best, 0], boxes[rest, 0])
        inter_y1 = np.maximum(boxes[best, 1], boxes[rest, 1])
        inter_x2 = np.minimum(boxes[best, 2], boxes[rest, 2])
        inter_y2 = np.minimum(boxes[best, 3], boxes[rest, 3])
        inter_area = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)
        area_best = (boxes[best, 2] - boxes[best, 0]) * (boxes[best, 3] - boxes[best, 1])
        area_rest = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter_area / (area_best + area_rest - inter_area + 1e-6)
        order = rest[iou <= iou_limit]
    return keep


def run_model(photo, threshold):
    tensor, ratio, pad_x, pad_y = make_input(photo)
    output = session.run(None, {input_name: tensor})[0][0].T

    scores = output[:, 4:].max(axis=1)
    good = scores >= threshold
    if not np.any(good):
        return []

    output = output[good]
    scores = scores[good]

    center_x, center_y, box_w, box_h = output[:, 0], output[:, 1], output[:, 2], output[:, 3]
    x1 = (center_x - box_w / 2.0 - pad_x) / ratio
    y1 = (center_y - box_h / 2.0 - pad_y) / ratio
    x2 = (center_x + box_w / 2.0 - pad_x) / ratio
    y2 = (center_y + box_h / 2.0 - pad_y) / ratio
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    image_width, image_height = photo.size
    found = []
    for index in nms(boxes, scores):
        bx1 = max(0, min(image_width, int(round(float(boxes[index, 0])))))
        by1 = max(0, min(image_height, int(round(float(boxes[index, 1])))))
        bx2 = max(0, min(image_width, int(round(float(boxes[index, 2])))))
        by2 = max(0, min(image_height, int(round(float(boxes[index, 3])))))
        if bx2 > bx1 and by2 > by1:
            found.append((bx1, by1, bx2, by2, round(float(scores[index]), 3)))
    return found


@app.get("/")
def index():
    return FileResponse(APP_DIR / "templates" / "index.html")


@app.get("/docs", include_in_schema=False)
def docs():
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title=f"{app.title} — API",
        swagger_js_url="/swagger/swagger-ui-bundle.js",
        swagger_css_url="/swagger/swagger-ui.css",
    )


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    confidence: float = Query(0.40, ge=0.05, le=0.95),
    shelf_width_cm: float = Query(100.0, gt=10.0, le=1000.0),
    cm_per_px: float = Query(0.0, ge=0.0, le=5.0),
):
    content = await file.read()
    try:
        with Image.open(BytesIO(content), formats=("JPEG", "PNG", "WEBP")) as img:
            photo = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        raise HTTPException(400, "Нужно фото в формате JPG, PNG или WEBP")

    image_width, image_height = photo.size
    image_area = float(image_width * image_height)
    scale_cm_per_px = cm_per_px if cm_per_px > 0 else shelf_width_cm / image_width
    calibration_mode = "reference" if cm_per_px > 0 else "shelf_width"

    found = run_model(photo, confidence)
    detections = []
    total_area_px = 0

    for x1, y1, x2, y2, score in found:
        width_px = x2 - x1
        height_px = y2 - y1
        area_px = width_px * height_px
        width_cm = round(width_px * scale_cm_per_px, 1)
        height_cm = round(height_px * scale_cm_per_px, 1)
        total_area_px += area_px
        detections.append({
            "bbox": [x1, y1, x2, y2],
            "confidence": score,
            "width_px": width_px,
            "height_px": height_px,
            "area_px2": area_px,
            "width_cm": width_cm,
            "height_cm": height_cm,
            "area_cm2": round(width_cm * height_cm, 1),
            "frame_share_pct": round(area_px / image_area * 100.0, 2),
        })

    detections.sort(key=lambda item: -item["area_px2"])

    result_image = photo.copy()
    draw = ImageDraw.Draw(result_image)
    line_width = max(3, min(image_width, image_height) // 160)
    font = ImageFont.load_default(size=max(14, min(image_width, image_height) // 36))

    for item_id, item in enumerate(detections, start=1):
        item["id"] = item_id
        x1, y1, x2, y2 = item["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline=(220, 38, 38), width=line_width)
        label = f"#{item_id} {int(item['confidence'] * 100)}% ({item['width_cm']}x{item['height_cm']}cm)"
        box = draw.textbbox((x1, max(0, y1 - font.size - 8)), label, font=font)
        draw.rectangle([box[0] - 4, box[1] - 2, box[2] + 4, box[3] + 4], fill=(220, 38, 38))
        draw.text((box[0], box[1]), label, fill=(255, 255, 255), font=font)

    total_share_pct = round(min(100.0, total_area_px / image_area * 100.0), 2)
    if len(detections) == 0:
        priority = "Норма (полки заполнены)"
    elif total_share_pct >= 15.0 or len(detections) >= 5:
        priority = "Высокий (срочная выкладка)"
    else:
        priority = "Средний (плановая выкладка)"

    buffer = BytesIO()
    result_image.save(buffer, format="JPEG", quality=88)

    return {
        "found": len(detections),
        "priority": priority,
        "image_size": {"width": image_width, "height": image_height},
        "calibration_mode": calibration_mode,
        "cm_per_px": round(scale_cm_per_px, 5),
        "shelf_width_cm": shelf_width_cm,
        "total_gap_area_px2": total_area_px,
        "total_gap_share_pct": total_share_pct,
        "total_gap_area_cm2": round(sum(d["area_cm2"] for d in detections), 1),
        "detections": detections,
        "image": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8001"))
    print(f"Сервер запущен: http://127.0.0.1:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
