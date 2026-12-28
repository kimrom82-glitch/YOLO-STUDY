"""로컬 YOLO 웹 서비스: 사진 한 장을 두 모델 x 두 conf로 추론하고 결과를 저장한다.

웹 서버:  python app.py               -> http://127.0.0.1:5000
명령줄:   python app.py 사진.jpg      -> 서버 없이 추론하고 저장만 한다
"""
import os

os.environ.setdefault("YOLO_OFFLINE", "true")  # 사용 통계 전송과 자동 다운로드를 막는다

import hashlib
import io
import json
import platform
import re
import shutil
import sys
import threading
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pillow_heif
from flask import Flask, jsonify, request, send_file, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

import heif_unci

pillow_heif.register_heif_opener()  # HEIC/HEIF 사진 지원

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "yolo"
HOST, PORT = "127.0.0.1", 5000
IMGSZ, DEVICE, CONFS = 640, "cpu", (0.25, 0.50)
MODEL_FILES = {"detect": "yolo26n.pt", "segment": "yolo26n-seg.pt"}
CODE_FILES = ("app.py", "heif_unci.py", "index.html", "requirements.txt", "start.bat")
PACKAGES = ("ultralytics", "torch", "torchvision", "opencv-python", "numpy", "pillow", "pillow-heif", "flask")

MODELS = {key: YOLO(ROOT / "models" / name) for key, name in MODEL_FILES.items()}
LOCK = threading.Lock()  # 모델 객체는 동시 추론에 안전하지 않다


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


MODEL_INFO = {
    key: {
        "file": f"models/{name}",
        "task": MODELS[key].task,
        "bytes": (ROOT / "models" / name).stat().st_size,
        "sha256": sha256((ROOT / "models" / name).read_bytes()),
        "trained_with_ultralytics": (MODELS[key].ckpt or {}).get("version"),
    }
    for key, name in MODEL_FILES.items()
}


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def predict(key: str, conf: float, bgr: np.ndarray, run_dir: Path) -> dict:
    """모델 하나를 conf 하나로 실행하고 이미지, JSON, 마스크를 저장한다."""
    tag = f"{key}_conf{round(conf * 100):03d}"
    started = time.perf_counter()
    # retina_masks: 마스크를 원본 해상도로 돌려받는다 (박스 모델에는 영향 없음)
    result = MODELS[key].predict(
        bgr, imgsz=IMGSZ, device=DEVICE, conf=conf, retina_masks=True, verbose=False
    )[0]
    elapsed = round((time.perf_counter() - started) * 1000)

    image_name = f"{tag}.jpg"
    Image.fromarray(result.plot()[..., ::-1]).save(run_dir / image_name, quality=90)

    objects = []
    for i, box in enumerate(result.boxes):
        class_id = int(box.cls)
        objects.append({
            "id": i,
            "class_id": class_id,
            "class": result.names[class_id],
            "score": round(float(box.conf), 4),
            "box_xyxy": [round(v, 1) for v in box.xyxy[0].tolist()],
        })

    combined = None
    if key == "segment":
        mask_dir = run_dir / "masks"
        mask_dir.mkdir(exist_ok=True)
        union = np.zeros(bgr.shape[:2], bool)
        if result.masks is not None:
            for obj, mask in zip(objects, result.masks.data.cpu().numpy() > 0.5):
                name = re.sub(r"\W+", "-", obj["class"])
                obj["mask"] = f"masks/{tag}_{obj['id']:02d}_{name}.png"
                obj["mask_area_px"] = int(mask.sum())
                Image.fromarray(mask.astype(np.uint8) * 255).save(run_dir / obj["mask"])
                union |= mask
        combined = f"masks/{tag}_all.png"
        Image.fromarray(union.astype(np.uint8) * 255).save(run_dir / combined)

    json_name = f"{tag}.json"
    write_json(run_dir / json_name, {
        "model": MODEL_FILES[key], "imgsz": IMGSZ, "device": DEVICE, "conf": conf,
        "image_width": bgr.shape[1], "image_height": bgr.shape[0],
        "box_format": "xyxy, 원본 사진(회전 보정 후) 픽셀 좌표", "objects": objects,
    })
    return {"model": key, "conf": conf, "elapsed_ms": elapsed, "count": len(objects),
            "image": image_name, "json": json_name, "combined_mask": combined, "objects": objects}


def load_image(data: bytes) -> tuple[Image.Image, str]:
    """RGB 이미지와 실제 파일 형식을 돌려준다. 확장자가 아니라 내용으로 판단한다."""
    image = Image.open(io.BytesIO(data))
    try:
        return ImageOps.exif_transpose(image).convert("RGB"), image.format
    except SyntaxError:  # pillow-heif가 풀지 못하는 무압축 HEIF
        if image.format != "HEIF":
            raise
        return heif_unci.decode(data), "HEIF (unci)"


def analyze(data: bytes, filename: str) -> dict:
    image, image_format = load_image(data)
    bgr = np.ascontiguousarray(np.asarray(image)[..., ::-1])
    started = datetime.now().astimezone()
    run_id = started.strftime("%Y%m%d_%H%M%S_%f")[:-3]
    run_dir = OUT / run_id
    run_dir.mkdir(parents=True)

    suffix = Path(filename).suffix.lower()
    input_name = "input" + (suffix if re.fullmatch(r"\.\w{1,5}", suffix) else ".img")
    (run_dir / input_name).write_bytes(data)
    (run_dir / "code").mkdir()
    for name in CODE_FILES:
        shutil.copy2(ROOT / name, run_dir / "code" / name)

    with LOCK:
        results = [predict(key, conf, bgr, run_dir) for key in MODELS for conf in CONFS]

    manifest = {
        "run_id": run_id,
        "created_at": started.isoformat(timespec="seconds"),
        "run_dir": f"outputs/yolo/{run_id}",
        "input": {"original_name": filename, "saved_as": input_name, "format": image_format, "bytes": len(data),
                  "sha256": sha256(data), "width": image.width, "height": image.height},
        "models": MODEL_INFO,
        "packages": {"python": platform.python_version(), **{p: version(p) for p in PACKAGES}},
        "location": {"project_dir": str(ROOT), "python": sys.executable,
                     "os": platform.platform(), "runs_on": "로컬 PC (외부 전송 없음)"},
        "settings": {"imgsz": IMGSZ, "device": DEVICE, "conf": list(CONFS), "retina_masks": True},
        "results": [{k: v for k, v in r.items() if k != "objects"} for r in results],
        "code": [f"code/{name}" for name in CODE_FILES],
    }
    write_json(run_dir / "manifest.json", manifest)
    write_json(OUT / "manifest.json", manifest)  # 가장 최근 실행의 사본
    return {"manifest": manifest, "results": results}


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024


@app.after_request
def no_cache(response):
    response.headers["Cache-Control"] = "no-store"  # 사진이 브라우저 캐시에 남지 않게 한다
    if request.path == "/":
        response.headers["Clear-Site-Data"] = '"cache"'
    return response


@app.get("/")
def index():
    return send_file(ROOT / "index.html")


@app.post("/api/analyze")
def api_analyze():
    upload = request.files.get("image")
    if not upload or not upload.filename:
        return jsonify(error="사진 파일을 선택해 주세요."), 400
    try:
        return jsonify(analyze(upload.read(), upload.filename))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        app.logger.warning("입력 처리 실패: %s", exc)
        return jsonify(error="사진을 읽거나 저장하지 못했습니다. JPG, PNG, WEBP, HEIC 파일인지 확인해 주세요."), 400


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="파일이 너무 큽니다. 50MB 이하만 가능합니다."), 413


@app.get("/outputs/<path:name>")
def outputs(name):
    return send_from_directory(OUT, name)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        source = Path(sys.argv[1])
        print(json.dumps(analyze(source.read_bytes(), source.name)["manifest"], ensure_ascii=False, indent=2))
    else:
        app.run(HOST, PORT)
