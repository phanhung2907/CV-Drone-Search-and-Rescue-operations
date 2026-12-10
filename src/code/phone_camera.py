"""Local USB webcam preview for YOLO26n, A4 localization and OCR."""
import argparse
import json
import sys
import time
from pathlib import Path

from settings import apply_detector_config
from vision import Vision


def preview(cv, camera, engine, all_classes):
    title = "USB camera | Q / Esc to exit"
    tag_title = "Last A4 crop sent to OCR"
    cv.namedWindow(title, cv.WINDOW_NORMAL)
    cv.resizeWindow(title, 960, 540)
    last_ocr = {}
    next_ocr = 0.0
    while True:
        ok, image = camera.read()
        if not ok or image is None:
            raise OSError("Camera stopped delivering frames")
        display = image.copy()
        if engine is not None:
            tracks = list(engine.tracks(image, all_classes=all_classes))
            now = time.monotonic()
            last_ocr = {key: value for key, value in last_ocr.items()
                        if now - value[0] <= 2}
            tags = []
            for track, label, box, score in tracks:
                x1, y1, x2, y2 = box
                tag = engine.tag(image[y1:y2, x1:x2])
                if tag is not None:
                    tags.append((track, tag))
                state = "A4 not found" if tag is None else "A4 found | waiting OCR"
                color = (0, 170, 255)
                if tag is not None and track in last_ocr:
                    result = last_ocr[track][1]
                    state = "A4 found | OCR unclear"
                    if result is not None:
                        number, confidence = result
                        state = f"A4 found | OCR {number:02d} ({confidence:.0%})"
                        color = (0, 210, 0)
                cv.rectangle(display, (x1, y1), (x2-1, y2-1), color, 2)
                cv.putText(display, f"#{track} {label} {score:.0%} | {state}",
                           (x1, max(22, y1-7)), cv.FONT_HERSHEY_SIMPLEX, .6, color, 2)
            if tags and now >= next_ocr:
                track, tag = min(tags, key=lambda item: last_ocr.get(item[0], (0, None))[0])
                result = engine.read(tag)
                last_ocr[track] = (time.monotonic(), result)
                next_ocr = now + .5
                height, width = tag.shape[:2]
                enlarged = cv.resize(tag, (max(1, round(240*width/height)), 240))
                cv.imshow(tag_title, enlarged)
                print(f"Track {track}: A4 crop {width}x{height}, OCR={result}", flush=True)
        cv.imshow(title, display)
        if (cv.waitKey(1) & 0xff) in (ord("q"), 27):
            return
        if cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="venue.yaml")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--camera", type=int, default=1, help="Windows camera index")
    parser.add_argument("--backend", choices=("dshow", "msmf"), default="dshow")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--ocr-model", type=Path)
    parser.add_argument("--class-map", type=Path)
    parser.add_argument("--all-classes", action="store_true", help="Preview generic detector classes too")
    parser.add_argument("--download-ocr", action="store_true", help="Use PaddleOCR official weights if local model is absent")
    parser.add_argument("--preview-only", action="store_true", help="Check camera without model weights")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("--camera must be non-negative")
    if not args.preview_only:
        apply_detector_config(args, args.config)
        if not args.weights.is_file():
            parser.error(f"Detector weights not found: {args.weights}")
        if not args.ocr_model.is_dir() and not args.download_ocr:
            parser.error(f"OCR model directory not found: {args.ocr_model}. Use --download-ocr for the official model.")
    import cv2

    backend = cv2.CAP_DSHOW if args.backend == "dshow" else cv2.CAP_MSMF
    camera = cv2.VideoCapture(args.camera, backend)
    try:
        if not camera.isOpened():
            raise OSError(f"Cannot open camera {args.camera}. Check USB Webcam mode and try another index/backend.")
        engine = None
        if not args.preview_only:
            mapping = (json.loads(args.class_map.read_text(encoding="utf-8-sig"))
                       if args.class_map.is_file() else {})
            ocr_dir = args.ocr_model if args.ocr_model.is_dir() else None
            engine = Vision(args.weights, ocr_dir, mapping, imgsz=args.imgsz)
        preview(cv2, camera, engine, args.all_classes)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
