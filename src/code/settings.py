"""Shared detector settings, with CLI overrides and config-relative paths."""
import json
from pathlib import Path


DEFAULTS = {
    "weights": "models/best_detector.pt",
    "ocr_model": "models/en_PP-OCRv5_mobile_rec",
    "class_map": "custom-classes.json",
    "imgsz": 640,
}


def load_config(path):
    path = Path(path)
    content = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_load(content)
    return json.loads(content)


def apply_detector_config(args, config_path, config=None):
    config_path = Path(config_path)
    if config is None:
        config = load_config(config_path)
    settings = DEFAULTS | config.get("detector", {})
    for key in ("weights", "ocr_model", "class_map"):
        if getattr(args, key) is None:
            setattr(args, key, config_path.parent / settings[key])
    if args.imgsz is None:
        args.imgsz = settings["imgsz"]
    if type(args.imgsz) is not int or args.imgsz <= 0:
        raise ValueError("imgsz must be a positive integer")
