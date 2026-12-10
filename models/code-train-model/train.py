"""Train a YOLO detector on a single NVIDIA GPU."""
import argparse
import sys
import tomllib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("train.toml"))
    parser.add_argument("--check", action="store_true", help="Check paths and CUDA without training")
    args = parser.parse_args()
    config_path = args.config.resolve()
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    base = config_path.parent
    if not config.get("data"):
        raise ValueError("Set data in train.toml to your dataset YAML with train and val splits")
    data = (base / config["data"]).resolve()
    if not data.is_file() or data.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(f"Dataset YAML not found: {data}")
    options = config["train"]
    device = options["device"]
    if type(device) is not int or device < 0:
        raise ValueError("train.device must be a non-negative CUDA GPU index")

    import torch

    if not torch.cuda.is_available() or device >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA GPU {device} unavailable in PyTorch (CUDA build: {torch.version.cuda})")
    torch.empty(1, device=f"cuda:{device}").add_(1)
    print(f"CUDA {torch.version.cuda} | {torch.cuda.get_device_name(device)} | {data}", flush=True)
    if args.check:
        return

    from ultralytics import YOLO

    weights = config["model"]
    local_weights = base / weights
    if local_weights.is_file():
        weights = str(local_weights.resolve())
    elif Path(weights).parent != Path(".") or weights != "yolo26n.pt":
        raise ValueError(f"Local model file not found: {local_weights}")
    model = YOLO(weights, task="detect")
    model.train(data=str(data), project=str((base / config["project"]).resolve()),
                name=config["name"], exist_ok=False, **options)
    print(f"Best checkpoint: {model.trainer.best}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
