"""Configuration loading and logging setup."""
import logging
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=ROOT / "config.yaml"):
    """Read the YAML configuration file."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def setup_logging(log_file):
    """Log to the console and to a file."""
    target = ROOT / log_file
    target.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(target, encoding="utf-8")],
    )
