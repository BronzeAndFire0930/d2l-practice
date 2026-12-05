from torchvision.datasets import CIFAR10
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[3] / "data"

CIFAR10(root=DATA_ROOT, train=True, download=True)