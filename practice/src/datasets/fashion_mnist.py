import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[3] / "data"


def load_fashion_mnist(batch_size, num_workers=None, pin_memory=None, resize=None):
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    if num_workers is None:
        if hasattr(os, "sched_getaffinity"):
            num_workers = len(os.sched_getaffinity(0))
        else:
            num_workers = os.cpu_count() or 1
        num_workers = min(4, num_workers)

    trans = [transforms.ToTensor()]
    if resize is not None:
        trans.insert(0, transforms.Resize(resize))
    trans = transforms.Compose(trans)

    dataloader_params = dict(
        batch_size=batch_size,
        pin_memory=pin_memory,
        num_workers=num_workers,
        multiprocessing_context="spawn" if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
    )

    train_iter = DataLoader(
        FashionMNIST(root=DATA_ROOT, train=True, transform=trans),
        shuffle=True,
        **dataloader_params
    )
    test_iter = DataLoader(
        FashionMNIST(root=DATA_ROOT, train=False, transform=trans),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory,
        num_workers=0,
    )

    return (train_iter, test_iter)
