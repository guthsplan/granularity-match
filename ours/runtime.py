from __future__ import annotations

from pathlib import Path
import sys

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]


def add_repo_root_to_path() -> Path:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    return REPO_ROOT


def get_torch_device(prefer_cuda: bool = True) -> torch.device:
    if not prefer_cuda or not torch.cuda.is_available():
        return torch.device("cpu")

    major, minor = torch.cuda.get_device_capability(0)
    required_arch = f"sm_{major}{minor}"
    supported_arches = torch.cuda.get_arch_list()
    if required_arch not in supported_arches:
        device_name = torch.cuda.get_device_name(0)
        print(
            f"CUDA device {device_name} requires {required_arch}, but this PyTorch "
            f"build supports {supported_arches}. Falling back to CPU."
        )
        return torch.device("cpu")

    return torch.device("cuda")


def get_ultralytics_device(prefer_cuda: bool = True) -> str:
    device = get_torch_device(prefer_cuda=prefer_cuda)
    return "cuda:0" if device.type == "cuda" else "cpu"
