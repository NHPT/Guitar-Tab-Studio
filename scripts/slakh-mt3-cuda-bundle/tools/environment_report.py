from __future__ import annotations

import importlib.metadata
import json
import sys

import torch


PACKAGES = (
    "mt3-infer",
    "torch",
    "torchaudio",
    "torchvision",
    "transformers",
    "librosa",
    "numpy",
)


def main() -> None:
    devices = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        devices.append(
            {
                "index": index,
                "name": properties.name,
                "total_memory_bytes": int(properties.total_memory),
                "capability": list(torch.cuda.get_device_capability(index)),
            }
        )
    report = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "packages": {
            name: importlib.metadata.version(name) for name in PACKAGES
        },
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "devices": devices,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Python 3.12 is required")
    if not torch.cuda.is_available() or not devices:
        raise SystemExit("CUDA is required")


if __name__ == "__main__":
    main()
