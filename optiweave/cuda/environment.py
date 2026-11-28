"""CUDA runtime library path configuration."""

import os
import site
from pathlib import Path


CUDA_LIBRARIES = (
    "cuda_runtime",
    "cuda_nvrtc",
    "cublas",
    "cufft",
    "curand",
    "cusolver",
    "cusparse",
    "cudnn",
    "nccl",
)


def get_cuda_library_path():
    """Build CUDA library paths for distributed workers."""

    override = os.getenv("OPTIWEAVE_CUDA_LIBRARY_PATH")

    if override:
        return override

    paths = []

    for package_dir in site.getsitepackages():
        root = Path(package_dir) / "nvidia"

        for library in CUDA_LIBRARIES:
            paths.append(str(root / library / "lib"))

    cuda_home = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH")

    if cuda_home:
        paths.append(str(Path(cuda_home) / "lib64"))

    existing = os.getenv("LD_LIBRARY_PATH", "")

    if existing:
        paths.extend(existing.split(os.pathsep))

    return os.pathsep.join(
        dict.fromkeys(path for path in paths if path)
    )


LIBRARY_PATH = get_cuda_library_path()
