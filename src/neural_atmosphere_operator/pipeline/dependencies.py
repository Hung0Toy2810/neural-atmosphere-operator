from __future__ import annotations
import hashlib
import platform
import os
import subprocess
import re
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
import torch

OPERATOR_SOURCE = "torch_harmonics.examples.models.sfno"
SUPPORTED_TORCH_HARMONICS = (0, 7, 4)


def source_tree_sha256() -> str:
    root = Path(__file__).resolve().parents[3]
    files = list((root / "src").rglob("*.py")) + list((root / "configs").rglob("*.py"))
    files += [
        root / name
        for name in (
            "download.py",
            "preprocess.py",
            "train.py",
            "test.py",
            "requirements.txt",
        )
    ]
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\x00")
        digest.update(path.read_bytes())
        digest.update(b"\x00")
    return digest.hexdigest()


def _installed_torch_harmonics() -> tuple[str, str]:
    for distribution in (
        "torch-harmonics-cu126",
        "torch-harmonics-cu128",
        "torch-harmonics-cu129",
        "torch-harmonics-cu130",
        "torch-harmonics",
    ):
        try:
            return (distribution, version(distribution))
        except PackageNotFoundError:
            continue
    raise RuntimeError("No torch-harmonics distribution is installed")


def _numeric_version(value: str) -> tuple[int, ...]:
    pieces: list[int] = []
    for piece in value.split("."):
        match = re.match("\\d+", piece)
        if match is None:
            break
        pieces.append(int(match.group()))
    return tuple(pieces)


def runtime_fingerprint(device: torch.device) -> dict[str, Any]:
    distribution, harmonics_version = _installed_torch_harmonics()
    sfno_module = import_module(OPERATOR_SOURCE)
    if sfno_module.__file__ is None:
        raise RuntimeError("Cannot locate the installed torch-harmonics source")
    implementation = (
        "SphericalFourierNeuralOperator"
        if hasattr(sfno_module, "SphericalFourierNeuralOperator")
        else "SphericalFourierNeuralOperatorNet"
    )
    operator_dir = Path(sfno_module.__file__).resolve().parents[2]
    operator_hash = hashlib.sha256()
    for source in sorted(operator_dir.rglob("*.py")):
        operator_hash.update(source.relative_to(operator_dir).as_posix().encode())
        operator_hash.update(source.read_bytes())
    packages = {}
    for package in ("numpy", "xarray", "zarr", "dask", "gcsfs", "fsspec", "numcodecs"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    driver = None
    if device.type == "cuda":
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                timeout=10,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            driver = "unavailable"
    return {
        "packages": packages,
        "operator_sha256": operator_hash.hexdigest(),
        "hardware": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.machine()
        ),
        "cuda_driver": driver,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cpu_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_harmonics_distribution": distribution,
        "torch_harmonics": harmonics_version,
        "operator_source": OPERATOR_SOURCE,
        "operator_implementation": implementation,
        "source_sha256": source_tree_sha256(),
        "device_type": device.type,
        "cuda_runtime": torch.version.cuda,
    }


def validate_supported_runtime(device: torch.device) -> dict[str, Any]:
    if device.type == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA was selected but is unavailable")
    if device.type == "mps" and (not torch.backends.mps.is_available()):
        raise RuntimeError("MPS was selected but is unavailable")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device type: {device.type}")
    actual = runtime_fingerprint(device)
    version_tuple = _numeric_version(str(actual["torch_harmonics"]))
    if version_tuple != SUPPORTED_TORCH_HARMONICS:
        supported = ".".join(map(str, SUPPORTED_TORCH_HARMONICS))
        raise RuntimeError(
            f"This model is audited for torch-harmonics=={supported}; received {actual['torch_harmonics']}"
        )
    return actual


def checkpoint_runtime_mismatches(
    saved: dict[str, Any], current: dict[str, Any]
) -> tuple[str, ...]:
    keys = (
        "torch",
        "torch_harmonics_distribution",
        "torch_harmonics",
        "operator_source",
        "operator_implementation",
        "source_sha256",
        "device_type",
        "cuda_runtime",
        "python",
        "packages",
        "operator_sha256",
        "hardware",
        "cuda_driver",
        "deterministic_algorithms",
        "cudnn_deterministic",
        "cudnn_benchmark",
        "matmul_precision",
        "tf32_matmul",
        "tf32_cudnn",
        "cublas_workspace_config",
        "cpu_threads",
    )
    return tuple((key for key in keys if saved.get(key) != current.get(key)))


def enforce_checkpoint_runtime(
    checkpoint: dict[str, Any],
    current: dict[str, Any],
    *,
    allow_mismatch: bool = False,
    allowed_mismatches: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    saved = checkpoint.get("runtime")
    if saved is None:
        if not allow_mismatch:
            raise RuntimeError(
                "Checkpoint has no operator-runtime metadata. Use the mismatch override only for diagnostic weight initialization."
            )
        return ("runtime_metadata_missing",)
    mismatches = checkpoint_runtime_mismatches(saved, current)
    disallowed = tuple((key for key in mismatches if key not in allowed_mismatches))
    if disallowed and (not allow_mismatch):
        raise RuntimeError(
            f"Checkpoint operator runtime differs in: {', '.join(disallowed)}. Exact continuation is unsafe."
        )
    return mismatches
