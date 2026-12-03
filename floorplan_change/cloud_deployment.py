"""Explicit provisioning of the existing OCR models for the cloud entrypoint."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


MODEL_RELEASES = {
    "PP-OCRv6_medium_det": (
        "8e0f56fb2ef86b461d99cfc7ac5c137738985f61",
        {
            "inference.json": ("0f1a7ec35da36173529c7a60238b7f7919e3831929c3f700ad90ad4896adecd5", 312150),
            "inference.pdiparams": ("85218d2e3d98f5a21c58b4220627be923a97aee5db3cc71f39536ab31ac53960", 61960476),
            "inference.yml": ("7298d5ead546584af2504d03355f881ac7a7bc0eb1e282d3e159277c1d0af871", 886),
        },
    ),
    "PP-OCRv6_medium_rec": (
        "e5a92bcbc5cc1b494628e458d267778f0704fd7c",
        {
            "inference.json": ("0b2e25e990bd072f1bf77d59d67d508bce6c4bd44af6624e0fb27d6da2cd00e8", 221814),
            "inference.pdiparams": ("1b01c79a914587933f615569e75de54f2e638ebb5d3f3b3c1b38c24ede8c7319", 76465087),
            "inference.yml": ("991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129", 150580),
        },
    ),
}


def _verify(path: Path, expected_hash: str, expected_size: int) -> None:
    if path.stat().st_size != expected_size:
        raise ValueError(f"OCR model file size mismatch: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"OCR model SHA-256 mismatch: {path.name}")


def ensure_cloud_models(root: Path | None = None) -> Path:
    """Verify installed releases or install complete, verified model directories.

    The caller must serialize provisioning. Existing incomplete/corrupt directories
    are reported, not overwritten. Downloads never contain drawing data.
    """
    root = root if root is not None else Path.home() / ".paddlex" / "official_models"
    root.mkdir(parents=True, exist_ok=True)
    for model, (revision, files) in MODEL_RELEASES.items():
        destination = root / model
        if destination.exists():
            for name, (digest, size) in files.items():
                _verify(destination / name, digest, size)
            continue
        with TemporaryDirectory(prefix=f".{model}-", dir=root) as temporary:
            staging = Path(temporary) / model
            staging.mkdir()
            for name, (digest, size) in files.items():
                url = f"https://huggingface.co/PaddlePaddle/{model}/resolve/{revision}/{name}"
                target = staging / name
                received = 0
                with urlopen(url, timeout=60) as response, target.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        received += len(chunk)
                        if received > size:
                            raise ValueError(f"OCR download exceeds expected size: {model}/{name}")
                        output.write(chunk)
                _verify(target, digest, size)
            staging.rename(destination)
    return root
