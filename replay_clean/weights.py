"""Download the supported LaMa export on explicit request."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://huggingface.co/Carve/LaMa-ONNX/resolve/"
    "c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx"
)
MODEL_SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"


def download_model(output: Path):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    with tempfile.TemporaryFile(dir=output.parent) as temp:
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "ReplayClean/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            checksum = hashlib.sha256()
            while chunk := response.read(1024 * 1024):
                temp.write(chunk)
                checksum.update(chunk)
        if checksum.hexdigest() != MODEL_SHA256:
            raise ValueError("Downloaded model failed SHA-256 verification.")
        temp.seek(0)
        with output.open("xb") as stream:
            try:
                shutil.copyfileobj(temp, stream)
            except BaseException:
                stream.close()
                output.unlink()
                raise
