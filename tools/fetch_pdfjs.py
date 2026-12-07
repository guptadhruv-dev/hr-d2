from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from urllib.error import URLError
from zipfile import BadZipFile, ZipFile

DESTINATION = Path(__file__).resolve().parents[1] / "models" / "pdfjs"
VERSION = "6.0.227"
SHA256 = "12bdf5120d30426ba5db6f18c240c320339685352c988636af6c5b4608a2a93f"
URL = (
    f"https://github.com/mozilla/pdf.js/releases/download/v{VERSION}/"
    f"pdfjs-{VERSION}-legacy-dist.zip"
)
MODULES = ("build/pdf.mjs", "build/pdf.worker.mjs")
SUPPORT = ("web/cmaps/", "web/standard_fonts/", "web/wasm/", "web/iccs/")


def install(destination: Path = DESTINATION) -> None:
    if all((destination / module).is_file() for module in MODULES):
        print(f"PDF import assets are ready in {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        archive = Path(tmp) / "pdfjs.zip"
        with urllib.request.urlopen(URL, timeout=60) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
        with archive.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
                raise RuntimeError("PDF.js archive checksum does not match the pinned release")
        assets = Path(tmp) / "pdfjs"
        assets.mkdir()
        with ZipFile(archive) as bundle:
            for item in bundle.infolist():
                name = item.filename
                path = PurePosixPath(name)
                if item.is_dir() or path.is_absolute() or ".." in path.parts:
                    continue
                if name in (*MODULES, "LICENSE") or name.startswith(SUPPORT):
                    bundle.extract(item, assets)
        if not all((assets / module).is_file() for module in MODULES):
            raise RuntimeError("PDF.js archive is missing the browser modules")
        shutil.copytree(assets, destination, dirs_exist_ok=True)
    print(f"PDF import assets installed in {destination}")


if __name__ == "__main__":
    try:
        install()
    except (OSError, URLError, BadZipFile, RuntimeError) as error:
        raise SystemExit(f"Could not install PDF import assets: {error}") from None
