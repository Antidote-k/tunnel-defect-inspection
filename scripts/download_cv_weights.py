#!/usr/bin/env python3
"""Download and safely install the open CV inference weights bundle."""
import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URL = "https://github.com/Antidote-k/tunnel-defect-inspection/releases/download/v1.1.0/cv-weights.zip"
ALLOWED = {
    "cv_detector/weights/classifier_best.pt",
    "cv_detector/weights/yolov8n_defect.pt",
    "cv_detector/classifier_config.json",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", help="Override the cv-weights.zip URL")
    p.add_argument("--zip", dest="zip_path", help="Use an already downloaded local zip")
    p.add_argument("--sha256", help="Expected SHA256 of the zip (optional)")
    args = p.parse_args()

    url = args.url or DEFAULT_URL
    tmp = Path(tempfile.mkdtemp(prefix="cv_weights_"))
    try:
        zpath = Path(args.zip_path) if args.zip_path else tmp / "cv-weights.zip"
        if not args.zip_path:
            print(f"Downloading {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "tunnel-defect-weights/1.0"})
            with urllib.request.urlopen(req, timeout=600) as r, open(zpath, "wb") as out:
                shutil.copyfileobj(r, out)
        digest = sha256_file(zpath)
        print(f"SHA256: {digest}")
        if args.sha256 and digest.lower() != args.sha256.lower():
            raise SystemExit("SHA256 mismatch; aborting.")

        with zipfile.ZipFile(zpath) as zf:
            names = {n for n in zf.namelist() if not n.endswith("/")}
            if not names.issubset(ALLOWED):
                raise SystemExit(f"Unexpected archive entries: {sorted(names - ALLOWED)}")
            required = {"cv_detector/weights/classifier_best.pt", "cv_detector/classifier_config.json"}
            if not required.issubset(names):
                raise SystemExit(f"Archive is missing required files: {sorted(required - names)}")
            for n in sorted(names):
                dst = (ROOT / n).resolve()
                if ROOT.resolve() not in dst.parents:
                    raise SystemExit(f"Unsafe path: {n}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(n) as src, open(dst, "wb") as out:
                    shutil.copyfileobj(src, out)
                print(f"Installed {n} ({dst.stat().st_size / 1048576:.2f} MB)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
