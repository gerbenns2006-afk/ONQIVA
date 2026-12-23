"""Download missing public inputs and check them against ONQIVA's saved model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "public" / "data" / "nhanes_model.json"
RAW = ROOT / "work" / "nhanes_raw"


def main() -> None:
    sources = json.loads(MODEL.read_text(encoding="utf-8"))["sources"]
    RAW.mkdir(parents=True, exist_ok=True)
    for source in sources.values():
        url = urlsplit(source["url"])
        if url.scheme != "https" or url.netloc not in {"wwwn.cdc.gov", "ftp.cdc.gov"}:
            raise SystemExit(f"Unexpected CDC source: {url.geturl()}")
        target = RAW / Path(url.path).name
        exists = target.exists()
        if exists:
            data = target.read_bytes()
        else:
            print(f"Downloading {target.name} ...")
            with urlopen(url.geturl(), timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise SystemExit(
                f"Checksum mismatch for {target.name}. Check the CDC release and "
                "the saved model before proceeding. No file was overwritten."
            )
        if not exists:
            with target.open("xb") as handle:
                handle.write(data)
        print(f"Verified {target.name}")


if __name__ == "__main__":
    main()
