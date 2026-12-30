"""Download the Iowa ED hourly pivot (Zenodo 5021567, CC0 1.0) into data/raw/, verifying sha256. Idempotent."""
import hashlib
import sys
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://zenodo.org/records/5021567/files/Supplementary%20file%201.xlsx?download=1"
SHA256 = "6e9f8a4386fd05103e6f95add37ec62df3a7709efb3335d466b06ce75ad5e34f"
DEST = Path(__file__).resolve().parents[1] / "data" / "raw" / "iowa_ed_hourly.xlsx"


def main(dest: Path = DEST) -> int:
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == SHA256:
        print(f"present, sha256 ok: {dest}")
        return 0
    with urlopen(Request(URL, headers={"User-Agent": "erdf-download"}), timeout=60) as r:
        content = r.read()
    got = hashlib.sha256(content).hexdigest()
    if got != SHA256:
        print(f"sha256 mismatch: expected {SHA256}, got {got}; not written", file=sys.stderr)
        return 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    print(f"downloaded {len(content)} bytes -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
