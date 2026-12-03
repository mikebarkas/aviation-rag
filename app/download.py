"""Download the FAA source documents into DATA_DIR. The PDFs are public domain but not committed."""

import sys

import httpx

from app.config import DATA_DIR

DOCUMENTS = {
    "FAA-H-8083-15B.pdf": "https://www.faa.gov/sites/faa.gov/files/regulations_policies/handbooks_manuals/aviation/FAA-H-8083-15B.pdf",
}


def download(name: str, url: str) -> None:
    path = DATA_DIR / name
    if path.exists():
        print(f"{path} already exists, skipping")
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    print(f"Downloading {url}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        with partial.open("wb") as f:
            for chunk in response.iter_bytes():
                f.write(chunk)
    partial.rename(path)  # only a complete download gets the real name
    print(f"Saved {path}")


def download_all() -> None:
    for name, url in DOCUMENTS.items():
        try:
            download(name, url)
        except httpx.HTTPError as e:
            sys.exit(f"Download failed: {e}")


if __name__ == "__main__":
    download_all()
