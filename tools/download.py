"""Fetch the UAVmulticrop dataset from Zenodo, check it, and unpack it.

    python tools/download.py data/

844 MB. The dataset is by David et al. (2021), Zenodo record 4890370, under CC BY 4.0.
It is not part of this repo.
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/4890370/files/UAVmulticrop.zip/content"
MD5 = "ddd2d8a7d29b77fb8e868b31fd52bb49"        # as listed by Zenodo for UAVmulticrop.zip
SIZE = 844365126


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python tools/download.py <folder>")
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "UAVmulticrop.zip"
    if not archive.exists() or archive.stat().st_size != SIZE:
        print(f"downloading {SIZE / 1e6:.0f} MB to {archive}")
        request = urllib.request.Request(URL, headers={"User-Agent": "exgcount-download"})
        with urllib.request.urlopen(request) as response, open(archive, "wb") as out:
            done = 0
            while chunk := response.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                print(f"\r{done / SIZE:5.1%}", end="", flush=True)
        print()
    found = md5_of(archive)
    if found != MD5:
        sys.exit(f"checksum mismatch: expected {MD5}, found {found}. Delete {archive} and run again.")
    print("checksum matches")
    with zipfile.ZipFile(archive) as z:
        z.extractall(folder)
    print(f"unpacked. Use --data {folder / 'UAVmulticrop'}")


if __name__ == "__main__":
    main()
