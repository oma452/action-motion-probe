"""Download the small official UCF101 split-list archive.

The video archive is large and distributed under the dataset's own terms;
download it from the official UCF101 page and extract UCF-101/ under data/.
"""

from pathlib import Path
from urllib.request import urlretrieve
import zipfile


SPLIT_URL = (
    "https://www.crcv.ucf.edu/data/UCF101/"
    "UCF101TrainTestSplits-RecognitionTask.zip"
)


def main() -> None:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "ucf101_splits.zip"
    if not archive.exists():
        print(f"Downloading official split lists from {SPLIT_URL}")
        urlretrieve(SPLIT_URL, archive)
    with zipfile.ZipFile(archive) as source:
        source.extractall(data_dir)
    candidates = list(data_dir.rglob("testlist01.txt"))
    if not candidates:
        raise FileNotFoundError(
            "The downloaded archive did not contain testlist01.txt; "
            "check the official UCF101 download page for updated split files."
        )
    target_dir = data_dir / "ucfTrainTestlist"
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ("testlist01.txt", "trainlist01.txt", "classInd.txt"):
        matches = list(data_dir.rglob(name))
        if matches:
            (target_dir / name).write_bytes(matches[0].read_bytes())
    print(f"Split files are ready in {target_dir}")
    print("Download/extract the official videos so data/UCF-101/<Class>/*.avi exists.")


if __name__ == "__main__":
    main()
