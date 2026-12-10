import argparse
import os
from pathlib import Path
from urllib.request import Request, urlopen


WEIGHTS = {
    "mobile_sam.pt": (
        "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/"
        "weights/mobile_sam.pt"
    ),
    "sam_vit_h_4b8939.pth": (
        "https://dl.fbaipublicfiles.com/segment_anything/"
        "sam_vit_h_4b8939.pth"
    ),
}


def download(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size:
        print(f"Already present: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    request = Request(url, headers={"User-Agent": "STLM-model-downloader"})
    try:
        with urlopen(request, timeout=60) as response, temporary_path.open("wb") as output:
            total = response.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            downloaded = 0
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                downloaded += len(chunk)
                if total_bytes:
                    print(
                        f"\rDownloading {destination.name}: "
                        f"{downloaded * 100 // total_bytes}%",
                        end="",
                        flush=True,
                    )
        if total_bytes and downloaded != total_bytes:
            raise IOError(
                f"Incomplete download for {destination.name}: "
                f"expected {total_bytes} bytes, received {downloaded}"
            )
        os.replace(temporary_path, destination)
        print(f"\nSaved: {destination}")
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the pretrained checkpoints required by STLM."
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "weights",
    )
    args = parser.parse_args()

    for filename, url in WEIGHTS.items():
        download(url, args.weights_dir / filename)


if __name__ == "__main__":
    main()
