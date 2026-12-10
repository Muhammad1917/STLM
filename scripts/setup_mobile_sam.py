import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://github.com/ChaoningZhang/MobileSAM.git"


def copy_missing(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        target = destination / path.name
        if path.is_dir():
            copy_missing(path, target)
        elif not target.exists():
            shutil.copy2(path, target)


def main() -> None:
    local_package = ROOT / "mobile_sam"
    custom_decoder = local_package / "mask_decoder.py"
    if not custom_decoder.is_file():
        raise FileNotFoundError(
            f"Expected STLM's custom MobileSAM decoder at {custom_decoder}"
        )

    with tempfile.TemporaryDirectory(prefix="stlm-mobile-sam-") as temporary_dir:
        checkout = Path(temporary_dir) / "MobileSAM"
        subprocess.run(
            ["git", "clone", "--depth", "1", SOURCE_URL, str(checkout)],
            check=True,
        )
        upstream_package = checkout / "mobile_sam"
        if not upstream_package.is_dir():
            raise FileNotFoundError(f"MobileSAM package not found in {checkout}")
        copy_missing(upstream_package, local_package)
        installed_decoder = local_package / "modeling" / "mask_decoder.py"
        shutil.copy2(custom_decoder, installed_decoder)
        upstream_license = checkout / "LICENSE"
        if upstream_license.is_file() and not (local_package / "LICENSE").exists():
            shutil.copy2(upstream_license, local_package / "LICENSE")

    print(f"MobileSAM modules installed in {local_package}")
    print(f"Installed STLM custom decoder: {local_package / 'modeling' / 'mask_decoder.py'}")


if __name__ == "__main__":
    main()
