import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from mob_sam import Batch_SamE, SegmentationNet
from model.model_utils import l2_norm


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def anomaly_map(image_path: Path, twostream, segmentation_net, device) -> torch.Tensor:
    with Image.open(image_path) as source:
        image = source.convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR)
        image_tensor = torch.from_numpy(np.array(image, copy=True)).unsqueeze(0).to(device)

    plain_features, denoising_features = twostream(image_tensor)
    plain_features = [l2_norm(feature) for feature in plain_features]
    denoising_features = [l2_norm(feature) for feature in denoising_features]
    segmentation_input = torch.cat(
        [
            F.interpolate(
                -plain * denoising,
                size=denoising_features[0].shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            for plain, denoising in zip(plain_features, denoising_features)
        ],
        dim=1,
    )
    prediction = segmentation_net(segmentation_input)
    return F.interpolate(
        prediction, size=(1024, 1024), mode="bilinear", align_corners=False
    )[0, 0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate STLM anomaly maps for an image or image directory."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, default=Path("./weights"))
    parser.add_argument("--output-dir", type=Path, default=Path("./predictions"))
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"Input path does not exist: {args.input}")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    mobile_checkpoint = args.weights_dir / "mobile_sam.pt"
    if not mobile_checkpoint.is_file():
        parser.error(
            f"MobileSAM checkpoint does not exist: {mobile_checkpoint}; "
            "run scripts/download_weights.py"
        )
    images = (
        [args.input]
        if args.input.is_file()
        else sorted(
            path
            for path in args.input.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    )
    if not images:
        parser.error(f"No supported images found in: {args.input}")

    device = torch.device(
        f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    )
    if device.type == "cuda":
        if args.gpu_id < 0 or args.gpu_id >= torch.cuda.device_count():
            parser.error(f"--gpu-id must be in [0, {torch.cuda.device_count() - 1}]")
        torch.cuda.set_device(args.gpu_id)

    twostream = Batch_SamE(
        str(mobile_checkpoint), "vit_t", "eval", device
    )
    segmentation_net = SegmentationNet(512).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    try:
        twostream.load_state_dict(checkpoint["twostream_state_dict"])
        segmentation_net.load_state_dict(checkpoint["segmentation_state_dict"])
    except KeyError as error:
        raise ValueError(
            "Checkpoint is missing STLM model state; use a checkpoint created by "
            "trainSTLM.py."
        ) from error
    twostream.eval()
    segmentation_net.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for image_path in images:
            score_map = anomaly_map(image_path, twostream, segmentation_net, device)
            output_path = args.output_dir / f"{image_path.stem}_anomaly.png"
            score_array = (
                score_map.clamp(0, 1).mul(255).byte().cpu().numpy()
            )
            Image.fromarray(score_array, mode="L").save(output_path)
            top_pixels = score_map.flatten().topk(min(100, score_map.numel())).values
            print(
                f"{image_path}: image anomaly score={top_pixels.mean().item():.4f}; "
                f"map={output_path}"
            )


if __name__ == "__main__":
    main()
