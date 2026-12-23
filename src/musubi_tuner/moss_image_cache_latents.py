import argparse
import logging
from typing import List

import torch

from musubi_tuner import cache_latents
from musubi_tuner.dataset import config_utils
from musubi_tuner.dataset.architectures import ARCHITECTURE_MOSS_IMAGE
from musubi_tuner.dataset.cache_io import save_latent_cache_moss_image
from musubi_tuner.dataset.config_utils import BlueprintGenerator, ConfigSanitizer
from musubi_tuner.dataset.image_video_dataset import ItemInfo
from musubi_tuner.moss_image import moss_image_utils
from musubi_tuner.utils.model_utils import str_to_dtype

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def preprocess_contents(batch: List[ItemInfo]) -> torch.Tensor:
    """uint8 (H, W, C) images -> (B, 3, H, W) in [-1, 1]"""
    contents = []
    for item in batch:
        content = item.content[0] if isinstance(item.content, list) else item.content
        contents.append(torch.from_numpy(content[..., :3]))
    pixels = torch.stack(contents, dim=0).permute(0, 3, 1, 2).contiguous()
    return pixels.to(torch.float32) / 127.5 - 1.0


def encode_and_save_batch(vae, batch: List[ItemInfo]):
    pixels = preprocess_contents(batch).to(vae.device, dtype=vae.dtype)
    with torch.no_grad():
        latents = vae.encode(pixels)

    for item, latent in zip(batch, latents):
        logger.info(f"Saving MOSS-Image latent cache for {item.item_key}: {tuple(latent.shape)}")
        save_latent_cache_moss_image(item, latent)


def setup_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--disable_numpy_memmap", action="store_true", help="read the VAE file without memory mapping")
    return parser


def main():
    parser = cache_latents.setup_parser_common()
    parser = setup_parser(parser)
    args = parser.parse_args()

    if args.disable_cudnn_backend:
        logger.info("Disabling cuDNN PyTorch backend.")
        torch.backends.cudnn.enabled = False

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    vae_dtype = torch.float32 if args.vae_dtype is None else str_to_dtype(args.vae_dtype)

    blueprint_generator = BlueprintGenerator(ConfigSanitizer())
    logger.info(f"Load dataset config from {args.dataset_config}")
    user_config = config_utils.load_user_config(args.dataset_config)
    blueprint = blueprint_generator.generate(user_config, args, architecture=ARCHITECTURE_MOSS_IMAGE)
    datasets = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group).datasets

    if args.debug_mode is not None:
        cache_latents.show_datasets(
            datasets, args.debug_mode, args.console_width, args.console_back, args.console_num_images, fps=1
        )
        return

    if args.vae is None:
        raise ValueError("--vae is required for MOSS-Image latent caching")
    vae = moss_image_utils.load_vae(args.vae, device=device, dtype=vae_dtype, disable_mmap=args.disable_numpy_memmap)

    def encode(batch: List[ItemInfo]):
        encode_and_save_batch(vae, batch)

    cache_latents.encode_datasets(datasets, encode, args, supports_alpha=False)


if __name__ == "__main__":
    main()
