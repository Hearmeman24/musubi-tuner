import logging
from typing import List

import torch

from musubi_tuner import cache_latents
from musubi_tuner.dataset import config_utils
from musubi_tuner.dataset.architectures import ARCHITECTURE_MINIMAX_H3_IMAGE
from musubi_tuner.dataset.cache_io import save_latent_cache_minimax_h3_image
from musubi_tuner.dataset.config_utils import BlueprintGenerator, ConfigSanitizer
from musubi_tuner.dataset.image_video_dataset import ItemInfo
from musubi_tuner.minimax_h3.video_vae import VIDEO_VAE_ENCODE_DTYPE, load_video_vae
from musubi_tuner.minimax_h3_image.utils import encode_images
from musubi_tuner.moss_image_cache_latents import preprocess_contents, setup_parser
from musubi_tuner.utils.model_utils import str_to_dtype

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def encode_and_save_batch(vae, batch: List[ItemInfo]):
    weight = vae.quant_conv.weight
    pixels = preprocess_contents(batch).to(weight.device, dtype=weight.dtype)
    latents = encode_images(vae, pixels, [item.item_key for item in batch])
    for item, latent in zip(batch, latents):
        logger.info(f"Saving MiniMax-H3-Image latent cache for {item.item_key}: {tuple(latent.shape)}")
        save_latent_cache_minimax_h3_image(item, latent)


def main():
    parser = setup_parser(cache_latents.setup_parser_common())
    args = parser.parse_args()

    if args.disable_cudnn_backend:
        logger.info("Disabling cuDNN PyTorch backend.")
        torch.backends.cudnn.enabled = False

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    vae_dtype = VIDEO_VAE_ENCODE_DTYPE if args.vae_dtype is None else str_to_dtype(args.vae_dtype)

    blueprint_generator = BlueprintGenerator(ConfigSanitizer())
    logger.info(f"Load dataset config from {args.dataset_config}")
    user_config = config_utils.load_user_config(args.dataset_config)
    blueprint = blueprint_generator.generate(user_config, args, architecture=ARCHITECTURE_MINIMAX_H3_IMAGE)
    datasets = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group).datasets

    if args.debug_mode is not None:
        cache_latents.show_datasets(
            datasets, args.debug_mode, args.console_width, args.console_back, args.console_num_images, fps=1
        )
        return

    if args.vae is None:
        raise ValueError("--vae is required for MiniMax-H3-Image latent caching")
    # The encoder is MiniMax-H3's; only the decoder is new, and it is never read here
    vae = load_video_vae(
        args.vae, device=device, dtype=vae_dtype, disable_numpy_memmap=args.disable_numpy_memmap, load_decoder=False
    )

    def encode(batch: List[ItemInfo]):
        encode_and_save_batch(vae, batch)

    cache_latents.encode_datasets(datasets, encode, args, supports_alpha=False)


if __name__ == "__main__":
    main()
