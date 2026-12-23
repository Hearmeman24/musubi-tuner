import argparse
import logging
from typing import List

import torch

import musubi_tuner.cache_text_encoder_outputs as cache_text_encoder_outputs
from musubi_tuner.dataset import config_utils
from musubi_tuner.dataset.architectures import ARCHITECTURE_MOSS_IMAGE
from musubi_tuner.dataset.cache_io import save_text_encoder_output_cache_moss_image
from musubi_tuner.dataset.config_utils import BlueprintGenerator, ConfigSanitizer
from musubi_tuner.dataset.image_video_dataset import ItemInfo
from musubi_tuner.moss_image import moss_image_utils

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def encode_and_save_batch(tokenizer, text_encoder, batch: List[ItemInfo]):
    for item in batch:
        features = moss_image_utils.encode_prompt(tokenizer, text_encoder, item.caption)
        logger.info(f"Saving MOSS-Image text cache for {item.item_key}: {features.shape[0]} tokens")
        save_text_encoder_output_cache_moss_image(item, features.to(torch.bfloat16))


def write_uncond_cache(tokenizer, text_encoder, path: str) -> None:
    features = moss_image_utils.encode_prompt(tokenizer, text_encoder, "")
    moss_image_utils.save_uncond_cache(path, features.to(torch.bfloat16))
    logger.info(f"Saved the MOSS-Image blank prompt ({features.shape[0]} tokens) to {path}")


def setup_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--text_encoder", type=str, required=True, help="Qwen3.5-9B bf16 text encoder safetensors path")
    parser.add_argument(
        "--uncond_output",
        type=str,
        default=None,
        help="also write the blank prompt's features to this safetensors path, for --moss_image_uncond_cache in training",
    )
    parser.add_argument("--disable_numpy_memmap", action="store_true", help="read the text encoder file without memory mapping")
    return parser


def main():
    parser = cache_text_encoder_outputs.setup_parser_common()
    parser = setup_parser(parser)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    blueprint_generator = BlueprintGenerator(ConfigSanitizer())
    logger.info(f"Load dataset config from {args.dataset_config}")
    user_config = config_utils.load_user_config(args.dataset_config)
    blueprint = blueprint_generator.generate(user_config, args, architecture=ARCHITECTURE_MOSS_IMAGE)
    datasets = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group).datasets

    all_cache_files_for_dataset, all_cache_paths_for_dataset = cache_text_encoder_outputs.prepare_cache_files_and_paths(datasets)

    tokenizer = moss_image_utils.load_tokenizer()
    text_encoder = moss_image_utils.load_text_encoder(
        args.text_encoder, device=device, dtype=torch.bfloat16, disable_mmap=args.disable_numpy_memmap
    )
    if args.uncond_output:
        write_uncond_cache(tokenizer, text_encoder, args.uncond_output)

    def encode(batch: List[ItemInfo]):
        encode_and_save_batch(tokenizer, text_encoder, batch)

    cache_text_encoder_outputs.process_text_encoder_batches(
        args.num_workers,
        args.skip_existing,
        args.batch_size,
        datasets,
        all_cache_files_for_dataset,
        all_cache_paths_for_dataset,
        encode,
        requires_content=False,
    )
    cache_text_encoder_outputs.post_process_cache_files(
        datasets, all_cache_files_for_dataset, all_cache_paths_for_dataset, args.keep_cache
    )


if __name__ == "__main__":
    main()
