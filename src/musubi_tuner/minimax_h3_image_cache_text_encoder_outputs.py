import argparse
import logging
from typing import List

import torch

import musubi_tuner.cache_text_encoder_outputs as cache_text_encoder_outputs
from musubi_tuner.dataset import config_utils
from musubi_tuner.dataset.architectures import ARCHITECTURE_MINIMAX_H3_IMAGE
from musubi_tuner.dataset.cache_io import save_text_encoder_output_cache_minimax_h3_image
from musubi_tuner.dataset.config_utils import BlueprintGenerator, ConfigSanitizer
from musubi_tuner.dataset.image_video_dataset import ItemInfo
from musubi_tuner.minimax_h3.text_encoder import load_h3_processor, load_h3_text_encoder
from musubi_tuner.minimax_h3_image.utils import encode_prompt

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def encode_and_save_batch(processor, text_encoder, batch: List[ItemInfo]):
    for item in batch:
        features = encode_prompt(processor, text_encoder, item.caption)
        logger.info(f"Saving MiniMax-H3-Image text cache for {item.item_key}: {features.shape[0]} tokens")
        save_text_encoder_output_cache_minimax_h3_image(item, features.to(torch.bfloat16))


def setup_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--text_encoder", type=str, required=True, help="MiniMax-H3 Qwen3-VL-32B text encoder safetensors path")
    parser.add_argument("--disable_numpy_memmap", action="store_true", help="read the text encoder file without memory mapping")
    return parser


def main():
    parser = setup_parser(cache_text_encoder_outputs.setup_parser_common())
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    blueprint_generator = BlueprintGenerator(ConfigSanitizer())
    logger.info(f"Load dataset config from {args.dataset_config}")
    user_config = config_utils.load_user_config(args.dataset_config)
    blueprint = blueprint_generator.generate(user_config, args, architecture=ARCHITECTURE_MINIMAX_H3_IMAGE)
    datasets = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group).datasets

    all_cache_files_for_dataset, all_cache_paths_for_dataset = cache_text_encoder_outputs.prepare_cache_files_and_paths(datasets)

    processor = load_h3_processor()
    text_encoder = load_h3_text_encoder(args.text_encoder, device=device, disable_numpy_memmap=args.disable_numpy_memmap)

    def encode(batch: List[ItemInfo]):
        encode_and_save_batch(processor, text_encoder, batch)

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
