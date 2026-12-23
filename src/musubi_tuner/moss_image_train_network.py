"""LoRA training for MOSS-Image (text-to-image) from cached latents and text features."""

import argparse
import logging
from typing import Optional

import torch
from accelerate import Accelerator

from musubi_tuner.dataset.architectures import ARCHITECTURE_MOSS_IMAGE, ARCHITECTURE_MOSS_IMAGE_FULL
from musubi_tuner.moss_image import moss_image_utils
from musubi_tuner.training.parser_common import read_config_from_file, setup_parser_common
from musubi_tuner.training.trainer_base import DIRECT_TIMESTEP_SAMPLING_METHODS, DiTOutput, NetworkTrainer
from musubi_tuner.utils import model_utils

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Under --compile, caption lengths are rounded up to this many tokens so that the compiled blocks settle on a few
# graphs. The padding is masked, so predictions do not change.
TEXT_PAD_MULTIPLE_COMPILED = 64


def text_pad_multiple(args: argparse.Namespace) -> int:
    if not args.compile:
        return 1
    # fully dynamic shapes need no buckets, and unpadded batches keep the attention call without a mask
    if args.compile_dynamic is not None and args.compile_dynamic.lower() == "true":
        return 1
    return TEXT_PAD_MULTIPLE_COMPILED


class MossImageNetworkTrainer(NetworkTrainer):
    dashboard_model_type = ARCHITECTURE_MOSS_IMAGE_FULL

    def __init__(self):
        super().__init__()
        # blank-prompt features for caption dropout; None = dropout off
        self._uncond_features: Optional[torch.Tensor] = None

    @property
    def architecture(self) -> str:
        return ARCHITECTURE_MOSS_IMAGE

    @property
    def architecture_full_name(self) -> str:
        return ARCHITECTURE_MOSS_IMAGE_FULL

    def handle_model_specific_args(self, args: argparse.Namespace):
        self._i2v_training = False
        self._control_training = False
        self.default_guidance_scale = 3.0
        self.default_discrete_flow_shift = 5.0
        if args.sample_prompts:
            raise ValueError("MOSS-Image has no sampling during training: remove --sample_prompts and test the saved LoRA instead.")
        if args.fp8_base or args.fp8_scaled:
            raise ValueError("MOSS-Image trains on the bf16 DiT only: remove --fp8_base/--fp8_scaled.")
        if args.blocks_to_swap:
            raise ValueError("MOSS-Image does not support --blocks_to_swap.")

        rate = args.moss_image_caption_dropout_rate
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"--moss_image_caption_dropout_rate must be between 0 and 1, got {rate}")
        if rate > 0.0:
            if args.moss_image_uncond_cache is None:
                raise ValueError(
                    "--moss_image_caption_dropout_rate needs --moss_image_uncond_cache, written by "
                    "moss_image_cache_text_encoder_outputs.py --uncond_output"
                )
            self._uncond_features = moss_image_utils.load_uncond_cache(args.moss_image_uncond_cache)
            logger.info(f"MOSS-Image caption dropout: rate={rate}, blank prompt of {self._uncond_features.shape[0]} tokens")

    def load_transformer(
        self,
        accelerator: Accelerator,
        args: argparse.Namespace,
        dit_path: str,
        attn_mode: str,
        split_attn: bool,
        loading_device: str,
        dit_weight_dtype: Optional[torch.dtype],
    ):
        return moss_image_utils.load_transformer(
            dit_path,
            device=loading_device,
            dtype=dit_weight_dtype,
            attn_mode=attn_mode,
            split_attn=split_attn,
            disable_mmap=args.disable_numpy_memmap,
        )

    def compile_transformer(self, args, transformer):
        return model_utils.compile_transformer(
            args, transformer, [transformer.text_embedder.blocks, transformer.layers], disable_linear=False
        )

    def scale_shift_latents(self, latents):
        return latents  # normalized by the VAE when cached

    def extra_metadata(self, args: argparse.Namespace) -> dict:
        return {"ss_moss_image_caption_dropout_rate": str(args.moss_image_caption_dropout_rate)}

    def call_dit(
        self,
        args: argparse.Namespace,
        accelerator: Accelerator,
        transformer,
        latents: torch.Tensor,
        batch: dict[str, torch.Tensor],
        noise: torch.Tensor,
        noisy_model_input: torch.Tensor,
        timesteps: torch.Tensor,
        network_dtype: torch.dtype,
        **kwargs,
    ) -> DiTOutput:
        text_features = batch["moss_text_features"]
        if self._uncond_features is not None:
            text_features = moss_image_utils.drop_captions(
                text_features, self._uncond_features, args.moss_image_caption_dropout_rate
            )
        text, text_lengths = moss_image_utils.pad_text_features(
            text_features,
            device=accelerator.device,
            dtype=model_utils.str_to_dtype(args.dit_dtype),
            multiple=text_pad_multiple(args),
        )

        # MOSS-Image takes sigma * 1000. The direct sampling methods return sigma * 1000 + 1.
        model_t = timesteps.to(accelerator.device, dtype=torch.float32)
        if args.timestep_sampling in DIRECT_TIMESTEP_SAMPLING_METHODS:
            model_t = model_t - 1.0

        with accelerator.autocast():
            pred = transformer(noisy_model_input.to(accelerator.device), model_t, text, text_lengths)
        return DiTOutput(pred=pred, target=noise - latents)


def moss_image_setup_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--dit_dtype", type=str, default=None, help="data type for the MOSS-Image DiT, default is bfloat16")
    parser.add_argument(
        "--moss_image_caption_dropout_rate",
        type=float,
        default=0.0,
        help="probability of training a sample on the blank prompt instead of its caption, drawn per sample (default: 0)."
        " Requires --moss_image_uncond_cache",
    )
    parser.add_argument(
        "--moss_image_uncond_cache",
        type=str,
        default=None,
        help="blank-prompt features, written by moss_image_cache_text_encoder_outputs.py --uncond_output",
    )
    return parser


def main():
    parser = setup_parser_common()
    parser = moss_image_setup_parser(parser)
    args = parser.parse_args()
    args = read_config_from_file(args, parser)

    args.dit_dtype = "bfloat16" if args.dit_dtype is None else args.dit_dtype

    trainer = MossImageNetworkTrainer()
    trainer.train(args)


if __name__ == "__main__":
    main()
