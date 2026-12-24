"""LoRA training for MiniMax-H3-Image (text to image) from cached latents and text features.

The base model is distilled: six steps, no CFG. Training draws the six sampling sigmas only, each through its own
output head. Merge the H3-Image training adapter with --base_weights to train on a de-distilled model; the saved LoRA
is then used without the adapter.
"""

import argparse
import logging
from typing import Optional

import torch
from accelerate import Accelerator

from musubi_tuner.dataset.architectures import ARCHITECTURE_MINIMAX_H3_IMAGE, ARCHITECTURE_MINIMAX_H3_IMAGE_FULL
from musubi_tuner.minimax_h3_image import utils as h3_image_utils
from musubi_tuner.minimax_h3_image.model import NUM_STEPS, SIGMA_GRID
from musubi_tuner.moss_image.moss_image_utils import pad_text_features
from musubi_tuner.moss_image_train_network import text_pad_multiple
from musubi_tuner.networks.lora_minimax_h3 import convert_lora_state_dict
from musubi_tuner.training.parser_common import read_config_from_file, setup_parser_common
from musubi_tuner.training.trainer_base import DiTOutput, NetworkTrainer
from musubi_tuner.utils import model_utils

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class MiniMaxH3ImageNetworkTrainer(NetworkTrainer):
    dashboard_model_type = ARCHITECTURE_MINIMAX_H3_IMAGE_FULL

    @property
    def architecture(self) -> str:
        return ARCHITECTURE_MINIMAX_H3_IMAGE

    @property
    def architecture_full_name(self) -> str:
        return ARCHITECTURE_MINIMAX_H3_IMAGE_FULL

    def handle_model_specific_args(self, args: argparse.Namespace):
        self._i2v_training = False
        self._control_training = False
        self.default_guidance_scale = 1.0
        if args.sample_prompts:
            raise ValueError("MiniMax-H3-Image has no sampling during training: remove --sample_prompts and test the saved LoRA.")
        if args.fp8_base or args.fp8_scaled:
            raise ValueError("MiniMax-H3-Image trains on the bf16 DiT only: remove --fp8_base/--fp8_scaled.")
        if args.blocks_to_swap:
            raise ValueError("MiniMax-H3-Image does not support --blocks_to_swap.")
        if args.timestep_sampling != "uniform" or args.min_timestep is not None or args.max_timestep is not None:
            raise ValueError(
                "MiniMax-H3-Image trains on its six sampling sigmas, drawn evenly: use --timestep_sampling uniform "
                "without --min_timestep/--max_timestep."
            )
        if args.weighting_scheme != "none":
            raise ValueError("MiniMax-H3-Image supports --weighting_scheme none only.")

    def convert_weight_keys(self, weights_sd: dict[str, torch.Tensor], network_module):
        return convert_lora_state_dict(weights_sd)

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
        if dit_weight_dtype != torch.bfloat16:
            raise ValueError("MiniMax-H3-Image trains on the bf16 DiT only.")
        return h3_image_utils.load_transformer(
            dit_path,
            device=loading_device,
            attn_mode=attn_mode,
            split_attn=split_attn,
            disable_mmap=args.disable_numpy_memmap,
        )

    def compile_transformer(self, args, transformer):
        return model_utils.compile_transformer(args, transformer, [transformer.blocks], disable_linear=False)

    def scale_shift_latents(self, latents):
        return latents  # normalized by the VAE when cached

    def extra_metadata(self, args: argparse.Namespace) -> dict:
        return {"ss_minimax_h3_image_sigmas": str(list(SIGMA_GRID[:-1]))}

    def get_noisy_model_input_and_timesteps(self, args, noise, latents, timesteps, noise_scheduler, device, dtype):
        """Draw one of the six steps per sample. Timesteps are returned as sigma * 1000."""
        if timesteps is None:
            steps = torch.randint(0, NUM_STEPS, (noise.shape[0],), device=device)
        else:  # --num_timestep_buckets: stratified draws in [0, 1)
            steps = (torch.as_tensor(timesteps, device=device) * NUM_STEPS).long().clamp(0, NUM_STEPS - 1)
        sigma = torch.tensor(SIGMA_GRID, dtype=torch.float32, device=device)[steps]
        s = sigma.view(-1, 1, 1, 1).to(latents.dtype)
        return (1.0 - s) * latents + s * noise, sigma * 1000.0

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
        text, text_lengths = pad_text_features(
            batch["h3_image_text_features"],
            device=accelerator.device,
            dtype=model_utils.str_to_dtype(args.dit_dtype),
            multiple=text_pad_multiple(args),
        )
        grid = torch.tensor(SIGMA_GRID[:-1], dtype=torch.float32, device=timesteps.device) * 1000.0
        steps = (timesteps[:, None] - grid).abs().argmin(dim=1)
        with accelerator.autocast():
            pred = transformer(noisy_model_input.to(accelerator.device), steps, text, text_lengths)
        return DiTOutput(pred=pred, target=latents - noise)


def minimax_h3_image_setup_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--dit_dtype", type=str, default=None, help="data type for the DiT; only bfloat16 (the default) works")
    return parser


def main():
    parser = minimax_h3_image_setup_parser(setup_parser_common())
    args = parser.parse_args()
    args = read_config_from_file(args, parser)

    args.dit_dtype = "bfloat16" if args.dit_dtype is None else args.dit_dtype

    trainer = MiniMaxH3ImageNetworkTrainer()
    trainer.train(args)


if __name__ == "__main__":
    main()
