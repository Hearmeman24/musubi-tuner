import argparse
import dataclasses
import gc
import logging
import os
from typing import Optional

try:
    from typing import assert_never
except ImportError:  # Python 3.10
    from typing_extensions import assert_never

import numpy as np
import torch
from accelerate import Accelerator

from musubi_tuner.dataset.image_video_dataset import ARCHITECTURE_IDEOGRAM4, ARCHITECTURE_IDEOGRAM4_FULL
from musubi_tuner.ideogram4 import ideogram4_utils
from musubi_tuner.ideogram4.guidance_loss import GuidanceLoss, validate_guidance_loss_args
from musubi_tuner.ideogram4.sampler_configs import PRESETS
from musubi_tuner.ideogram4.variants import (
    SPECS,
    CfgMode,
    Ideogram4Variant,
    SamplingSettings,
    resolve_sampling_settings,
    validate_sampler_preset,
)
from musubi_tuner.training.parser_common import read_config_from_file, setup_parser_common
from musubi_tuner.training.sampling_prompts import load_prompts
from musubi_tuner.training.trainer_base import DIRECT_TIMESTEP_SAMPLING_METHODS, DiTOutput, NetworkTrainer
from musubi_tuner.utils import model_utils
from musubi_tuner.utils.device_utils import clean_memory_on_device

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# text length bucket for compiled runs: captions vary by a few hundred tokens, so a 64-token step gives a handful
# of shapes for at most 63 masked tokens (~1.5% of a 1024px sequence)
TEXT_PAD_MULTIPLE_COMPILED = 64


class Ideogram4NetworkTrainer(NetworkTrainer):
    def __init__(self):
        super().__init__()
        self.unconditional_transformer = None
        # Attention backend selected for the conditional DiT, reused for the unconditional DiT so both
        # share the same attention path during asymmetric-CFG LoRA sampling.
        self._attn_mode = "torch"
        self._split_attn = False
        # resolved once in handle_model_specific_args from the DiT checkpoint header
        self._variant: Ideogram4Variant | None = None
        self._sampling: SamplingSettings | None = None
        # resolved once in on_train_start; None = guidance loss off
        self._guidance_loss: GuidanceLoss | None = None

    @property
    def architecture(self) -> str:
        return ARCHITECTURE_IDEOGRAM4

    @property
    def architecture_full_name(self) -> str:
        return ARCHITECTURE_IDEOGRAM4_FULL

    def handle_model_specific_args(self, args: argparse.Namespace):
        self._i2v_training = False
        self._control_training = False
        self.default_guidance_scale = 7.0
        self.default_discrete_flow_shift = 1.0
        if args.blocks_to_swap is not None and args.blocks_to_swap > 33:
            raise ValueError("--blocks_to_swap for Ideogram 4 must be <= 33")
        if args.sample_prompts and (args.text_encoder is None or args.vae is None):
            raise ValueError("--sample_prompts for Ideogram 4 requires --text_encoder and --vae")
        # compute_loss() uses a plain mean MSE and intentionally ignores the SD3 timestep
        # weighting, so reject a non-default --weighting_scheme rather than silently dropping it.
        if args.weighting_scheme != "none":
            raise ValueError("Ideogram 4 currently supports --weighting_scheme none only.")
        validate_guidance_loss_args(args)
        # the variant decides the sampler defaults and the CFG mode; detect it from the DiT keys once
        self._variant = ideogram4_utils.detect_ideogram4_variant(args.dit)
        self._sampling = resolve_sampling_settings(SPECS[self._variant], args, lora_sampling=True)
        logger.info(
            "Ideogram DiT variant %s: sampler_preset=%s initial_sigma=%s cfg_mode=%s",
            self._variant.value,
            self._sampling.sampler_preset,
            self._sampling.initial_sigma,
            self._sampling.cfg_mode.value,
        )
        if args.unconditional_dit and self._sampling.cfg_mode != CfgMode.UNCOND_DIT:
            logger.warning(
                "Ignoring --unconditional_dit for Ideogram 4 LoRA sampling. "
                "LoRA training only adapts the conditional DiT, so sampling defaults to single-DiT CFG. "
                "Pass --use_unconditional_dit_for_lora_sampling to opt into the old asymmetric CFG path."
            )

    def process_sample_prompts(
        self,
        args: argparse.Namespace,
        accelerator: Accelerator,
        sample_prompts: str,
    ):
        prompts = load_prompts(sample_prompts)
        device = accelerator.device

        logger.info("Encoding Ideogram 4 sample prompts")
        tokenizer = ideogram4_utils.load_ideogram4_tokenizer()
        text_encoder = ideogram4_utils.load_ideogram4_text_encoder(
            args.text_encoder,
            device=device,
            dtype=torch.bfloat16,
            disable_mmap=args.disable_numpy_memmap,
        )

        sample_parameters = []
        cfg_mode = self._sampling.cfg_mode
        spec = SPECS[self._variant]
        with torch.no_grad():
            for prompt_dict in prompts:
                prompt = prompt_dict.get("prompt", "")
                negative_prompt = prompt_dict.get("negative_prompt")
                if "sampler_preset" in prompt_dict:
                    validate_sampler_preset(spec, prompt_dict["sampler_preset"])
                if args.validate_caption_structure:
                    ideogram4_utils.validate_prompt(prompt, warn_only=args.warn_on_caption_issues)
                prompt_dict = prompt_dict.copy()
                prompt_dict["i4_llm_features"] = ideogram4_utils.encode_prompt_to_features(
                    tokenizer, text_encoder, prompt, device
                ).cpu()
                if cfg_mode == CfgMode.SINGLE_DIT:
                    prompt_dict["i4_unconditional_llm_features"] = ideogram4_utils.encode_prompt_to_features(
                        tokenizer, text_encoder, negative_prompt or "", device
                    ).cpu()
                elif cfg_mode in (CfgMode.UNCOND_DIT, CfgMode.NONE):
                    if negative_prompt is not None:
                        logger.warning(f"Ideogram sampling with cfg_mode={cfg_mode.value} ignores negative_prompt.")
                else:
                    assert_never(cfg_mode)
                sample_parameters.append(prompt_dict)

        del tokenizer, text_encoder
        gc.collect()
        clean_memory_on_device(device)
        return sample_parameters

    def on_before_sample_images(
        self,
        accelerator: Accelerator,
        args,
        epoch,
        steps,
        vae,
        transformer,
        network,
        sample_parameters,
        dit_dtype,
    ) -> None:
        if self._sampling.cfg_mode == CfgMode.UNCOND_DIT and self.unconditional_transformer is None:
            logger.info(f"Loading Ideogram 4 unconditional DiT from {args.unconditional_dit}")
            self.unconditional_transformer = ideogram4_utils.load_ideogram4_transformer(
                args.unconditional_dit,
                device=accelerator.device,
                dtype=dit_dtype,
                expected_model_type=ideogram4_utils.IDEOGRAM4_UNCOND_MODEL_TYPE,
                disable_mmap=args.disable_numpy_memmap,
                attn_mode=self._attn_mode,
                split_attn=self._split_attn,
            )

    def on_after_sample_images(
        self,
        accelerator: Accelerator,
        args,
        epoch,
        steps,
        vae,
        transformer,
        network,
        sample_parameters,
        dit_dtype,
    ) -> None:
        if self.unconditional_transformer is not None:
            self.unconditional_transformer.to("cpu")
            del self.unconditional_transformer
            self.unconditional_transformer = None
            clean_memory_on_device(accelerator.device)

    def do_inference(
        self,
        accelerator,
        args,
        sample_parameter,
        vae,
        dit_dtype,
        transformer,
        discrete_flow_shift,
        sample_steps,
        width,
        height,
        frame_count,
        generator,
        do_classifier_free_guidance,
        guidance_scale,
        cfg_scale,
        image_path=None,
        control_video_path=None,
    ):
        del discrete_flow_shift, sample_steps, frame_count, generator, do_classifier_free_guidance, guidance_scale, cfg_scale
        height = (height // ideogram4_utils.IDEOGRAM4_IMAGE_PATCH) * ideogram4_utils.IDEOGRAM4_IMAGE_PATCH
        width = (width // ideogram4_utils.IDEOGRAM4_IMAGE_PATCH) * ideogram4_utils.IDEOGRAM4_IMAGE_PATCH
        sampler_preset = sample_parameter.get("sampler_preset", self._sampling.sampler_preset)
        features = sample_parameter["i4_llm_features"].to(torch.float32)
        unconditional_features = sample_parameter.get("i4_unconditional_llm_features")
        if unconditional_features is not None:
            unconditional_features = unconditional_features.to(torch.float32)
        vae.to(accelerator.device)
        vae.eval()
        conditional_transformer = accelerator.unwrap_model(transformer, keep_fp32_wrapper=False)
        # Sampling runs under the caller's accelerator.autocast() (see NetworkTrainer.sample_images), so
        # it follows --mixed_precision exactly like training's call_dit(). This used to force autocast off
        # to dodge a checkerboard, but the real cause was Ideogram4MRoPE losing precision under autocast;
        # now that MRoPE pins its frequency matmul to fp32, autocast sampling is safe and we let the
        # mixed-precision regime match between training and sampling.
        images = ideogram4_utils.generate_images(
            conditional_transformer=conditional_transformer,
            unconditional_transformer=self.unconditional_transformer,
            autoencoder=vae,
            text_features=[features],
            unconditional_text_features=[unconditional_features] if unconditional_features is not None else None,
            height=height,
            width=width,
            sampler_preset=sampler_preset,
            device=accelerator.device,
            cfg_mode=self._sampling.cfg_mode,
            seed=sample_parameter.get("seed", None),
            show_progress=True,
            initial_sigma=self._sampling.initial_sigma,
        )
        arr = np.asarray(images[0]).astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
        return tensor

    def load_vae(self, args: argparse.Namespace, vae_dtype: torch.dtype, vae_path: str):
        del vae_path
        logger.info(f"Loading Ideogram 4 VAE from {args.vae}")
        vae = ideogram4_utils.load_ideogram4_autoencoder(
            args.vae,
            device="cpu",
            dtype=vae_dtype,
            disable_mmap=args.disable_numpy_memmap,
        )
        vae.eval()
        return vae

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
        del accelerator, dit_weight_dtype
        self._attn_mode = attn_mode
        self._split_attn = split_attn
        model = ideogram4_utils.load_ideogram4_transformer(
            dit_path,
            device=loading_device,
            dtype=model_utils.str_to_dtype(args.dit_dtype),
            expected_model_type=ideogram4_utils.IDEOGRAM4_COND_MODEL_TYPE,
            disable_mmap=args.disable_numpy_memmap,
            attn_mode=attn_mode,
            split_attn=split_attn,
        )
        if self._variant is not None and model.variant != self._variant:
            raise ValueError(f"{dit_path} loaded as {model.variant.value}, but --dit was detected as {self._variant.value}")
        return model

    def on_train_start(self, args, accelerator, network, transformer, optimizer) -> None:
        self._guidance_loss = GuidanceLoss.from_args(args)
        if self._guidance_loss is not None:
            logger.info(
                "Ideogram guidance loss: scale=%s sigma_min=%s uncond=%s (%d tokens)",
                self._guidance_loss.scale,
                self._guidance_loss.sigma_min,
                args.ideogram4_guidance_loss_uncond_cache,
                self._guidance_loss.uncond_features.shape[0],
            )

    def extra_metadata(self, args: argparse.Namespace) -> dict:
        metadata = {
            "ss_ideogram4_variant": self._variant.value if self._variant is not None else "",
            "ss_ideogram4_shift_alpha": str(args.ideogram4_shift_alpha),
            "ss_ideogram4_guidance_loss_scale": str(args.ideogram4_guidance_loss_scale),
        }
        if float(args.ideogram4_guidance_loss_scale) > 0.0:
            metadata["ss_ideogram4_guidance_loss_sigma_min"] = str(args.ideogram4_guidance_loss_sigma_min)
            metadata["ss_ideogram4_guidance_loss_uncond_cache"] = os.path.basename(args.ideogram4_guidance_loss_uncond_cache)
        return metadata

    def compile_transformer(self, args, transformer):
        return model_utils.compile_transformer(args, transformer, [transformer.layers], disable_linear=self.blocks_to_swap > 0)

    def scale_shift_latents(self, latents):
        # Transform raw VAE latents into the model's normalized token-grid space
        # (per-channel (latents - shift) / scale). This is the designated latents-transform
        # hook (cf. Z-Image), called by the base training loop before noise sampling, so the
        # base process_batch can build the noisy input directly in model space. Keeping the
        # transform here lets this trainer override only call_dit and compute_loss instead of
        # reimplementing the whole batch flow.
        return ideogram4_utils.normalize_token_grid(latents)

    def _guidance_uncond_features(self, device: torch.device) -> torch.Tensor:
        """The blank-prompt features on the training device, moved there once."""
        features = self._guidance_loss.uncond_features
        if features.device != device:
            self._guidance_loss = dataclasses.replace(self._guidance_loss, uncond_features=features.to(device))
        return self._guidance_loss.uncond_features

    @staticmethod
    def _text_pad_multiple(args: argparse.Namespace) -> int:
        """Round the batch's text length up to this many tokens. Only under --compile: it bounds the number of
        distinct sequence lengths the compiled blocks see (padding is masked, so image outputs are unchanged);
        eager runs keep the exact batch maximum."""
        return TEXT_PAD_MULTIPLE_COMPILED if getattr(args, "compile", False) else 1

    def _dit_forward(
        self,
        args: argparse.Namespace,
        accelerator: Accelerator,
        model,
        text_features: list[torch.Tensor],
        noisy_model_input: torch.Tensor,
        model_t: torch.Tensor,
        network_dtype: torch.dtype,
        *,
        text_pad_multiple: int = 1,
    ) -> torch.Tensor:
        """One DiT forward on an image token grid; returns the (B, C, H, W) velocity (clean - noise).

        Shared by the training forward and the no-grad blank-prompt forward of the guidance loss.
        Inputs go to the DiT in its compute dtype (bf16): the DiT casts them to that dtype first thing, so
        handing it fp32 copies only cost memory traffic.
        """
        bsize, _, grid_h, grid_w = noisy_model_input.shape
        image_height = grid_h * ideogram4_utils.IDEOGRAM4_IMAGE_PATCH
        image_width = grid_w * ideogram4_utils.IDEOGRAM4_IMAGE_PATCH
        input_dtype = ideogram4_utils.dit_compute_dtype(model, default=network_dtype)
        inputs = ideogram4_utils.build_sequence_inputs_from_features(
            text_features,
            image_height,
            image_width,
            device=accelerator.device,
            dtype=input_dtype,
            text_pad_multiple=text_pad_multiple,
        )

        image_tokens = ideogram4_utils.flatten_token_grid(noisy_model_input).to(device=accelerator.device, dtype=input_dtype)
        x = torch.nn.functional.pad(image_tokens, (0, 0, 0, int(inputs["max_text_tokens"])))  # zero text positions

        # Run the DiT under accelerator.autocast() like every other architecture, so --mixed_precision
        # selects the compute regime: bf16 -> autocast mixed precision (LoRA computed in bf16), and the
        # default 'no' -> a true no-op, i.e. fp32 LoRA over the bf16 base (the previous Ideogram 4
        # behaviour, unchanged). This is only safe because Ideogram4MRoPE forces its frequency matmul to
        # fp32 internally; without that guard autocast would collapse the image RoPE positions to a single
        # value (offset 2**16, below bf16 resolution) and produce a flat checkerboard.
        # (Gradient checkpointing is non-reentrant, so the inputs need no requires_grad.)
        with accelerator.autocast():
            model_pred = model(
                llm_features=inputs["llm_features"],
                x=x,
                t=model_t,
                position_ids=inputs["position_ids"],
                attention_mask=inputs["attention_mask"],
                indicator=inputs["indicator"],
                text_lengths=inputs["text_lengths"],
            )
        model_pred = model_pred[:, : int(inputs["num_image_tokens"])]
        return ideogram4_utils.unflatten_token_grid(model_pred, grid_h, grid_w)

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
        del kwargs
        model = transformer
        text_features = batch["i4_llm_features"]

        # Training samples use t=0 as clean and t=1 as noise. The Ideogram 4
        # transformer uses the inverse convention: t=0 is noise and t=1 is clean.
        raw_timestep = timesteps.to(accelerator.device, dtype=torch.float32)
        if getattr(args, "timestep_sampling", "sigma") in DIRECT_TIMESTEP_SAMPLING_METHODS:
            model_t = ((1001.0 - raw_timestep) / 1000.0).clamp(0.0, 1.0)
        else:
            model_t = (1.0 - raw_timestep / 1000.0).clamp(0.0, 1.0)

        # plain flow target in the model's convention (clean - noise)
        target = latents - noise
        guidance_log: dict[str, float] = {}
        if self._guidance_loss is not None:
            # noise level of each sample (1 = pure noise); the gate keeps the guidance target where it matters.
            # One host read of the gate (the GPU queue is nearly empty here); everything after indexes with it.
            gate = self._guidance_loss.gate(1.0 - model_t)
            gated = [i for i, on in enumerate(gate.tolist()) if on]
            guidance_log["guidance/applied_fraction"] = len(gated) / len(gate)
            if gated:
                # the blank-prompt forward runs before the grad forward so the block-swap offloader keeps
                # its forward->backward alternation; the LoRA stays active, as at inference
                index = torch.tensor(gated, device=accelerator.device)
                uncond_features = self._guidance_uncond_features(accelerator.device)
                with torch.no_grad():
                    uncond_pred = self._dit_forward(
                        args,
                        accelerator,
                        model,
                        [uncond_features] * len(gated),
                        noisy_model_input.index_select(0, index.to(noisy_model_input.device)),
                        model_t.index_select(0, index),
                        network_dtype,
                    )
                target, gap_log = self._guidance_loss.apply(target, uncond_pred.to(target.device), gate.to(target.device))
                guidance_log.update(gap_log)

        model_pred = self._dit_forward(
            args,
            accelerator,
            model,
            text_features,
            noisy_model_input,
            model_t,
            network_dtype,
            text_pad_multiple=self._text_pad_multiple(args),
        )
        return DiTOutput(pred=model_pred, target=target, extra={"guidance_log": guidance_log})

    def compute_loss(
        self,
        args: argparse.Namespace,
        output: DiTOutput,
        timesteps: torch.Tensor,
        noise_scheduler,
        dit_dtype: torch.dtype,
        network_dtype: torch.dtype,
        global_step: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Plain mean MSE in flow-matching velocity space. Ideogram 4 does not use the
        # SD3 weighting_scheme, so this owns the full loss formulation rather than
        # augmenting super().compute_loss (which would apply that weighting).
        del noise_scheduler, dit_dtype, global_step
        pred = output.pred.to(network_dtype)
        target = output.target.to(network_dtype)
        loss = torch.nn.functional.mse_loss(pred, target, reduction="mean")

        loss_metrics = dict(output.extra.get("guidance_log", {}))
        if getattr(args, "log_loss_stats", False):
            with torch.no_grad():
                pred_f = pred.detach().float()
                target_f = target.detach().float()
                pred_rms = pred_f.square().mean().sqrt()
                target_rms = target_f.square().mean().sqrt()
                denom = (pred_rms * target_rms).clamp_min(1e-8)
                loss_metrics |= {
                    "loss/zero_pred": target_f.square().mean().item(),
                    "loss/flipped_pred": torch.nn.functional.mse_loss(-pred_f, target_f, reduction="mean").item(),
                    "loss/pred_rms": pred_rms.item(),
                    "loss/target_rms": target_rms.item(),
                    "loss/pred_target_cosine": ((pred_f * target_f).mean() / denom).item(),
                    "timestep/mean": timesteps.detach().float().mean().item(),
                    "timestep/min": timesteps.detach().float().min().item(),
                    "timestep/max": timesteps.detach().float().max().item(),
                }
        return loss, loss_metrics


def ideogram4_setup_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.set_defaults(timestep_sampling="ideogram4_shift")
    parser.add_argument("--unconditional_dit", type=str, default=None, help="unconditional Ideogram 4 DiT safetensors path")
    parser.add_argument(
        "--use_unconditional_dit_for_lora_sampling",
        action="store_true",
        help=(
            "opt into official asymmetric CFG during LoRA training samples; by default LoRA sampling uses single-DiT CFG "
            "because only the conditional DiT is trained"
        ),
    )
    parser.add_argument(
        "--text_encoder", type=str, default=None, help="Qwen3-VL BF16 text encoder safetensors path; only needed for sampling"
    )
    parser.add_argument("--dit_dtype", type=str, default=None, help="data type for Ideogram 4 DiT, default is bfloat16")
    parser.add_argument(
        "--sampler_preset",
        type=str,
        default=None,
        choices=sorted(PRESETS.keys()),
        help="sampler preset for training samples (default: V4_DEFAULT_20 for Ideogram 4, V4_6_TURBO_12 for 4.6)",
    )
    parser.add_argument(
        "--initial_sigma",
        type=float,
        default=None,
        help="override the first denoising sigma for sampling (default: 1.004 for Ideogram 4, none for 4.6)",
    )
    parser.add_argument(
        "--ideogram4_shift_alpha",
        type=float,
        default=0.5,
        help="resolution-shift strength of --timestep_sampling ideogram4_shift (0.5 = Ideogram 4; 4.6's schedule uses 0.25)",
    )
    parser.add_argument(
        "--ideogram4_guidance_loss_scale",
        type=float,
        default=0.0,
        help="guidance loss for CFG-distilled DiTs (4.6): train toward uncond + scale*(target - uncond), with uncond a"
        " no-grad blank-prompt forward of the LoRA-active model (0 = off). Requires --ideogram4_guidance_loss_uncond_cache",
    )
    parser.add_argument(
        "--ideogram4_guidance_loss_sigma_min",
        type=float,
        default=0.0,
        help="apply the guidance loss only to samples whose noise level sigma is >= this (0 = all samples)",
    )
    parser.add_argument(
        "--ideogram4_guidance_loss_uncond_cache",
        type=str,
        default=None,
        help="blank-prompt features for the guidance loss, written by ideogram4_cache_text_encoder_outputs.py --uncond_output",
    )
    parser.add_argument(
        "--log_loss_stats", action="store_true", help="log Ideogram 4 prediction/target diagnostics during training"
    )
    # Deprecated compatibility knobs. Ideogram 4 now uses the shared
    # --timestep_sampling path, so these legacy values are intentionally ignored.
    parser.add_argument("--ideogram4_timestep_mu", type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument("--ideogram4_timestep_std", type=float, default=1.0, help=argparse.SUPPRESS)
    parser.add_argument(
        "--validate_caption_structure",
        action="store_true",
        help="validate official structured JSON sample prompts; ordinary prompts are accepted by default",
    )
    parser.add_argument(
        "--warn_on_caption_issues",
        action="store_true",
        help="warn instead of failing on sample caption verifier issues when --validate_caption_structure is enabled",
    )
    return parser


def main():
    parser = setup_parser_common()
    parser = ideogram4_setup_parser(parser)
    args = parser.parse_args()
    args = read_config_from_file(args, parser)

    args.dit_dtype = "bfloat16" if args.dit_dtype is None else args.dit_dtype
    args.vae_dtype = "bfloat16" if args.vae_dtype is None else args.vae_dtype

    trainer = Ideogram4NetworkTrainer()
    trainer.train(args)


if __name__ == "__main__":
    main()
