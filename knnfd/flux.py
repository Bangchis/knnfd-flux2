"""Thin wrapper around diffusers' Flux2KleinPipeline: one-step student forward
(differentiable) and multi-step teacher sampling. Mirrors the pipeline's own
__call__ so it stays easy to compare against the diffusers source."""
import torch

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def load_pipe(model, dtype="bf16", device="cuda"):
    from diffusers import Flux2KleinPipeline
    pipe = Flux2KleinPipeline.from_pretrained(model, torch_dtype=DTYPES[dtype]).to(device)
    pipe.set_progress_bar_config(disable=True)
    for m in (pipe.vae, pipe.text_encoder, pipe.transformer):
        m.requires_grad_(False)
    return pipe


def add_lora(transformer, rank, targets):
    from peft import LoraConfig
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=list(targets)))
    return [p for p in transformer.parameters() if p.requires_grad]


@torch.no_grad()
def encode_prompts(pipe, prompts):
    return pipe.encode_prompt(prompt=prompts, device=pipe.transformer.device)


def make_noise(pipe, n, res, generator=None):
    """Packed noise latents (n, seq, C) and their position ids."""
    c = pipe.transformer.config.in_channels // 4
    return pipe.prepare_latents(n, c, res, res, pipe.transformer.dtype, pipe.transformer.device, generator)


def decode(pipe, latents, ids, res):
    h = 2 * (res // (pipe.vae_scale_factor * 2)) // 2
    x = pipe._unpack_latents_with_ids(latents, ids, h, h)
    mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(x.device, x.dtype)
    std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(x.device, x.dtype)
    x = pipe._unpatchify_latents(x * std + mean)
    return pipe.vae.decode(x.to(pipe.vae.dtype), return_dict=False)[0]      # [-1, 1]


def one_step(pipe, noise, ids, prompt_embeds, text_ids, res):
    """Student: a single Euler step from sigma=1 to 0, x0 = noise - v(noise, t=1)."""
    t = torch.ones(noise.shape[0], device=noise.device, dtype=noise.dtype)
    v = pipe.transformer(hidden_states=noise, timestep=t, guidance=None, encoder_hidden_states=prompt_embeds,
                         txt_ids=text_ids, img_ids=ids, return_dict=False)[0]
    return decode(pipe, noise - v, ids, res)


@torch.no_grad()
def teacher_sample(pipe, prompts, res, steps=4, generator=None):
    """Multi-step sampling with the pipeline's own scheduler. Returns images in [-1, 1]."""
    img = pipe(prompt=prompts, height=res, width=res, num_inference_steps=steps, guidance_scale=1.0,
               generator=generator, output_type="pt").images
    return img * 2 - 1
