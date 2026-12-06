"""Check pretrained FLUX.2 Klein base 4B CPU responses with deterministic, synthetic native conditioning."""

import argparse
import json
import resource
import time
from importlib.metadata import version
from pathlib import Path

import torch
from klein_sliders import anima_v2 as product
from klein_sliders.contracts import file_hash


def inputs(runtime, generator):
    cfg = runtime.transformer.config
    latent = torch.randn(1, cfg.in_channels, 2, 2, generator=generator)
    embeds = torch.randn(1, 3, cfg.joint_attention_dim, generator=generator)
    return (
        {},
        latent,
        dict(embeds=embeds, text_ids=runtime.helper._prepare_text_ids(embeds)),
    )


def frozen_response(runtime, latent, condition, timestep):
    z = latent.to(runtime.dtype)
    helper = runtime.helper
    ids = helper._prepare_latent_ids(z)
    value = runtime.transformer(
        hidden_states=helper._pack_latents(z),
        timestep=timestep.to(z) / 1000.0,
        encoder_hidden_states=condition["embeds"].to(z),
        txt_ids=condition["text_ids"],
        img_ids=ids,
        guidance=None,
        return_dict=False,
    )[0]
    return helper._unpack_latents_with_ids(value, ids, z.shape[2], z.shape[3]).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(19)
    generator = torch.Generator().manual_seed(19)
    start = time.monotonic()
    lock_sha = file_hash(args.model_dir / "klein-model.lock.json")
    options = dict(
        model_dir=str(args.model_dir), device="cpu", base_precision="bfloat16"
    )
    print("Validating and loading frozen model", flush=True)
    runtime = product.load_runtime(options)
    adapter = None
    try:
        shape, latent, condition = inputs(runtime, generator)
        timestep = torch.tensor([500.0])
        with torch.no_grad():
            print("Computing original native response", flush=True)
            original = frozen_response(runtime, latent, condition, timestep)
            adapter, backend = product.attach(runtime, shape, training=False)
            print("Computing native OFF and zero-up ON", flush=True)
            off = backend.velocity(condition, latent, timestep, scale=0.0)
            fresh = backend.velocity(condition, latent, timestep, scale=1.0)
            bit_view = lambda value: value.contiguous().view(torch.uint8)
            if not torch.equal(bit_view(off), bit_view(original)) or not torch.equal(
                bit_view(fresh), bit_view(original)
            ):
                raise ValueError(
                    "Native OFF/fresh ON differed from original model response"
                )
            # Give only the final attention output branch a known nonzero up. No training.
            site = adapter.names[-1]
            if not site.endswith("attention"):
                raise ValueError("Expected the final single-stream attention output")
            adapter.branches[-1].up.weight.normal_(std=0.1, generator=generator)
            print("Computing controlled final-output perturbation", flush=True)
            on = backend.velocity(condition, latent, timestep, scale=1.0)
            delta = on - off
            if not torch.isfinite(delta).all() or delta.abs().max() == 0:
                raise ValueError(
                    "Controlled nonzero adapter failed to change the native response"
                )
        record = dict(
            qualification="pretrained BF16 CPU native attachment and response",
            trained_steps=0,
            model=runtime.identity["model"],
            revision=runtime.identity["revision"],
            model_lock_sha256=lock_sha,
            diffusers=version("diffusers"),
            particlegan=version("particlegan"),
            torch=str(torch.__version__),
            seed=19,
            native_response_shape=list(on.shape),
            projection_sites=len(adapter.names),
            off_bit_exact=True,
            fresh_on_bit_exact=True,
            perturbed_projection=site,
            perturbed_up_normal_std=0.1,
            perturbation_response_rms=float(delta.square().mean().sqrt()),
            perturbation_response_max=float(delta.abs().max()),
            peak_process_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 2**20,
            cpu_threads=torch.get_num_threads(),
            wall_seconds=round(time.monotonic() - start, 2),
        )
        args.output.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
        print(json.dumps(record), flush=True)
    finally:
        if adapter is not None:
            adapter.close()
        runtime.close()


if __name__ == "__main__":
    main()
