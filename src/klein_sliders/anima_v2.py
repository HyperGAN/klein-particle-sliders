"""Native paired-form lifecycle. The historical factory keeps its original packet schema."""
from dataclasses import replace
from pathlib import Path
import math

import torch
from particle_sliders.anima_v2 import PROFILE, PairedFormCritic, geometry as formulation
from particle_sliders.anima_v2_attachment import (Cycle28AttentionAdapter, NativeConstruction, PairedFieldRows,
    ProjectionSlice, open_native_training, paired_native_game)
from particle_sliders.backends import FrozenResponseAdapter, bind_native_gradient_checkpointing
from particle_sliders.field_critic import seed_initialization_rng
from particle_sliders.inference import InferenceBackend, InferenceBinding, native_identity
from particle_sliders.lifecycle import Binding, native_cleanup
from particle_sliders.restoration import _restore_all
from .cache import CachedResponses
from .contracts import PROTOCOL, file_hash
from .formulation import BACKEND as NAME
from .lifecycle import INFERENCE_CAPABILITIES, preflight_inference
from .native import NativeRuntime, KleinResponseAdapter, observation
from particle_sliders.lifecycle import Backend
from .lifecycle import CAPABILITIES


def projection_sites(transformer):
    for i, block in enumerate(transformer.transformer_blocks):
        prefix = f"transformer_blocks.{i}.attn."
        attn = block.attn
        for attribute in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"):
            yield ProjectionSlice(prefix + attribute, getattr(attn, attribute))
        yield ProjectionSlice(prefix + "to_out.0", attn.to_out[0])
    for i, block in enumerate(transformer.single_transformer_blocks):
        attn = block.attn
        prefix = f"single_transformer_blocks.{i}.attn."
        width = attn.inner_dim
        for offset, role in enumerate(("q", "k", "v")):
            yield ProjectionSlice(prefix + "to_qkv_mlp_proj." + role, attn.to_qkv_mlp_proj,
                                  output_start=offset * width, output_stop=(offset + 1) * width)
        yield ProjectionSlice(prefix + "to_out.attention", attn.to_out, input_stop=width)


class NativeResponse(KleinResponseAdapter):
    family = "klein-native-paired-form"

    def __init__(self, runtime, adapter):
        self.runtime, self.transformer, self.adapter = runtime, runtime.transformer, adapter
        FrozenResponseAdapter.__init__(self, adapter, model_identity=runtime.identity)
        bind_native_gradient_checkpointing(self.transformer, adapter)

    def metadata(self):
        value = super().metadata()
        value.update(source_profile=PROFILE, architecture=formulation(), particle_bank="particles",
                     fresh_initialization=getattr(self, "fresh_initialization", None))
        return value


def attach(runtime, shape, *, training):
    adapter = Cycle28AttentionAdapter(runtime.transformer, projection_sites(runtime.transformer))
    try:
        adapter.to(device=runtime.device, dtype=torch.float32)
        if training:
            runtime.transformer.enable_gradient_checkpointing()
        return adapter, NativeResponse(runtime, adapter)
    except BaseException:
        adapter.close()
        raise


def validate(options):
    allowed = {"model_dir", "cache_dir", "cache_index_sha256", "device", "base_precision", "steps",
               "batch", "seed", "ema_decay", "lr", "d_lr_mult", "prior_lr_mult"}
    if set(options) - allowed or options.get("ema_decay") is not None:
        raise ValueError("Use the fixed paired-form recipe, RAW weights and supported native options")
    if options.get("device", "cpu") not in ("cpu", "cuda:0", "cuda:1") or options.get("base_precision", "bfloat16") not in ("bfloat16", "float32"):
        raise ValueError("Declare a supported native precision and device")
    for key in ("lr", "d_lr_mult", "prior_lr_mult"):
        if key in options and (type(options[key]) not in (int, float) or not math.isfinite(options[key]) or options[key] <= 0):
            raise ValueError(f"Invalid training rate {key}")
    if file_hash(Path(options["cache_dir"]) / "index.json") != options["cache_index_sha256"]:
        raise ValueError("Frozen cache index differs")


def load_runtime(options):
    return NativeRuntime(options["model_dir"],
                         device=options.get("device", "cpu"), precision=options.get("base_precision", "bfloat16"))


def prepare(options, *, runtime=None, construction=None):
    if not isinstance(construction, NativeConstruction) or construction.config["options"] != options:
        raise ValueError("Use the paired-form train/resume entry for this backend")
    owns = runtime is None
    if owns:
        runtime = load_runtime(options)
    elif str(runtime.device) != options.get("device", "cpu") or runtime.dtype != getattr(torch, options.get("base_precision", "bfloat16")):
        raise ValueError("Borrowed runtime must match the declared placement")
    restore, adapter = native_cleanup(runtime.transformer), None
    def close():
        _restore_all([*([adapter.close] if adapter is not None else []), restore, *([runtime.close] if owns else [])])
    try:
        shape = {}
        source = CachedResponses(options["cache_dir"], runtime, options["cache_index_sha256"])
        rows = PairedFieldRows(source, channel_axis=1)
        devices = [] if runtime.device.type == "cpu" else [runtime.device.index]
        with torch.random.fork_rng(devices=devices):
            seed_initialization_rng(options.get("seed", 7), devices)
            adapter, backend = attach(runtime, shape, training=True)
            critic = PairedFormCritic(rows.response_shape[1], channel_axis=1).to(runtime.device)
            game = paired_native_game(backend, adapter, rows, critic, construction,
                                      response_domain="continuous_field")
        config = dict(architecture=formulation(), geometry=shape, initialization=backend.fresh_initialization)
        spec = NATIVE_BACKEND.specification(backend, model_identity=runtime.identity, protocol=PROTOCOL,
                                           configuration=config)
        return Binding(game, close, inference=spec, before_update=lambda _: bool(rows.identity()),
                       observation=lambda: observation(runtime, adapter))
    except BaseException as primary:
        _restore_all([close], primary=primary)
        raise


def validate_inference(options, spec):
    if set(options) - {"model_dir", "device", "base_precision"}:
        raise ValueError("Unexpected native inference option")
    config = spec.configuration
    if (config.get("architecture") != formulation() or config["initialization"].get("formulation") != PROFILE
            or spec.identity["protocol"] != PROTOCOL):
        raise ValueError("Expected the matching paired-form RAW artifact")


def prepare_inference(options, spec):
    runtime = load_runtime(options)
    adapter = None
    def close():
        _restore_all([*([adapter.close] if adapter is not None else []), runtime.close])
    try:
        shape = spec.configuration["geometry"]
        with torch.random.fork_rng(devices=[]):
            adapter, backend = attach(runtime, shape, training=False)
        backend.fresh_initialization = spec.configuration["initialization"]
        identity = native_identity(backend, model_identity=runtime.identity, protocol=PROTOCOL)
        def response(*, strength, seed, latent, embedding, text_ids, timestep):
            return backend.velocity(dict(embeds=embedding, text_ids=text_ids), latent,
                                    torch.as_tensor(timestep), scale=strength).detach().clone()
        def render(*, strength, seed, images=None, output_type="pil", **native):
            from .render import render_image
            return render_image(runtime, adapter, strength=strength, seed=seed, images=images, output_type=output_type, **native)
        return InferenceBinding(backend.network, identity, close, response=response, render=render,
                                observation=lambda: observation(runtime, adapter))
    except BaseException as primary:
        _restore_all([close], primary=primary)
        raise


NATIVE_BACKEND = InferenceBackend(NAME, replace(INFERENCE_CAPABILITIES, generator_arm="routed_particle_gan"),
                                  prepare_inference, validate_inference, preflight=preflight_inference)
BACKEND = Backend(NAME, CAPABILITIES, prepare, validate)


def open_training(config, *, resume=None, **staged):
    return open_native_training(BACKEND, config, resume=resume, **staged)
