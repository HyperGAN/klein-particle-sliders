"""Allocation-free product configuration and staged-source identity."""
from pathlib import Path
import hashlib
import json
import math

MODEL = "black-forest-labs/FLUX.2-klein-base-4B"
MODEL_REVISION = "a3b4f4849157f664bdbc776fd7453c2783562f4d"
CORE_REVISION = "9e3a89867cf98109c0cc8e8ef7800449697bfdd9"
PG_VERSION = "0.18.1"
PG_SOURCE_PROFILE = "release-0.18.1"
DIFFUSERS_REVISION = "423ab90580b2847998591669b8326f47b6d14d8b"  # v0.43.0
NATIVE_SOURCE_HASHES = {
    "pipeline_flux2_klein.py": "8afefd06451d2bed0f34b59e930e60383c6a47fc8cebbec74ea30bfcdc7b79a9",
    "transformer_flux2.py": "376e4f613dfd8e69a55e5830a1b44c501397d06cc4a71e4480137e0d31eb96ad",
}
PROTOCOL = "flux2-klein-base4b-native-velocity-v1"
WEIGHT_POLICY = "klein-fresh-raw-no-weight-ema-v1"
SOURCE_PROFILE = "klein-engine-fresh-scoped-init-v2"
INITIALIZATION_POLICY = "klein-kaiming-RMS-QR-zero-up-bank-R2-std1-v1"
EXPECTED = dict(in_channels=128, joint_attention_dim=7680, num_layers=5,
                num_single_layers=20, guidance_embeds=False, patch_size=1)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_architecture(config):
    if any(config.get(key) != value for key, value in EXPECTED.items()):
        raise ValueError("requires exact undistilled FLUX.2-klein-base-4B architecture")


def verify_model(directory):
    root = Path(directory).resolve()
    lock = json.loads((root / "klein-model.lock.json").read_text())
    if lock.get("model") != MODEL or lock.get("revision") != MODEL_REVISION:
        raise ValueError("model identity differs from the pinned Klein base 4B")
    files = lock.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("staged model requires a nonempty file manifest")
    actual = {str(p.relative_to(root)) for folder in ("transformer", "scheduler", "vae", "text_encoder", "tokenizer")
              for p in (root / folder).rglob("*") if p.is_file()}
    actual.add("model_index.json")
    if actual != set(files):
        raise ValueError("staged model file inventory changed")
    for name, expected in files.items():
        relative = Path(name)
        path = (root / relative).resolve()
        # Hugging Face cache symlinks are legal; relative names must be contained.
        if relative.is_absolute() or ".." in relative.parts or file_hash(path) != expected:
            raise ValueError("staged model checksum differs: " + name)
    validate_architecture(json.loads((root / "transformer/config.json").read_text()))
    if json.loads((root / "model_index.json").read_text()).get("_class_name") != "Flux2KleinPipeline":
        raise ValueError("requires the native Flux2KleinPipeline")
    return dict(model=MODEL, revision=MODEL_REVISION, files_sha256=digest(files),
                diffusers_revision=DIFFUSERS_REVISION)


def load_pairs(path):
    pairs = json.loads(Path(path).read_text())
    if not isinstance(pairs, list) or not 2 <= len(pairs) <= 128:
        raise ValueError("supply 2..128 prompt pairs")
    for pair in pairs:
        if (not isinstance(pair, dict) or set(pair) != {"neutral", "positive"}
                or any(not isinstance(v, str) or not v.strip() for v in pair.values())
                or pair["neutral"] == pair["positive"]):
            raise ValueError("each pair requires different nonempty neutral and positive prompts")
    return pairs


def validate_weight_policy(options):
    """Refuse weight averaging before inspecting caches or allocating a model."""
    if options.get("ema_decay") is not None:
        raise ValueError("Klein fresh training requires ema_decay=None and RAW weights; historical EMA cohorts require their original source")


def validate_source_profile(options):
    validate_weight_policy(options)
    if (options.get("pg_version") != PG_VERSION or options.get("pg_source_profile") != PG_SOURCE_PROFILE
            or options.get("initialization_policy") != INITIALIZATION_POLICY):
        raise ValueError("explicit new ParticleGAN 0.18.1/scoped-initialization cohort required; historical packets retain original source")


def rate_overrides(options):
    """Exact common G rate and D/bank multipliers; omission retains PG defaults."""
    result = {key: options[key] for key in ("lr", "d_lr_mult", "prior_lr_mult") if key in options}
    for key, value in result.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(key + " must be a finite positive non-bool common rate option")
    return result


def validate_options(options):
    validate_source_profile(options)
    rate_overrides(options)
    allowed = {"model_dir", "cache_dir", "cache_index_sha256", "device", "base_precision",
               "steps", "batch", "seed", "ema_decay", "critic_width", "response_scale", "sigma",
               "pg_version", "pg_source_profile", "initialization_policy", "lr", "d_lr_mult", "prior_lr_mult"}
    if set(options) - allowed:
        raise ValueError("unknown Klein options: " + str(sorted(set(options) - allowed)))
    for key in ("model_dir", "cache_dir"):
        if not isinstance(options.get(key), str) or not Path(options[key]).is_dir():
            raise ValueError(key + " must be an existing local directory")
    device = options.get("device", "cpu")
    if device != "cpu" and device not in ("cuda:0", "cuda:1"):
        raise ValueError("use cpu, cuda:0 or cuda:1 explicitly")
    if options.get("base_precision", "bfloat16") not in ("float32", "bfloat16"):
        raise ValueError("only FP32/BF16 native bases are supported")
    expected = options.get("cache_index_sha256")
    if not isinstance(expected, str) or file_hash(Path(options["cache_dir"]) / "index.json") != expected:
        raise ValueError("cache_index_sha256 must bind the exact frozen cache")
    for key in ("sigma", "response_scale"):
        value = options.get(key, 1.)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(key + " must be finite and positive")
    if type(options.get("critic_width", 32)) is not int or not 4 <= options.get("critic_width", 32) <= 128:
        raise ValueError("critic_width must be an integer in [4,128]")
