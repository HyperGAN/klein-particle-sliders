"""Explicit commands; the default plan never imports torch or allocates a device."""
import argparse
import json
from pathlib import Path
from .contracts import (MODEL, MODEL_REVISION, CORE_REVISION, DIFFUSERS_REVISION,
                        PROTOCOL, WEIGHT_POLICY, SOURCE_PROFILE, INITIALIZATION_POLICY, file_hash, load_pairs, validate_source_profile, validate_weight_policy)


def _discard_uncheckpointed_metrics(path, completed):
    """Check the committed portion before dropping any speculative tail."""
    if not path.exists():
        return
    previous = None
    with path.open("r+b") as stream:
        while line := stream.readline():
            offset = stream.tell() - len(line)
            if previous == completed:
                stream.truncate(offset)
                return
            try:
                step = json.loads(line)["step"]
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError("malformed committed metrics before the FULL step") from error
            if type(step) is not int or not 1 <= step <= completed or (
                    previous is not None and step != previous + 1):
                raise ValueError("metrics must be consecutive through the FULL step")
            previous = step
            if not line.endswith(b"\n") and step == completed:
                stream.write(b"\n")
        if previous != completed:
            raise ValueError("metrics end before the FULL step")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Native FLUX.2 Klein base 4B Particle Sliders")
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="allocation-free training plan")
    plan.add_argument("--config", default="configs/diffuse-light.json")
    stage = sub.add_parser("stage-model", help="download the pinned pretrained snapshot; no GPU")
    stage.add_argument("--directory", required=True)
    cache = sub.add_parser("cache", help="prepare frozen native teacher velocities; scheduler admission first")
    cache.add_argument("--model-dir", required=True)
    cache.add_argument("--pairs", required=True)
    cache.add_argument("--output", required=True)
    cache.add_argument("--device", choices=["cpu", "cuda:0", "cuda:1"], required=True)
    cache.add_argument("--encode-on-device", action="store_true",
                       help="keep the frozen text encoder on the selected CUDA device through cache creation")
    cache.add_argument("--size", type=int, default=512)
    cache.add_argument("--steps", type=int, default=8)
    cache.add_argument("--seeds", type=int, nargs="+", default=[7, 19])
    train = sub.add_parser("train", help="train/resume through shared core; scheduler admission first")
    train.add_argument("--config", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--resume")
    train.add_argument("--stop-after", type=int)
    train.add_argument("--export-policy", choices=("paired-up-v2", "raw"),
                       help="fresh delivery defaults to paired-up-v2, unmarked resumes keep raw")
    render = sub.add_parser("render", help="native cache-independent RAW export to matched OFF/ON PNGs")
    render.add_argument("--model-dir", required=True)
    render.add_argument("--export", dest="artifact", required=True)
    render.add_argument("--output", required=True)
    render.add_argument("--prompt", required=True)
    render.add_argument("--seed", type=int, default=7)
    render.add_argument("--size", type=int, choices=[256,512], default=512)
    render.add_argument("--steps", type=int, default=8)
    render.add_argument("--strength", type=float, default=1.)
    render.add_argument("--device", choices=["cpu","cuda:0","cuda:1"], required=True)
    render.add_argument("--base-precision", choices=["float32","bfloat16"], default="bfloat16")
    args = parser.parse_args(argv)

    if args.command == "render":
        from .render import render_pair
        if str(args.artifact).endswith(".safetensors"):
            from .merge import render_pair
        result = render_pair(artifact=args.artifact, model_dir=args.model_dir, output=args.output,
            prompt=args.prompt, seed=args.seed, size=args.size, steps=args.steps,
            strength=args.strength, device=args.device, precision=args.base_precision)
        print(json.dumps(result, indent=2))
        return

    if args.command == "plan":
        config = json.loads(Path(args.config).read_text())
        # Weight averaging is refused for every backend before any routing or import.
        validate_weight_policy(config["options"])
        from .formulation import CYCLE28_PROFILE, JOINT2_BACKEND, PAIRED_BACKENDS, PROFILE, training_config
        config = training_config(config)
        options = config["options"]
        if config["backend"] in PAIRED_BACKENDS:
            profile = PROFILE if config["backend"] == JOINT2_BACKEND else CYCLE28_PROFILE
            print(json.dumps(dict(model=MODEL, model_revision=MODEL_REVISION, formulation=profile,
                selection="raw", ema_decay=None, config=config, pretrained_qualified=False), indent=2))
            return
        validate_source_profile(options)
        print(json.dumps(dict(model=MODEL, model_revision=MODEL_REVISION, core_revision=CORE_REVISION,
            diffusers_revision=DIFFUSERS_REVISION, protocol=PROTOCOL,
            weight_policy=WEIGHT_POLICY, source_profile=SOURCE_PROFILE, initialization_policy=INITIALIZATION_POLICY, selection="raw", config=config,
            staged_model=Path(options["model_dir"], "klein-model.lock.json").is_file(),
            frozen_cache=Path(options["cache_dir"], "index.json").is_file(),
            qualification="New source: stdlib policy checks only; matching native CPU/pretrained/GPU conformance pending",
            next="Qualify matching isolated native CPU environment first; then stage model/cache and coordinate bounded native GPU work"),
            indent=2))
        return

    if args.command == "stage-model":
        from huggingface_hub import snapshot_download
        from .contracts import validate_architecture
        directory = Path(args.directory)
        if directory.exists():
            raise FileExistsError("use a fresh directory for a pinned snapshot")
        snapshot_download(MODEL, revision=MODEL_REVISION, local_dir=directory,
            allow_patterns=["model_index.json", "transformer/*", "scheduler/*", "vae/*",
                            "text_encoder/*", "tokenizer/*"])
        validate_architecture(json.loads((directory / "transformer/config.json").read_text()))
        files = {str(p.relative_to(directory)): file_hash(p)
                 for folder in ("transformer", "scheduler", "vae", "text_encoder", "tokenizer")
                 for p in (directory / folder).rglob("*") if p.is_file()}
        files["model_index.json"] = file_hash(directory / "model_index.json")
        lock = dict(model=MODEL, revision=MODEL_REVISION, files=files)
        (directory / "klein-model.lock.json").write_text(json.dumps(lock, indent=2) + "\n")
        print(json.dumps(dict(directory=str(directory), files=len(files), model_revision=MODEL_REVISION)))
        return

    if args.command == "cache":
        pairs = load_pairs(args.pairs)
        if (not 1 <= len(args.seeds) <= 16 or len(set(args.seeds)) != len(args.seeds)
                or any(not 0 <= seed < 2**63 - 100 for seed in args.seeds)
                or len(pairs) * len(args.seeds) * args.steps > 4096):
            raise ValueError("supply 1..16 unique nonnegative seeds and at most 4096 rows")
        from .native import NativeRuntime
        from .adapter import ParticleAdapter
        from .cache import prepare_cache
        runtime = NativeRuntime(args.model_dir, device=args.device, encoder=True,
                                encoder_on_device=args.encode_on_device)
        adapter = None
        try:
            adapter = ParticleAdapter(runtime.transformer).to(runtime.device)
            index_hash = prepare_cache(runtime, adapter, pairs, args.output,
                                       seeds=args.seeds, size=args.size, steps=args.steps)
            print(json.dumps(dict(cache=args.output, cache_index_sha256=index_hash)))
        finally:
            if adapter is not None:
                adapter.close()
            runtime.close()
        return

    from .formulation import PAIRED_BACKENDS, training_config
    raw_config = json.loads(Path(args.config).read_text())
    validate_weight_policy(raw_config["options"])
    raw_config = training_config(raw_config, resuming=args.resume is not None)
    if raw_config["backend"] not in PAIRED_BACKENDS:
        validate_source_profile(raw_config["options"])
    from particle_sliders.lifecycle import SessionConfig
    from filelock import FileLock
    config = SessionConfig.from_dict(raw_config)
    root = Path(args.output)
    try:
        root.mkdir(parents=True)
        fresh = True
    except FileExistsError:
        if not args.resume or not (root / "session.json").is_file():
            raise FileExistsError("existing output requires explicit resume")
        fresh = False
    with FileLock(root / ".training.lock", timeout=0):
        _train_in_directory(args, config, root, fresh)


def _train_in_directory(args, config, root, fresh):
    from . import open_training
    from particle_sliders.execution.session_worker import deliver_native, export_policy, receipt_path, save_checkpoint
    checkpoint = root / "training.pt"
    metrics_path = root / "metrics.jsonl"
    export = root / "native-inference.pt"
    resume = args.resume
    if not fresh:
        if json.loads((root / "session.json").read_text()) != config.as_dict():
            raise ValueError("resume configuration must match the original session exactly")
        if (not checkpoint.is_file() or
                (not checkpoint.samefile(args.resume) and file_hash(checkpoint) != file_hash(args.resume))):
            raise ValueError("existing output requires its latest FULL checkpoint; use a fresh output for a fork")
        resume = checkpoint
    else:
        (root / "session.json").write_text(json.dumps(config.as_dict(), indent=2) + "\n")
    policy = export_policy(args.export_policy, resume)
    with open_training(config, resume=resume) as session:
        already_at_stop = False
        if resume:
            stop = session.game.recipe.total_steps if args.stop_after is None else args.stop_after
            already_at_stop = 0 < session.game.completed_steps == stop
            if not metrics_path.exists() and session.last_metrics is not None:
                # Anchor a new log with the FULL's authenticated metrics.
                metrics_path.write_text(json.dumps(session.last_metrics, sort_keys=True) + "\n")
            else:
                _discard_uncheckpointed_metrics(metrics_path, session.game.completed_steps)

        def save_full():
            # Once a new FULL is visible a RAW from the previous stop is stale.
            export.unlink(missing_ok=True)
            receipt_path(export).unlink(missing_ok=True)
            save_checkpoint(session, checkpoint, policy)

        def record(metrics):
            with metrics_path.open("a") as stream:
                stream.write(json.dumps(metrics, sort_keys=True) + "\n")
            print(json.dumps(metrics, sort_keys=True), flush=True)
            if metrics["step"] % 10 == 0:
                save_full()
        # An interrupted final export can be recovered directly from the FULL.
        if not already_at_stop:
            session.train(stop_after=args.stop_after, on_step=record)
            save_full()
        elif not checkpoint.exists():
            # Resuming to a new directory at the same step still needs an owned FULL.
            save_full()
        deliver_native(session, export, checkpoint=checkpoint, policy=policy, selection="raw")
    print(json.dumps(dict(output=str(root), checkpoint="training.pt", export="native-inference.pt")))


if __name__ == "__main__":
    main()
