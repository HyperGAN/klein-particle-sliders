import torch
from particle_slider_merging.task import merge
from particle_sliders.inference import open_inference
from klein_sliders import lifecycle
from klein_sliders.merge import merge as provider
from klein_sliders.native import NativeRuntime
from conftest import TinyRuntime
from test_lifecycle import klein_config, make_cache


class FixtureRuntime(TinyRuntime, NativeRuntime):
    def __init__(self):
        super().__init__()
        from test_native_render import tiny_native_pipeline

        self.pipe = tiny_native_pipeline(self)

    def load_renderer(self):
        return self.pipe


def test_native_union_on_routed_klein(tmp_path, monkeypatch, bound):
    cache, digest = make_cache(tmp_path, bound)
    options = dict(model_dir=str(tmp_path), device="cpu", base_precision="float32")
    config = klein_config(
        "flux2_klein",
        "tiny-merged-RAW",
        **options,
        cache_dir=str(cache),
        cache_index_sha256=digest,
        steps=2,
        batch=2,
        critic_width=4,
    )
    paths = [tmp_path / name for name in ("first.pt", "second.pt")]
    weights = (0.7, -0.25)
    with lifecycle.open_training(config, runtime=FixtureRuntime()) as train:
        for step, path in enumerate(paths, 1):
            train.train(stop_after=step)
            train.export_inference(path)
    out = tmp_path / "combined.safetensors"
    merge("flux-2-klein", list(zip(paths, weights)), out)
    monkeypatch.setattr(lifecycle, "NativeRuntime", lambda *a, **kw: FixtureRuntime())

    def projections(session):
        owner = session.binding.network._scale_context.__self__
        return [
            branch(torch.ones(2, 3, branch.down.in_features), owner.particles).detach()
            for branch in owner.branches
        ]

    contributions = []
    for path in paths:
        with open_inference(path, options=options, operation="response") as session:
            contributions.append(projections(session))
    with provider.open_inference(out, options=options, operation="response") as merged:
        for actual, a, b in zip(projections(merged), *contributions, strict=True):
            torch.testing.assert_close(
                actual, a * weights[0] + b * weights[1], rtol=0, atol=0
            )
    from klein_sliders.merge import render_pair

    receipt = render_pair(
        artifact=out,
        model_dir=tmp_path,
        output=tmp_path / "images",
        prompt="a watering can",
        size=256,
        steps=2,
        seed=7,
        strength=0.5,
        device="cpu",
        precision="float32",
    )
    assert receipt["status"] == "complete" and (tmp_path / "images/ON.png").is_file()
