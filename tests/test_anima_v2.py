"""Real random tiny Flux2 native transformer, with no pretrained weights."""
import torch
import pytest
from particle_sliders.inference import open_inference
from klein_sliders import anima_v2, joint2, paired
from conftest import TinyRuntime
from particle_sliders.lifecycle import SessionConfig
from klein_sliders.formulation import BACKEND, HISTORICAL, JOINT2_BACKEND, training_config
from klein_sliders import open_training
from test_lifecycle import equal, make_cache


def test_archived_policy_requires_resume():
    fresh = {"backend": HISTORICAL, "options": {}}
    assert training_config(fresh)["backend"] == BACKEND == JOINT2_BACKEND
    archived = dict(fresh, options={"pg_version": "0.16.0"})
    with pytest.raises(ValueError, match="resume an archived training checkpoint"):
        training_config(archived)
    assert training_config(archived, resuming=True) == archived


@pytest.mark.parametrize("product", [joint2, anima_v2], ids=["joint2", "anima_v2"])
@pytest.mark.parametrize("runtime,side", [(8,4),(128,9)], indirect=["runtime"], ids=["small", "large-penalty"])
def test_native_winner_step_restore_and_raw(tmp_path, bound, runtime, side, monkeypatch, product):
    root, digest = make_cache(tmp_path, bound, side)
    channels = runtime.transformer.config.in_channels
    bound[1].close()
    # Fresh historical configs route to the joint2 winner; archived anima-2b-v2 names its backend.
    backend = HISTORICAL if product is joint2 else product.NATIVE_BACKEND.name
    config = SessionConfig(backend, "tiny-paired-klein", model_dir=str(tmp_path), cache_dir=str(root),
                           cache_index_sha256=digest, device="cpu", base_precision="float32", steps=2)
    with open_training(config, runtime=TinyRuntime(channels)) as first:
        if side == 9:
            assert first.game.rows[0].target.shape == (1,128,9,9)
        first.train(stop_after=1)
        full = first.checkpoint()
        first.train()
        expected = first.checkpoint()
    with open_training(config, runtime=TinyRuntime(channels), resume=full) as resumed:
        resumed.train()
        equal(expected, resumed.checkpoint())
        raw = resumed.export_inference()
        expected_off = resumed.evaluate(0, strength=0)
        expected_on = resumed.evaluate(0, strength=1)
        native_row = resumed.game.rows[0].row
    assert not torch.equal(expected_off, expected_on)
    assert raw["specification"]["configuration"]["architecture"]["rank"] == 16
    assert raw["specification"]["configuration"]["architecture"]["formulation"] == product.PROFILE
    assert full["payload"]["game"]["config"]["pg_version"] == "0.17.0"
    monkeypatch.setattr(paired, "load_runtime", lambda _: TinyRuntime(channels))
    with open_inference(raw, backend=product.NATIVE_BACKEND, operation="response",
                        options={"model_dir":str(tmp_path)}) as session:
        request = dict(latent=native_row.latent, embedding=native_row.neutral["embeds"],
                       text_ids=native_row.neutral["text_ids"], timestep=native_row.timestep)
        torch.testing.assert_close(session.response(strength=0, **request), expected_off)
        torch.testing.assert_close(session.response(strength=1, **request), expected_on)
