"""No downloads, accelerator allocation, or replacement of native model identity in production."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from diffusers import Flux2KleinPipeline

from klein_sliders import native


@pytest.mark.parametrize("accelerated", [False, True])
def test_prompt_encoding_stays_on_selected_device(monkeypatch, tmp_path, accelerated):
    pipe = SimpleNamespace(transformer=Mock(), text_encoder=Mock(), vae=Mock(), encode_prompt=Mock())
    values = torch.zeros(1, 128, 12, requires_grad=True), torch.zeros(1, 128, 4)
    pipe.encode_prompt.return_value = values
    monkeypatch.setattr(Flux2KleinPipeline, "from_pretrained", lambda *a, **k: pipe)
    monkeypatch.setattr(native, "verify_model", lambda _: {})
    kwargs = {"encoder_on_device": True} if accelerated else {}
    runtime = native.NativeRuntime(tmp_path, device="cuda:1", encoder=True, **kwargs)
    device = torch.device("cuda:1" if accelerated else "cpu")
    pipe.transformer.to.assert_called_once_with(torch.device("cuda:1"))
    pipe.vae.to.assert_not_called()
    if accelerated:
        pipe.text_encoder.to.assert_called_once_with(device)
    else:
        pipe.text_encoder.to.assert_not_called()
    for text in ("neutral", "positive"):
        encoded = runtime.encode(text)
        pipe.encode_prompt.assert_called_with(text, device=device, max_sequence_length=128)
        assert not encoded["embeds"].requires_grad
        assert torch.equal(encoded["embeds"], values[0]) and torch.equal(encoded["text_ids"], values[1])
    assert pipe.text_encoder.to.call_count == int(accelerated)
    runtime.close()
    assert runtime.pipe is None and runtime.transformer is None


@pytest.mark.parametrize("device,encoder", [("cpu", True), ("cuda:0", False)])
def test_reject_invalid_prompt_placement_before_loading(tmp_path, device, encoder):
    with pytest.raises(ValueError, match="requires a CUDA runtime"):
        native.NativeRuntime(tmp_path, device=device, encoder=encoder, encoder_on_device=True)
