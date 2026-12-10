"""Archived anima-2b-v2 (cycle28 + paired-form critic) native Klein backend: FULL resume and RAW inference."""
from particle_sliders import anima_v2 as _profile
from particle_sliders import anima_v2_attachment as _attachment

from .formulation import CYCLE28_BACKEND as NAME
from .paired import PairedProfile, load_runtime, projection_sites, validate  # noqa: F401  (historical import path)

PROFILE = _profile.PROFILE
formulation = _profile.geometry
_PAIRED = PairedProfile(name=NAME, profile=_profile, attachment=_attachment,
                        adapter_class=_attachment.Cycle28AttentionAdapter, critic_class=_profile.PairedFormCritic)
BACKEND, NATIVE_BACKEND, open_training, attach = (_PAIRED.backend, _PAIRED.native_backend, _PAIRED.open_training,
                                                  _PAIRED.attach)
prepare, validate_inference, prepare_inference = _PAIRED.prepare, _PAIRED.validate_inference, _PAIRED.prepare_inference
