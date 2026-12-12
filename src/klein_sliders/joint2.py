"""Fresh native Klein training on the joint2 winner (particle-joint2-r16-v1).

Shared-net rank-16 branches on every attention projection with one shared
width-384 mixing net and the 256x4 bank, the joint2 comparator critic and
Joint2Game, on ParticleGAN 0.18.0 unified_v20.
"""
from particle_sliders import joint2 as _profile
from particle_sliders import joint2_attachment as _attachment

from .formulation import JOINT2_BACKEND as NAME
from .paired import PairedProfile, load_runtime, projection_sites, validate  # noqa: F401

PROFILE = _profile.PROFILE
formulation = _profile.geometry
_PAIRED = PairedProfile(name=NAME, profile=_profile, attachment=_attachment,
                        adapter_class=_attachment.SharedNetAttentionAdapter,
                        critic_class=_profile.JointComparatorCritic)
BACKEND, NATIVE_BACKEND, open_training, attach = (_PAIRED.backend, _PAIRED.native_backend, _PAIRED.open_training,
                                                  _PAIRED.attach)
prepare, validate_inference, prepare_inference = _PAIRED.prepare, _PAIRED.validate_inference, _PAIRED.prepare_inference
