"""Merge native RAW files from FLUX.2 Klein's original PG 0.9.5 training cohort."""
from importlib.metadata import version
from inspect import getsourcefile
from pathlib import Path
from hashlib import sha256

from particle_slider_merging.image_projections import native_image_provider


def _cohort(packet):
    from klein_sliders import adapter, native
    from klein_sliders.contracts import (
        CORE_REVISION,
        INITIALIZATION_POLICY,
        MODEL,
        MODEL_REVISION,
        PROTOCOL,
        SOURCE_PROFILE,
        WEIGHT_POLICY,
    )
    from klein_sliders.initialization import validate_receipt
    from klein_sliders.lifecycle import NATIVE_BACKEND

    spec = packet["specification"]
    config = dict(spec["configuration"])
    recorded_sources = spec["identity"]["sources"]
    for module in (adapter, native):
        digest = sha256(Path(getsourcefile(module)).read_bytes()).hexdigest()
        if recorded_sources.get(module.__name__) != digest:
            raise ValueError("The native adapter or runtime source differs from the RAW packet")
    model = spec["identity"]["model"]
    factory = NATIVE_BACKEND._sources()
    if (
        version("particlegan") != "0.9.5"
        or version("particle-sliders-core") != "0.14.1"
        or CORE_REVISION != "4cc412d6ab6d01bb14b5f1e889ea6b79d3a2098d"
        or factory.get("prepare") != "d1a25afe937eba830621563421535e2eec29576f59fdc3b120fb168b3aa18a87"
        or spec["factory_sources"] != factory
        or spec["identity"]["protocol"] != PROTOCOL
        or (model.get("model"), model.get("revision")) != (MODEL, MODEL_REVISION)
        or config.get("source_profile") != SOURCE_PROFILE
        or config.get("weight_policy") != WEIGHT_POLICY
        or config.get("initialization_policy") != INITIALIZATION_POLICY
    ):
        raise ValueError("This merge requires the original FLUX.2 Klein PG 0.9.5 model and factory")

    # Each source retains its training lineage in its leaf packet. The frozen
    # base, branch schema, graph, protocol and factory must agree across leaves.
    receipt = config.pop("initialization")
    validate_receipt(receipt, cohort=receipt["cohort_id"])
    return dict(spec, configuration=config)


merge = native_image_provider("flux-2-klein-pg095", ("flux2_klein",), "klein", identity=_cohort)
