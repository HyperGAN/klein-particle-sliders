"""Expose signed native RAW projection unions to the particle-slider task."""

from particle_slider_merging.image_projections import native_image_provider


def _cohort(packet):
    from .initialization import validate_receipt

    spec = packet["specification"]
    configuration = dict(spec["configuration"])
    receipt = configuration.pop("initialization")
    validate_receipt(receipt, cohort=receipt.get("cohort_id"))
    return dict(spec, configuration=configuration)


merge = native_image_provider(
    "flux-2-klein", ("flux2_klein",), "klein", identity=_cohort
)


def render_pair(
    *,
    artifact,
    model_dir,
    output,
    prompt,
    size=512,
    steps=8,
    seed=7,
    strength=1.0,
    device="cpu",
    precision="bfloat16",
):
    from particle_slider_merging.image_projections import render_union_pair

    return render_union_pair(
        artifact,
        model="flux-2-klein",
        provider=merge,
        output=output,
        options={
            "model_dir": str(model_dir),
            "device": device,
            "base_precision": precision,
        },
        prompt=prompt,
        seed=seed,
        steps=steps,
        strength=strength,
        width=size,
        height=size,
    )
