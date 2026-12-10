"""Select an architecture for a new config without importing native dependencies."""
PROFILE = "particle-joint2-r16-v1"
CYCLE28_PROFILE = "anima-2b-v2"
JOINT2_BACKEND = "flux2_klein_joint2"
CYCLE28_BACKEND = "flux2_klein_anima_v2"
BACKEND = JOINT2_BACKEND
PAIRED_BACKENDS = (JOINT2_BACKEND, CYCLE28_BACKEND)
HISTORICAL = "flux2_klein"


def training_config(raw, *, resuming=False):
    if raw["backend"] != HISTORICAL:
        return raw
    if "pg_version" not in raw["options"] and "initialization_policy" not in raw["options"]:
        return dict(raw, backend=BACKEND)
    if not resuming:
        raise ValueError("Start with the built-in recipe or resume an archived training checkpoint")
    return raw
