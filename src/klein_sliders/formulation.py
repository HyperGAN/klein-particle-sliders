"""Select an architecture for a new config without importing native dependencies."""
PROFILE = "anima-2b-v2"
BACKEND = "flux2_klein_anima_v2"
HISTORICAL = "flux2_klein"


def training_config(raw, *, resuming=False):
    if raw["backend"] != HISTORICAL:
        return raw
    if "pg_version" not in raw["options"] and "initialization_policy" not in raw["options"]:
        return dict(raw, backend=BACKEND)
    if not resuming:
        raise ValueError("Start with the built-in recipe or resume an archived training checkpoint")
    return raw
