"""Klein product boundary; importing the package never loads a model."""
__version__ = "0.1.0a2"


def open_training(config, *, resume=None, **staged):
    """Open the native training profile selected by the session, including archived configs."""
    from particle_sliders.lifecycle import SessionConfig
    from .formulation import CYCLE28_BACKEND, HISTORICAL, JOINT2_BACKEND, training_config
    config = SessionConfig.from_dict(training_config(config.as_dict(), resuming=resume is not None))
    if config.backend == JOINT2_BACKEND:
        from .joint2 import open_training as open_backend
    elif config.backend == CYCLE28_BACKEND:
        from .anima_v2 import open_training as open_backend
    elif config.backend == HISTORICAL:
        from importlib.metadata import version
        from .contracts import PG_VERSION
        if version("particlegan") != PG_VERSION:
            raise ValueError("Historical FULL restore requires its archived ParticleGAN " + PG_VERSION + " environment")
        from .lifecycle import open_training as open_backend
    else:
        raise ValueError("Unknown native backend: " + config.backend)
    return open_backend(config, resume=resume, **staged)
