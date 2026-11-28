"""Compose the focused MuJoCo controller capabilities."""

from .actuators import ActuatorMixin
from .collision import CollisionMixin
from .linkage import LinkageMixin
from .model_bindings import ModelBindings


class MuJoCoController(ModelBindings, LinkageMixin, CollisionMixin, ActuatorMixin):
    """Bind and control the supported 3-RRS model.

    Compatibility facades expose this same class. Candidate checks reuse shared
    scratch data, so a controller instance is not thread-safe.
    """
