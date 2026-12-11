"""The inner loop each drone runs: RAPTOR, and the motor model it drives."""

from .raptor import RaptorController, action_to_omega, assemble_observation
