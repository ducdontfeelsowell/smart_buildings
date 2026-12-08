"""NeurIPS 2026 Smart Buildings competition-specific observation and action adapters."""

from proposal_model.competition.action_adapter import (
    DAMPER_FIELD,
    REHEAT_FIELD,
    CompetitionActionAdapter,
    EntityActions,
)
from proposal_model.competition.observation_adapter import (
    CompetitionObservationAdapter,
    ParsedObservation,
)

__all__ = [
    "CompetitionActionAdapter",
    "CompetitionObservationAdapter",
    "EntityActions",
    "ParsedObservation",
    "DAMPER_FIELD",
    "REHEAT_FIELD",
]
