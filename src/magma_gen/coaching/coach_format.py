"""Format repair is owned by the remote agent."""
from .coach_base import BaseCoach, CoachingBuildContext
from .coach_structure import CoachingRequest


class FormatCoaching(BaseCoach):
    def build_payload(self, request: CoachingRequest, context: CoachingBuildContext) -> bool:
        self._set_request(request)
        remote = self.remote
        return remote is not None and remote.submit("format", request, context, self)
