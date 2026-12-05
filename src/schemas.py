"""Request and response models of the HTTP API, plus the clock requests are served at."""

import os
from datetime import datetime, timezone
from typing import Annotated

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from .inference import CONFIDENCE_BASIS

UserID = Annotated[str, Field(pattern=r"^user_\d+$", max_length=64)]
VideoID = Annotated[str, Field(pattern=r"^video_\d+$", max_length=64)]


def request_time(timestamp=None):
    """UTC time a request is served at.

    A client timestamp wins. Otherwise ``REPLAY_TIME`` pins the clock inside the historical
    dataset (demo replay); without it the current UTC minute keeps cache keys stable for 60 s.
    """
    if timestamp is not None:
        return timestamp.astimezone(timezone.utc)
    replay = os.getenv("REPLAY_TIME")
    if replay:
        return datetime.fromisoformat(replay.replace("Z", "+00:00")).astimezone(timezone.utc)
    return datetime.now(timezone.utc).replace(second=0, microsecond=0)


class PredictionRequest(BaseModel):
    """One observed watch whose like probability is requested."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    user_id: UserID
    video_id: VideoID
    watch_time: float = Field(ge=0, le=3600)
    hour_of_day: int | None = Field(default=None, ge=0, le=23)
    timestamp: AwareDatetime | None = None

    @model_validator(mode="after")
    def hour_matches_timestamp(self):
        if self.timestamp is not None and self.hour_of_day is not None:
            if self.timestamp.astimezone(timezone.utc).hour != self.hour_of_day:
                raise ValueError("hour_of_day must match timestamp in UTC")
        return self

    def to_record(self):
        """The row the feature pipeline expects."""
        when = request_time(self.timestamp)
        if self.hour_of_day is not None:
            when = when.replace(hour=self.hour_of_day)
        return {
            "user_id": self.user_id,
            "video_id": self.video_id,
            "watch_time": self.watch_time,
            "timestamp": when.isoformat(),
        }


class PredictionResponse(BaseModel):
    probability: float
    confidence: str
    cold_start: bool
    model_version: str
    response_time_ms: float
    timestamp: str
    cached: bool
    confidence_basis: str = CONFIDENCE_BASIS


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: list[PredictionRequest] = Field(min_length=1, max_length=256)


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: UserID
    top_k: int = Field(default=10, ge=1, le=50)
    timestamp: AwareDatetime | None = None
