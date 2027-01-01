"""The wire format of VisionOps V10. Events describe observations, never verdicts."""

from datetime import UTC
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    TypeAdapter,
    field_validator,
    model_validator,
)

Kind = Literal["ENTER", "EXIT", "LOST", "ALERT", "CROSS", "PPE_REVIEW"]
Name = Annotated[
    str, Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$")
]
Time = Annotated[float, Field(strict=True, ge=0, le=1e10, allow_inf_nan=False)]
Counter = Annotated[int, Field(strict=True, gt=0, le=2**31 - 1)]


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    camera: int = Field(strict=True, ge=0, le=2**31 - 1)
    session: Name
    model: Name
    frame_id: Counter
    track_id: Counter
    elapsed_s: Time
    # V10 summaries omit UTC. Only the offline importer permits a missing clock.
    utc: AwareDatetime | None = None

    @field_validator("utc", mode="before")
    @classmethod
    def iso_string(cls, value):
        if value is not None and not isinstance(value, str):
            raise ValueError("Expected an ISO 8601 timestamp with offset")
        return value

    @field_validator("utc")
    @classmethod
    def normalize(cls, value):
        if value is None:
            return None
        try:
            return value.astimezone(UTC)
        except OverflowError as exc:
            raise ValueError("Timestamp outside UTC range") from exc


class Zone(Observation):
    kind: Literal["ENTER", "EXIT", "LOST", "ALERT"]
    dwell_s: Time

    @model_validator(mode="after")
    def entered(self):
        if self.kind == "ENTER" and self.dwell_s != 0:
            raise ValueError("ENTER starts at zero dwell time")
        return self


class Crossing(Observation):
    kind: Literal["CROSS"]
    direction: Literal["L2R", "R2L"]


class Review(Observation):
    kind: Literal["PPE_REVIEW"]
    part: Literal["helmet", "vest"]
    seconds: Time
    in_zone: StrictBool


Event = Annotated[Zone | Crossing | Review, Field(discriminator="kind")]
parser = TypeAdapter(Event)


def clock_string(value):
    return value.isoformat(timespec="microseconds").replace("+00:00", "Z")
