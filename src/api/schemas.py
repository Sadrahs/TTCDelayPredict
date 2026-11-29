"""Request and response models for the prediction API."""

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Mode = Literal["bus", "streetcar", "subway"]


class Weather(BaseModel):
    """Conditions at Toronto Pearson for the hour. Omitted readings use the typical value for
    that month and hour; omitted flags and totals count as none."""

    model_config = ConfigDict(extra="forbid")

    temp_c: float | None = Field(None, ge=-50, le=50, description="Air temperature (°C)")
    wind_speed_kmh: float | None = Field(None, ge=0, le=200)
    visibility_km: float | None = Field(None, ge=0, le=100)
    rain: bool = False
    snow: bool = False
    freezing: bool = Field(False, description="Freezing rain or drizzle")
    day_rain_mm: float = Field(0, ge=0, le=300, description="Rain total for the day")
    day_snow_cm: float = Field(0, ge=0, le=200, description="Snowfall total for the day")
    prev_day_snow_cm: float = Field(0, ge=0, le=200, description="Snowfall the day before")


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "mode": "streetcar", "route": "504", "datetime": "2025-01-15T08:30:00",
        "weather": {"temp_c": -8, "snow": True, "day_snow_cm": 6}}]})

    mode: Mode
    route: str = Field(min_length=1, max_length=10,
                       description="Route number (bus, streetcar) or line code (YU, BD, SHP)")
    datetime: dt.datetime = Field(description="Time of travel. Without a UTC offset it is read "
                                              "as Toronto local time.")
    weather: Weather = Field(default_factory=Weather)

    @field_validator("route")
    @classmethod
    def normalize_route(cls, value):
        return value.strip().upper()


class PredictResponse(BaseModel):
    route_key: str
    mode: Mode
    route: str
    hour_start: dt.datetime = Field(description="Start of the predicted clock hour, Toronto time")
    delay_probability: float = Field(description="Chance of at least one delay on the route "
                                                 "during the hour")
    usual_probability: float = Field(description="The route's delay rate at this hour over the "
                                                 "latest 28 days of data")
    elevated_risk: bool = Field(description="Probability is at or above the mode's threshold")
    risk_threshold: float
    typical_delay_minutes: float = Field(description="Median length of a delay, if one happens")
    weather: dict[str, float | int]
    weather_assumed: list[str] = Field(description="Readings filled with typical values")
    base_rates_as_of: str


class Route(BaseModel):
    route_key: str
    mode: Mode
    route: str
    name: str | None = Field(None, description="Public route name from the TTC schedule feed")
    rate_28d: float


class RoutesResponse(BaseModel):
    as_of: str
    routes: list[Route]


class StationHotspot(BaseModel):
    station: str
    delays: int
    delay_minutes: int
    median_minutes: float
    top_cause: str | None


class RouteHotspot(BaseModel):
    route_key: str
    mode: Mode
    route: str
    delays: int
    delay_minutes: int
    median_minutes: float
    top_cause: str | None


class CauseHotspot(BaseModel):
    cause: str
    delays: int
    share: float
    delay_minutes: int
    median_minutes: float


class Station(BaseModel):
    station: str
    lines: list[str] = Field(description="Subway line codes serving the station")
    lat: float
    lon: float
    delays: int = Field(description="Recorded delays at the station for the chosen mode")
    delay_minutes: int
    median_minutes: float | None
    top_cause: str | None


class StationsResponse(BaseModel):
    mode: Mode | Literal["all"]
    period_start: str
    period_end: str
    lines: dict[str, list[str]] = Field(description="Stations on each subway line, end to end")
    stations: list[Station]


class HotspotsResponse(BaseModel):
    mode: Mode | Literal["all"]
    period_start: str
    period_end: str
    total_delays: int
    total_delay_minutes: int
    stations: list[StationHotspot]
    routes: list[RouteHotspot]
    causes: list[CauseHotspot]
