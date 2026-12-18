"""Pydantic request and response schemas for the City Hotel 3D ML API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


TaskName = Literal["regression", "classification", "clustering"]


class BookingInput(BaseModel):
    """Single hotel booking payload aligned with H2 source columns."""

    LeadTime: int = Field(default=45, ge=0, le=800)
    ArrivalDateMonth: str = Field(default="July")
    StaysInWeekendNights: int = Field(default=1, ge=0, le=30)
    StaysInWeekNights: int = Field(default=2, ge=0, le=60)
    Adults: int = Field(default=2, ge=0, le=20)
    Children: int = Field(default=0, ge=0, le=10)
    Babies: int = Field(default=0, ge=0, le=10)
    Meal: str = Field(default="BB")
    MarketSegment: str = Field(default="Online TA")
    DistributionChannel: str = Field(default="TA/TO")
    IsRepeatedGuest: int = Field(default=0, ge=0, le=1)
    PreviousCancellations: int = Field(default=0, ge=0, le=50)
    PreviousBookingsNotCanceled: int = Field(default=0, ge=0, le=100)
    ReservedRoomType: str = Field(default="A")
    CustomerType: str = Field(default="Transient")
    Agent: str = Field(default="9")
    Country: str | None = Field(default=None)
    TotalOfSpecialRequests: int | None = Field(default=None, ge=0, le=5)
    Company: str | None = Field(default=None)
    DepositType: str | None = Field(default=None)
    ArrivalDateYear: int | None = Field(default=None, ge=1900, le=2100)
    ArrivalDateWeekNumber: int | None = Field(default=None, ge=1, le=53)
    ArrivalDateDayOfMonth: int | None = Field(default=None, ge=1, le=31)
    ADR: float | None = Field(default=110.0, ge=0)


class SinglePredictionResponse(BaseModel):
    task: TaskName
    mode: Literal["artifact", "mock"]
    prediction: Any
    details: dict[str, Any]


class BatchPredictionResponse(BaseModel):
    task: TaskName
    mode: Literal["artifact", "mock"]
    total_rows: int
    summary: dict[str, Any]
    preview: list[dict[str, Any]]
