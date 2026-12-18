"""Pydantic request and response schemas for the City Hotel 3D ML API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


TaskName = Literal["regression", "classification", "clustering"]


class BookingInput(BaseModel):
    """Single booking (or Ward week) payload; only the selected model's
    required fields are enforced by the service layer."""

    model: str = Field(default="all")
    LeadTime: int = Field(default=45, ge=0, le=800)
    ArrivalDate: str | None = Field(default=None)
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
    RequiredCarParkingSpaces: int | None = Field(default=None, ge=0, le=10)
    BookingChanges: int | None = Field(default=None, ge=0, le=100)
    DaysInWaitingList: int | None = Field(default=None, ge=0, le=1000)
    ADR: float | None = Field(default=None, ge=0)
    # Ward weekly inputs (separate form; only used when model == "ward")
    week: str | None = Field(default=None)
    active_90: int | None = Field(default=None, ge=0)
    active_60: int | None = Field(default=None, ge=0)
    active_30: int | None = Field(default=None, ge=0)
    active_14: int | None = Field(default=None, ge=0)
    target: float | None = Field(default=None, ge=0)


class SinglePredictionResponse(BaseModel):
    task: TaskName
    mode: Literal["artifact", "unavailable"]
    model: str
    prediction: Any = None
    details: dict[str, Any] = {}
    results: list[dict[str, Any]] = []


class BatchPredictionResponse(BaseModel):
    task: TaskName
    mode: Literal["artifact", "unavailable"]
    model: str = "all"
    total_rows: int
    summary: dict[str, Any]
    preview: list[dict[str, Any]]
    results: list[dict[str, Any]] = []
    download_csv: str = ""
    download_filename: str = "predictions.csv"
