"""Request and response models. ListingFeatures is written by hand so Swagger stays readable;
a test compares it with the dataset's column contract (fields, order, nullability)."""
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .examples import EXAMPLE_BUSY_RECORD, EXAMPLE_RECORD


class ListingFeatures(BaseModel):
    """One listing's model-input features, as of the cutoff date.

    Audit, label-window and target fields (listing_id, cutoff_date, dataset_version,
    future_*, high_demand_proxy) are rejected, as is anything unknown. Types are strict: a
    number sent as a string is an error. Fields marked nullable accept null (the model
    imputes them); every other field is required.
    """

    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False,
        json_schema_extra={"example": EXAMPLE_RECORD},
    )

    room_type: str
    property_type: str
    neighbourhood_name: str

    accommodates: int = Field(..., ge=0)
    bedrooms: float | None = Field(..., ge=0)
    beds: float | None = Field(..., ge=0)
    bathrooms: float | None = Field(..., ge=0)
    listing_price: float | None = Field(..., ge=0)
    minimum_nights: int = Field(..., ge=0)
    maximum_nights: int = Field(..., ge=0)

    instant_bookable: bool
    host_is_superhost: bool
    host_listing_count: int = Field(..., ge=0)

    total_reviews_before_cutoff: float | None = Field(..., ge=0)
    unique_reviewers_before_cutoff: float | None = Field(..., ge=0)
    avg_comment_len_before_cutoff: float | None = Field(..., ge=0)
    max_comment_len_before_cutoff: float | None = Field(..., ge=0)
    days_since_last_review: float | None = Field(..., ge=0)

    available_days_last_90d: int = Field(..., ge=0)
    available_rate_last_90d: float = Field(..., ge=0, le=1)
    avg_minimum_nights_calendar_last_90d: float | None = Field(..., ge=0)
    avg_maximum_nights_calendar_last_90d: float | None = Field(..., ge=0)

    available_days_last_30d: int = Field(..., ge=0)
    available_rate_last_30d: float = Field(..., ge=0, le=1)
    avg_minimum_nights_calendar_last_30d: float | None = Field(..., ge=0)
    avg_maximum_nights_calendar_last_30d: float | None = Field(..., ge=0)


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {"records": [EXAMPLE_RECORD, EXAMPLE_BUSY_RECORD]}},
    )

    records: list[ListingFeatures] = Field(..., min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="1 = high_demand_proxy, 0 = not")
    prediction_label: str
    probability: float | None = Field(..., description="Probability of the positive class")
    threshold: float = Field(..., description="Decision threshold applied to the probability")


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)


class ModelInfoResponse(BaseModel):
    model_loaded: bool
    source: str | None = None
    model_uri: str | None = None
    tracking_uri: str
    experiment_name: str
    run_id: str | None = None
    run_name: str | None = None
    dataset_version: str | None = None
    dataset_sha256: str | None = None
    cutoff_date: str | None = None
    target: str
    threshold: float
    threshold_source: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    tags: dict[str, Any] = Field(default_factory=dict)
    feature_count: int
    excluded_constant_columns: list[str] = Field(default_factory=list)
    versions: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class ErrorResponse(BaseModel):
    """Body of a 422: which fields were forbidden, unknown, missing or invalid."""

    message: str
    forbidden_fields: list[str] = Field(default_factory=list)
    unknown_fields: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    invalid_fields: list[dict[str, Any]] = Field(default_factory=list)
    detail: list[dict[str, Any]] = Field(default_factory=list)
