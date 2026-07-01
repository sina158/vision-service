"""Pydantic response models for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Box(BaseModel):
    label: str = Field(..., examples=["face"])
    confidence: float = Field(..., ge=0.0, le=1.0, examples=[0.78])
    x: int = Field(..., description="Top-left x in pixels")
    y: int = Field(..., description="Top-left y in pixels")
    width: int
    height: int


class DetectResponse(BaseModel):
    model: str = Field(..., description="Detector backend identifier")
    width: int = Field(..., description="Input image width in pixels")
    height: int = Field(..., description="Input image height in pixels")
    count: int
    detections: list[Box]


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    model: str
    labels: list[str]
