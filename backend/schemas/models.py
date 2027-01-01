from pydantic import BaseModel, Field, HttpUrl, field_validator
from typing import Any, Optional


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=600, description="Research question to investigate")
    max_sources: Optional[int] = Field(default=None, ge=2, le=12, description="Optional override for max sources to extract")
    use_llm: bool = Field(default=True, description="Use configured free LLM provider when available")

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Research question cannot be empty")
        return cleaned


class ExtractionRequest(BaseModel):
    url: HttpUrl


class VerifySourceInput(BaseModel):
    title: str = "Unknown"
    url: str = ""
    content: str = ""
    domain: Optional[str] = None
    published_date: Optional[str] = None
    source_type: Optional[str] = None


class VerifyRequest(BaseModel):
    claim: str = Field(..., min_length=3, max_length=800)
    sources: list[VerifySourceInput] = Field(default_factory=list)


class PlanRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=600)


class ProviderStatus(BaseModel):
    active_provider: Optional[str] = None
    active_model: Optional[str] = None
    mode: str
    configured_providers: list[dict[str, Any]] = Field(default_factory=list)
    note: str
