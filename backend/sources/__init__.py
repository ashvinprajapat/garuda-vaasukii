"""Modular academic source connectors for GARUDA."""

from backend.sources.base import AcademicSource, BaseSourceConnector, SourceSearchResult
from backend.sources.registry import (
    deduplicate_sources,
    search_academic_sources,
    select_sources_for_query,
)

__all__ = [
    "AcademicSource",
    "BaseSourceConnector",
    "SourceSearchResult",
    "deduplicate_sources",
    "search_academic_sources",
    "select_sources_for_query",
]
