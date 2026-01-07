"""Data models for UK Insurance MDM.

This package contains Pydantic models for source records,
golden records, and match results.

Modules:
    source_records: Models for source system records.
    golden_record: Models for golden records and match results.
"""

from uk_insurance_mdm.models.golden_record import (
    EntityCluster,
    GoldenRecord,
    MatchDecisionType,
    MatchMethod,
    MatchResult,
    SurvivorshipSource,
    ValidationMetrics,
)
from uk_insurance_mdm.models.source_records import (
    BaseSourceRecord,
    BrokerRecord,
    ClaimsRecord,
    NormalisedRecord,
    PASRecord,
    SourceSystem,
    WebQuoteRecord,
)

__all__ = [
    # Source records
    "SourceSystem",
    "BaseSourceRecord",
    "WebQuoteRecord",
    "PASRecord",
    "ClaimsRecord",
    "BrokerRecord",
    "NormalisedRecord",
    # Golden records
    "GoldenRecord",
    "EntityCluster",
    "MatchResult",
    "MatchDecisionType",
    "MatchMethod",
    "SurvivorshipSource",
    "ValidationMetrics",
]
