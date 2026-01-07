"""Pydantic models for golden records and match results.

This module defines data models for the MDM output, including
golden records, match decisions, and entity clusters.

Classes:
    GoldenRecord: The master "single customer view" record.
    MatchResult: Result of comparing two records.
    MatchDecision: Final match/no-match decision.
    EntityCluster: Cluster of matched records.
"""

from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field

from uk_insurance_mdm.models.source_records import SourceSystem


class MatchDecisionType(str, Enum):
    """Types of match decisions."""

    MATCH = "MATCH"
    NO_MATCH = "NO_MATCH"
    REVIEW = "REVIEW"


class MatchMethod(str, Enum):
    """Methods used to determine a match."""

    DETERMINISTIC = "DETERMINISTIC"
    PROBABILISTIC = "PROBABILISTIC"
    EMBEDDING = "EMBEDDING"
    HYBRID = "HYBRID"


class SurvivorshipSource(str, Enum):
    """Source for survivorship rule application."""

    PAS = "PAS"  # Policy Admin System is authoritative
    MOST_RECENT = "MOST_RECENT"  # Use most recently updated
    MOST_COMPLETE = "MOST_COMPLETE"  # Use most complete record
    MANUAL = "MANUAL"  # Manually specified


class MatchResult(BaseModel):
    """Result of comparing two records.

    Attributes:
        record_id_1: First record identifier.
        record_id_2: Second record identifier.
        overall_score: Combined match score (0-1).
        name_score: Name similarity score.
        address_score: Address similarity score.
        postcode_match: Whether postcodes match.
        dob_match: Whether dates of birth match.
        phone_score: Phone number similarity score.
        email_score: Email similarity score.
        ni_number_match: Whether NI numbers match.
        embedding_similarity: Embedding cosine similarity.
        match_method: Method used for matching.
        decision: Match decision type.
        confidence: Confidence in the decision (0-1).
        comparison_timestamp: When comparison was made.
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    record_id_1: str = Field(..., description="First record ID")
    record_id_2: str = Field(..., description="Second record ID")

    # Individual scores
    overall_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Overall match score",
    )
    name_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Name similarity score",
    )
    address_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Address similarity score",
    )
    postcode_match: bool = Field(
        default=False,
        description="Postcode match flag",
    )
    dob_match: bool = Field(
        default=False,
        description="DOB match flag",
    )
    phone_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Phone similarity score",
    )
    email_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Email similarity score",
    )
    ni_number_match: bool = Field(
        default=False,
        description="NI number match flag",
    )
    embedding_similarity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Embedding cosine similarity",
    )

    # Decision metadata
    match_method: MatchMethod = Field(
        ...,
        description="Method used for matching",
    )
    decision: MatchDecisionType = Field(
        ...,
        description="Match decision",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Decision confidence",
    )
    comparison_timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Comparison timestamp",
    )

    # Debug information
    decision_reasons: list[str] = Field(
        default_factory=list,
        description="Reasons for decision",
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for storage.

        Returns:
            dict: Match result as dictionary.
        """
        data = self.model_dump()
        data["match_method"] = data["match_method"].value
        data["decision"] = data["decision"].value
        data["comparison_timestamp"] = data["comparison_timestamp"].isoformat()
        return data


class EntityCluster(BaseModel):
    """Cluster of matched records representing one entity.

    Attributes:
        cluster_id: Unique cluster identifier.
        record_ids: List of record IDs in the cluster.
        source_systems: Source systems represented in cluster.
        ground_truth_ids: Set of ground truth entity IDs (for validation).
        is_pure: Whether cluster contains only one true entity.
        confidence: Overall cluster confidence score.
        created_at: When cluster was created.
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    cluster_id: str = Field(..., description="Cluster identifier")
    record_ids: list[str] = Field(
        default_factory=list,
        description="Records in cluster",
    )
    source_systems: list[SourceSystem] = Field(
        default_factory=list,
        description="Source systems in cluster",
    )
    ground_truth_ids: set[str] = Field(
        default_factory=set,
        description="Ground truth entity IDs",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Cluster confidence",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Creation timestamp",
    )

    @computed_field
    @property
    def is_pure(self) -> bool:
        """Check if cluster contains only one true entity.

        Returns:
            bool: True if cluster is pure (single entity).
        """
        return len(self.ground_truth_ids) == 1

    @computed_field
    @property
    def cluster_size(self) -> int:
        """Get number of records in cluster.

        Returns:
            int: Number of records.
        """
        return len(self.record_ids)


class GoldenRecord(BaseModel):
    """Master "Single Customer View" record.

    The golden record represents the best available information
    about a customer, derived from all matched source records
    using survivorship rules.

    Attributes:
        golden_id: Unique golden record identifier.
        cluster_id: Associated entity cluster ID.
        source_record_ids: List of contributing source records.
        legal_forename: Legal first name (from PAS).
        legal_middle_name: Legal middle name.
        legal_surname: Legal surname (from PAS).
        title: Customer title.
        date_of_birth: Date of birth (from PAS).
        ni_number_masked: Masked NI number (from PAS).
        primary_address: Best address (from PAS).
        primary_postcode: Primary postcode.
        primary_mobile: Best mobile number (most recent).
        primary_home_phone: Best home phone (most recent).
        primary_email: Best email address (most recent).
        all_emails: All known email addresses.
        all_phones: All known phone numbers.
        all_addresses: All known addresses.
        confidence_score: Overall confidence in golden record.
        survivorship_log: Log of survivorship decisions.
        created_at: When golden record was created.
        updated_at: When golden record was last updated.
        ground_truth_id: Ground truth entity ID (for validation).
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    golden_id: str = Field(..., description="Golden record ID")
    cluster_id: str = Field(..., description="Associated cluster ID")
    source_record_ids: list[str] = Field(
        default_factory=list,
        description="Contributing source records",
    )

    # Identity (from PAS - authoritative)
    legal_forename: str = Field(..., description="Legal first name")
    legal_middle_name: str = Field(default="", description="Legal middle name")
    legal_surname: str = Field(..., description="Legal surname")
    title: str = Field(default="", description="Title")
    date_of_birth: date | None = Field(default=None, description="Date of birth")
    ni_number_masked: str = Field(default="", description="Masked NI number")

    # Primary address (from PAS - authoritative)
    primary_address: str = Field(default="", description="Primary address")
    primary_postcode: str = Field(..., description="Primary postcode")

    # Primary contact (most recent)
    primary_mobile: str = Field(default="", description="Primary mobile")
    primary_home_phone: str = Field(default="", description="Primary home phone")
    primary_email: str = Field(default="", description="Primary email")

    # All known contact details
    all_emails: list[str] = Field(default_factory=list, description="All emails")
    all_phones: list[str] = Field(default_factory=list, description="All phones")
    all_addresses: list[str] = Field(default_factory=list, description="All addresses")

    # Metadata
    confidence_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence score",
    )
    survivorship_log: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Survivorship decision log",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Creation timestamp",
    )
    updated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Update timestamp",
    )

    # Validation
    ground_truth_id: str | None = Field(
        default=None,
        description="Ground truth entity ID",
    )

    @computed_field
    @property
    def full_name(self) -> str:
        """Get full formatted name.

        Returns:
            str: Full name with title.
        """
        parts = [self.title, self.legal_forename]
        if self.legal_middle_name:
            parts.append(self.legal_middle_name)
        parts.append(self.legal_surname)
        return " ".join(filter(None, parts))

    @computed_field
    @property
    def source_count(self) -> int:
        """Get number of contributing sources.

        Returns:
            int: Number of source records.
        """
        return len(self.source_record_ids)

    def add_survivorship_decision(
        self,
        field: str,
        source: SurvivorshipSource,
        value: Any,
        reason: str,
    ) -> None:
        """Record a survivorship decision.

        Args:
            field: Field name that was decided.
            source: Survivorship source used.
            value: Value that was chosen.
            reason: Reason for the decision.
        """
        self.survivorship_log.append({
            "field": field,
            "source": source.value,
            "value": str(value),
            "reason": reason,
            "timestamp": datetime.utcnow().isoformat(),
        })

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for Neo4j operations.

        Returns:
            dict: Golden record as dictionary.
        """
        data = self.model_dump()
        if data.get("date_of_birth"):
            data["date_of_birth"] = data["date_of_birth"].isoformat()
        data["created_at"] = data["created_at"].isoformat()
        data["updated_at"] = data["updated_at"].isoformat()
        return data


class ValidationMetrics(BaseModel):
    """Metrics for validating match accuracy.

    Attributes:
        true_positives: Correctly matched pairs.
        false_positives: Incorrectly matched pairs.
        false_negatives: Missed matches.
        true_negatives: Correctly rejected pairs.
        precision: Precision score.
        recall: Recall score.
        f1_score: F1 score.
        cluster_purity: Average cluster purity.
        total_clusters: Total number of clusters.
        pure_clusters: Number of pure clusters.
        total_records: Total records processed.
        matched_records: Records that were matched.
        unmatched_records: Records with no matches.
    """

    model_config = ConfigDict(validate_assignment=True)

    true_positives: int = Field(default=0, ge=0, description="True positives")
    false_positives: int = Field(default=0, ge=0, description="False positives")
    false_negatives: int = Field(default=0, ge=0, description="False negatives")
    true_negatives: int = Field(default=0, ge=0, description="True negatives")

    total_clusters: int = Field(default=0, ge=0, description="Total clusters")
    pure_clusters: int = Field(default=0, ge=0, description="Pure clusters")
    total_records: int = Field(default=0, ge=0, description="Total records")
    matched_records: int = Field(default=0, ge=0, description="Matched records")
    unmatched_records: int = Field(default=0, ge=0, description="Unmatched records")

    evaluation_timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Evaluation timestamp",
    )

    @computed_field
    @property
    def precision(self) -> float:
        """Calculate precision.

        Returns:
            float: Precision score (0-1).
        """
        total = self.true_positives + self.false_positives
        return self.true_positives / total if total > 0 else 0.0

    @computed_field
    @property
    def recall(self) -> float:
        """Calculate recall.

        Returns:
            float: Recall score (0-1).
        """
        total = self.true_positives + self.false_negatives
        return self.true_positives / total if total > 0 else 0.0

    @computed_field
    @property
    def f1_score(self) -> float:
        """Calculate F1 score.

        Returns:
            float: F1 score (0-1).
        """
        if self.precision + self.recall == 0:
            return 0.0
        return 2 * (self.precision * self.recall) / (self.precision + self.recall)

    @computed_field
    @property
    def cluster_purity(self) -> float:
        """Calculate cluster purity.

        Returns:
            float: Cluster purity (0-1).
        """
        if self.total_clusters == 0:
            return 0.0
        return self.pure_clusters / self.total_clusters

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary.

        Returns:
            dict: Metrics as dictionary.
        """
        return {
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "true_negatives": self.true_negatives,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1_score": round(self.f1_score, 4),
            "cluster_purity": round(self.cluster_purity, 4),
            "total_clusters": self.total_clusters,
            "pure_clusters": self.pure_clusters,
            "total_records": self.total_records,
            "matched_records": self.matched_records,
            "unmatched_records": self.unmatched_records,
            "evaluation_timestamp": self.evaluation_timestamp.isoformat(),
        }
