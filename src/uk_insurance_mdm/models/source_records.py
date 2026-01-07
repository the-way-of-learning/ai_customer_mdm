"""Pydantic models for source system records.

This module defines data models for records from each source system,
with validation and normalisation logic.

Classes:
    BaseSourceRecord: Abstract base class for all source records.
    WebQuoteRecord: Record from Web Quote System.
    PASRecord: Record from Policy Administration System.
    ClaimsRecord: Record from Claims Management System.
    BrokerRecord: Record from Broker Portal.
    NormalisedRecord: Unified record format for matching.
"""

from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SourceSystem(str, Enum):
    """Enumeration of source systems."""

    WEB_QUOTE = "WEB_QUOTE"
    PAS = "PAS"
    CLAIMS = "CLAIMS"
    BROKER = "BROKER"


class BaseSourceRecord(BaseModel):
    """Base class for all source system records.

    Attributes:
        global_entity_id: Ground truth entity identifier (for validation).
        source_system: The originating source system.
        record_id: Unique identifier within the source system.
        ingested_at: Timestamp when record was ingested.
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
        extra="ignore",
    )

    global_entity_id: str = Field(
        ...,
        description="Ground truth entity ID for validation",
    )
    source_system: SourceSystem = Field(
        ...,
        description="Source system identifier",
    )
    record_id: str = Field(
        ...,
        description="Unique record identifier",
    )
    ingested_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Ingestion timestamp",
    )


class WebQuoteRecord(BaseSourceRecord):
    """Record from Web Quote System.

    Contains informal, high-speed entry data from aggregators
    and direct quotes. May contain nicknames and abbreviated addresses.

    Attributes:
        quote_ref: Quote reference number.
        first_name: Customer first name (may be nickname).
        surname: Customer surname.
        postcode: UK postcode (may lack space).
        email_personal: Personal email address.
        mobile_number: Mobile phone number.
        vehicle_reg_mark: Vehicle registration mark.
        address_line: Single-line address.
        date_of_birth: Customer date of birth.
        quote_type: Type of insurance quote.
        quote_premium: Quoted premium amount.
        aggregator_source: Source aggregator name.
    """

    source_system: SourceSystem = Field(default=SourceSystem.WEB_QUOTE)

    quote_ref: str = Field(..., description="Quote reference number")
    first_name: str = Field(..., description="First name (may be nickname)")
    surname: str = Field(..., description="Surname")
    postcode: str = Field(..., description="UK postcode")
    email_personal: str = Field(default="", description="Personal email")
    mobile_number: str = Field(default="", description="Mobile phone")
    vehicle_reg_mark: str = Field(default="", description="Vehicle registration")
    address_line: str = Field(default="", description="Single-line address")
    date_of_birth: date | None = Field(default=None, description="Date of birth")
    quote_type: str = Field(default="", description="Quote type")
    quote_premium: float | None = Field(default=None, description="Premium amount")
    aggregator_source: str = Field(default="", description="Aggregator source")

    @field_validator("postcode")
    @classmethod
    def normalise_postcode(cls, v: str) -> str:
        """Ensure postcode is uppercase and stripped."""
        return v.upper().strip() if v else ""

    @field_validator("first_name", "surname")
    @classmethod
    def normalise_name(cls, v: str) -> str:
        """Normalise name fields."""
        return v.strip().title() if v else ""


class PASRecord(BaseSourceRecord):
    """Record from Policy Administration System.

    Contains verified, high-accuracy policyholder data with
    Royal Mail PAF formatted addresses.

    Attributes:
        policy_id: Policy identifier.
        title: Customer title (Mr, Mrs, etc.).
        legal_forename: Legal first name.
        legal_middle_name: Middle name.
        legal_surname: Legal surname.
        full_name: Full formatted name.
        date_of_birth: Date of birth (ISO format).
        ni_number_masked: Masked National Insurance number.
        full_uk_address: Royal Mail PAF formatted address.
        post_town: Town name (uppercase).
        postcode: UK postcode (with space).
        home_telephone: Home phone number.
        mobile_telephone: Mobile phone number.
        email_address: Email address.
        policy_type: Type of insurance policy.
        policy_status: Current policy status.
        last_updated: Record last updated timestamp.
    """

    source_system: SourceSystem = Field(default=SourceSystem.PAS)

    policy_id: str = Field(..., description="Policy identifier")
    title: str = Field(default="", description="Title")
    legal_forename: str = Field(..., description="Legal first name")
    legal_middle_name: str = Field(default="", description="Middle name")
    legal_surname: str = Field(..., description="Legal surname")
    full_name: str = Field(default="", description="Full formatted name")
    date_of_birth: date | None = Field(default=None, description="Date of birth")
    ni_number_masked: str = Field(default="", description="Masked NI number")
    full_uk_address: str = Field(default="", description="PAF formatted address")
    post_town: str = Field(default="", description="Town name")
    postcode: str = Field(..., description="UK postcode")
    home_telephone: str = Field(default="", description="Home phone")
    mobile_telephone: str = Field(default="", description="Mobile phone")
    email_address: str = Field(default="", description="Email address")
    policy_type: str = Field(default="", description="Policy type")
    policy_status: str = Field(default="", description="Policy status")
    last_updated: datetime | None = Field(default=None, description="Last updated")

    @field_validator("postcode")
    @classmethod
    def normalise_postcode(cls, v: str) -> str:
        """Ensure postcode is uppercase and stripped."""
        return v.upper().strip() if v else ""


class ClaimsRecord(BaseSourceRecord):
    """Record from Claims Management System.

    Contains claims data often entered during stressful incidents.
    May contain typos and maiden names.

    Attributes:
        claim_ref: Claim reference number.
        policy_link_id: Linked policy identifier.
        claim_date: Date claim was filed.
        involved_party_name: Full name of involved party.
        claimant_first_name: Claimant first name.
        claimant_surname: Claimant surname (may be maiden name).
        address_at_incident: Address at time of incident.
        postcode: UK postcode.
        contact_number: Contact phone number.
        alternative_contact: Alternative phone number.
        email: Email address.
        incident_type: Type of incident.
        claim_status: Current claim status.
    """

    source_system: SourceSystem = Field(default=SourceSystem.CLAIMS)

    claim_ref: str = Field(..., description="Claim reference")
    policy_link_id: str = Field(default="", description="Linked policy ID")
    claim_date: date | None = Field(default=None, description="Claim date")
    involved_party_name: str = Field(default="", description="Involved party name")
    claimant_first_name: str = Field(..., description="Claimant first name")
    claimant_surname: str = Field(..., description="Claimant surname")
    address_at_incident: str = Field(default="", description="Incident address")
    postcode: str = Field(..., description="UK postcode")
    contact_number: str = Field(default="", description="Contact phone")
    alternative_contact: str = Field(default="", description="Alternative phone")
    email: str = Field(default="", description="Email address")
    incident_type: str = Field(default="", description="Incident type")
    claim_status: str = Field(default="", description="Claim status")

    @field_validator("postcode")
    @classmethod
    def normalise_postcode(cls, v: str) -> str:
        """Ensure postcode is uppercase and stripped."""
        return v.upper().strip() if v else ""


class BrokerRecord(BaseSourceRecord):
    """Record from UK Broker Portal.

    Contains third-party broker managed data with varying
    data standards and detail levels.

    Attributes:
        broker_client_id: Broker's client identifier.
        broker_code: Broker identifier code.
        broker_name: Broker company name.
        client_full_name: Client full name (various formats).
        client_first_name: Client first name.
        client_last_name: Client last name.
        client_title: Client title.
        date_of_birth: Date of birth.
        client_address: Client address (partial).
        client_postcode: UK postcode.
        home_phone: Home telephone (may be more recent).
        mobile_phone: Mobile phone.
        work_email: Work email address.
        personal_email: Personal email address.
        last_renewal_date: Last policy renewal date.
        data_last_updated: Data last updated timestamp.
    """

    source_system: SourceSystem = Field(default=SourceSystem.BROKER)

    broker_client_id: str = Field(..., description="Broker client ID")
    broker_code: str = Field(default="", description="Broker code")
    broker_name: str = Field(default="", description="Broker name")
    client_full_name: str = Field(default="", description="Client full name")
    client_first_name: str = Field(..., description="Client first name")
    client_last_name: str = Field(..., description="Client last name")
    client_title: str = Field(default="", description="Client title")
    date_of_birth: date | None = Field(default=None, description="Date of birth")
    client_address: str = Field(default="", description="Client address")
    client_postcode: str = Field(..., description="UK postcode")
    home_phone: str = Field(default="", description="Home phone")
    mobile_phone: str = Field(default="", description="Mobile phone")
    work_email: str = Field(default="", description="Work email")
    personal_email: str = Field(default="", description="Personal email")
    last_renewal_date: date | None = Field(default=None, description="Last renewal")
    data_last_updated: datetime | None = Field(default=None, description="Last updated")

    @field_validator("client_postcode")
    @classmethod
    def normalise_postcode(cls, v: str) -> str:
        """Ensure postcode is uppercase and stripped."""
        return v.upper().strip() if v else ""


class NormalisedRecord(BaseModel):
    """Unified normalised record format for entity matching.

    This class represents a record that has been standardised from
    any source system into a common format suitable for matching.

    Attributes:
        record_id: Unique identifier combining source and ID.
        global_entity_id: Ground truth entity ID (for validation).
        source_system: Originating source system.
        original_record_id: Original ID in source system.
        first_name: Normalised first name.
        first_name_variants: List of name variants (nicknames).
        middle_name: Normalised middle name.
        surname: Normalised surname.
        surname_variants: List of surname variants (maiden names).
        full_name: Full normalised name string.
        title: Normalised title.
        date_of_birth: Date of birth.
        postcode: Normalised UK postcode (with space).
        postcode_area: Postcode area (outward code).
        address_normalised: Normalised single-line address.
        address_components: Parsed address components.
        mobile_phone: Normalised mobile phone.
        home_phone: Normalised home phone.
        email: Primary email address.
        email_domain: Email domain.
        ni_number_masked: Masked NI number.
        last_updated: Most recent update timestamp.
        data_quality_score: Overall data quality score (0-1).
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    record_id: str = Field(..., description="Unique record identifier")
    global_entity_id: str = Field(..., description="Ground truth entity ID")
    source_system: SourceSystem = Field(..., description="Source system")
    original_record_id: str = Field(..., description="Original record ID")

    # Name fields
    first_name: str = Field(..., description="Normalised first name")
    first_name_variants: list[str] = Field(
        default_factory=list,
        description="Name variants",
    )
    middle_name: str = Field(default="", description="Middle name")
    surname: str = Field(..., description="Normalised surname")
    surname_variants: list[str] = Field(
        default_factory=list,
        description="Surname variants",
    )
    full_name: str = Field(default="", description="Full name string")
    title: str = Field(default="", description="Title")

    # Identity fields
    date_of_birth: date | None = Field(default=None, description="Date of birth")

    # Address fields
    postcode: str = Field(..., description="Normalised postcode")
    postcode_area: str = Field(default="", description="Postcode area")
    address_normalised: str = Field(default="", description="Normalised address")
    address_components: dict[str, str] = Field(
        default_factory=dict,
        description="Parsed address components",
    )

    # Contact fields
    mobile_phone: str = Field(default="", description="Normalised mobile")
    home_phone: str = Field(default="", description="Normalised home phone")
    email: str = Field(default="", description="Primary email")
    email_domain: str = Field(default="", description="Email domain")

    # Additional fields
    ni_number_masked: str = Field(default="", description="Masked NI number")
    last_updated: datetime | None = Field(default=None, description="Last updated")

    # Quality metrics
    data_quality_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Data quality score",
    )

    def to_embedding_text(self) -> str:
        """Generate text representation for embedding.

        Returns:
            str: Text suitable for generating embeddings.
        """
        parts = [
            self.full_name or f"{self.first_name} {self.surname}",
            self.postcode,
            self.address_normalised,
        ]
        if self.date_of_birth:
            parts.append(self.date_of_birth.isoformat())
        return " | ".join(filter(None, parts))

    def to_blocking_keys(self) -> dict[str, str]:
        """Generate blocking keys for candidate pair generation.

        Returns:
            dict: Blocking keys for different strategies.
        """
        keys = {}

        # Postcode + DOB year
        if self.date_of_birth:
            keys["postcode_dob_year"] = (
                f"{self.postcode}_{self.date_of_birth.year}"
            )

        # Surname soundex + DOB (simplified)
        if self.date_of_birth:
            keys["surname_dob"] = (
                f"{self.surname[:3].upper()}_{self.date_of_birth.isoformat()}"
            )

        # Phone last 6 digits
        if self.mobile_phone and len(self.mobile_phone) >= 6:
            keys["phone_suffix"] = self.mobile_phone[-6:]
        if self.home_phone and len(self.home_phone) >= 6:
            keys["home_phone_suffix"] = self.home_phone[-6:]

        # Email username
        if self.email and "@" in self.email:
            email_user = self.email.split("@")[0].lower()
            keys["email_user"] = email_user

        return keys

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for Neo4j operations.

        Returns:
            dict: Record as dictionary with serialised dates.
        """
        data = self.model_dump()
        if data.get("date_of_birth"):
            data["date_of_birth"] = data["date_of_birth"].isoformat()
        if data.get("last_updated"):
            data["last_updated"] = data["last_updated"].isoformat()
        data["source_system"] = data["source_system"].value
        return data
