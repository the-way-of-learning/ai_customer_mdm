"""Configuration settings for the UK Insurance MDM pipeline.

This module provides a centralised configuration management system using
Pydantic Settings. All configuration values can be overridden via environment
variables or a .env file.

Example:
    >>> from config.settings import get_settings
    >>> settings = get_settings()
    >>> print(settings.neo4j_uri)
    bolt://localhost:7687

Attributes:
    Settings: Main configuration class with all pipeline settings.
    get_settings: Factory function to get cached settings instance.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Neo4jSettings(BaseSettings):
    """Neo4j database connection settings."""

    model_config = SettingsConfigDict(
        env_prefix="NEO4J_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    uri: str = Field(
        default="bolt://localhost:7687",
        description="Neo4j connection URI",
    )
    username: str = Field(
        default="neo4j",
        description="Neo4j username",
    )
    password: str = Field(
        default="password",
        description="Neo4j password",
    )
    database: str = Field(
        default="neo4j",
        description="Neo4j database name",
    )
    max_connection_pool_size: int = Field(
        default=50,
        ge=1,
        le=100,
        description="Maximum number of connections in the pool",
    )
    connection_timeout: int = Field(
        default=30,
        ge=5,
        le=300,
        description="Connection timeout in seconds",
    )


class DataSettings(BaseSettings):
    """Data file path settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Field(
        default=Path("./data"),
        description="Base directory for data files",
    )
    web_quote_file: str = Field(
        default="web_quote_system.csv",
        description="Web quote system CSV filename",
    )
    pas_file: str = Field(
        default="policy_admin_system.csv",
        description="Policy administration system CSV filename",
    )
    claims_file: str = Field(
        default="claims_management.csv",
        description="Claims management CSV filename",
    )
    broker_file: str = Field(
        default="broker_portal.csv",
        description="Broker portal CSV filename",
    )

    @property
    def web_quote_path(self) -> Path:
        """Get full path to web quote file."""
        return self.data_dir / self.web_quote_file

    @property
    def pas_path(self) -> Path:
        """Get full path to PAS file."""
        return self.data_dir / self.pas_file

    @property
    def claims_path(self) -> Path:
        """Get full path to claims file."""
        return self.data_dir / self.claims_file

    @property
    def broker_path(self) -> Path:
        """Get full path to broker file."""
        return self.data_dir / self.broker_file


class ModelSettings(BaseSettings):
    """Machine learning model settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence transformer model name",
    )
    embedding_dimension: int = Field(
        default=384,
        description="Embedding vector dimension",
    )
    embedding_batch_size: int = Field(
        default=256,
        ge=1,
        le=1024,
        description="Batch size for embedding generation",
    )
    device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu",
        description="Device for model inference",
    )


class MatchingSettings(BaseSettings):
    """Entity matching configuration settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    match_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Minimum score for automatic match",
    )
    review_threshold: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="Minimum score for review queue",
    )
    weight_name_similarity: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Weight for name similarity",
    )
    weight_address_similarity: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
        description="Weight for address similarity",
    )
    weight_postcode_match: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Weight for postcode match",
    )
    weight_dob_match: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Weight for date of birth match",
    )
    weight_phone_similarity: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Weight for phone similarity",
    )
    weight_email_similarity: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Weight for email similarity",
    )
    weight_ni_number_match: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Weight for NI number match",
    )

    @field_validator("review_threshold")
    @classmethod
    def review_must_be_less_than_match(
        cls, v: float, info
    ) -> float:
        """Validate that review threshold is less than match threshold."""
        # Note: Cross-field validation handled at Settings level
        return v


class ProcessingSettings(BaseSettings):
    """Data processing configuration settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    batch_size: int = Field(
        default=1000,
        ge=100,
        le=10000,
        description="Records per batch",
    )
    max_workers: int = Field(
        default=4,
        ge=1,
        le=32,
        description="Maximum parallel workers",
    )
    enable_checkpointing: bool = Field(
        default=True,
        description="Enable checkpoint saving",
    )
    checkpoint_dir: Path = Field(
        default=Path("./checkpoints"),
        description="Directory for checkpoints",
    )


class LoggingSettings(BaseSettings):
    """Logging configuration settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Logging level",
    )
    log_format: Literal["json", "console"] = Field(
        default="json",
        description="Log output format",
    )
    log_file: Path | None = Field(
        default=Path("./logs/mdm_pipeline.log"),
        description="Log file path (None for stdout only)",
    )
    enable_console_log: bool = Field(
        default=True,
        description="Enable console logging",
    )


class FeatureFlags(BaseSettings):
    """Feature flags for optional functionality."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    enable_ai_review: bool = Field(
        default=False,
        description="Enable AI-assisted review for edge cases",
    )
    enable_nickname_expansion: bool = Field(
        default=True,
        description="Enable nickname to legal name expansion",
    )
    enable_address_standardisation: bool = Field(
        default=True,
        description="Enable address standardisation",
    )
    enable_typo_detection: bool = Field(
        default=True,
        description="Enable typo detection and correction",
    )


class ValidationSettings(BaseSettings):
    """Validation and ground truth settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    enable_ground_truth_validation: bool = Field(
        default=True,
        description="Enable validation against ground truth",
    )
    ground_truth_column: str = Field(
        default="Global_Entity_ID",
        description="Column name containing ground truth entity ID",
    )


class Settings(BaseSettings):
    """Main settings class aggregating all configuration sections.

    This class provides a unified interface to all configuration settings
    for the MDM pipeline. Settings can be overridden via environment
    variables or a .env file.

    Attributes:
        neo4j: Neo4j database connection settings.
        data: Data file path settings.
        model: Machine learning model settings.
        matching: Entity matching configuration.
        processing: Data processing configuration.
        logging: Logging configuration.
        features: Feature flags.
        validation: Validation settings.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    neo4j: Neo4jSettings = Field(default_factory=Neo4jSettings)
    data: DataSettings = Field(default_factory=DataSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    matching: MatchingSettings = Field(default_factory=MatchingSettings)
    processing: ProcessingSettings = Field(default_factory=ProcessingSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    features: FeatureFlags = Field(default_factory=FeatureFlags)
    validation: ValidationSettings = Field(default_factory=ValidationSettings)

    def validate_thresholds(self) -> None:
        """Validate that review threshold is less than match threshold."""
        if self.matching.review_threshold >= self.matching.match_threshold:
            raise ValueError(
                f"review_threshold ({self.matching.review_threshold}) must be "
                f"less than match_threshold ({self.matching.match_threshold})"
            )

    def validate_weights(self) -> None:
        """Validate that matching weights sum to approximately 1.0."""
        total = (
            self.matching.weight_name_similarity
            + self.matching.weight_address_similarity
            + self.matching.weight_postcode_match
            + self.matching.weight_dob_match
            + self.matching.weight_phone_similarity
            + self.matching.weight_email_similarity
            + self.matching.weight_ni_number_match
        )
        if not (0.99 <= total <= 1.01):
            raise ValueError(
                f"Matching weights must sum to 1.0, got {total:.2f}"
            )


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance.

    This function returns a cached Settings instance, ensuring that
    configuration is only loaded once per process.

    Returns:
        Settings: The application settings.

    Example:
        >>> settings = get_settings()
        >>> print(settings.neo4j.uri)
        bolt://localhost:7687
    """
    settings = Settings()
    settings.validate_thresholds()
    settings.validate_weights()
    return settings


def reset_settings() -> None:
    """Reset the cached settings instance.

    This function clears the settings cache, forcing a reload on the
    next call to get_settings(). Useful for testing.
    """
    get_settings.cache_clear()
