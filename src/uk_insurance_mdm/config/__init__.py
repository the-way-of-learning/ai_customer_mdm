"""Configuration package for UK Insurance MDM.

This package provides centralised configuration management and logging
setup for the MDM pipeline.

Modules:
    settings: Pydantic-based configuration management.
    logging_config: Structured logging configuration.
"""

from uk_insurance_mdm.config.logging_config import (
    LogContext,
    PipelineLogger,
    get_logger,
    setup_logging,
)
from uk_insurance_mdm.config.settings import Settings, get_settings, reset_settings

__all__ = [
    "Settings",
    "get_settings",
    "reset_settings",
    "setup_logging",
    "get_logger",
    "LogContext",
    "PipelineLogger",
]
