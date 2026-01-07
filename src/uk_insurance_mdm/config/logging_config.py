"""Logging configuration for the UK Insurance MDM pipeline.

This module provides structured logging using structlog with support for
both JSON and console output formats. The logging configuration integrates
with the application settings for consistent behaviour.

Example:
    >>> from config.logging_config import setup_logging, get_logger
    >>> setup_logging()
    >>> logger = get_logger(__name__)
    >>> logger.info("Pipeline started", stage="ingestion", records=1000)

Attributes:
    setup_logging: Configure the logging system.
    get_logger: Get a logger instance for a module.
"""

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog
from structlog.typing import EventDict, WrappedLogger


def add_timestamp(
    logger: WrappedLogger,
    method_name: str,
    event_dict: EventDict,
) -> EventDict:
    """Add ISO format timestamp to log events.

    Args:
        logger: The wrapped logger instance.
        method_name: The name of the log method called.
        event_dict: The event dictionary to modify.

    Returns:
        EventDict: The modified event dictionary with timestamp.
    """
    event_dict["timestamp"] = datetime.now(timezone.utc).isoformat()
    return event_dict


def add_service_context(
    logger: WrappedLogger,
    method_name: str,
    event_dict: EventDict,
) -> EventDict:
    """Add service context to log events.

    Args:
        logger: The wrapped logger instance.
        method_name: The name of the log method called.
        event_dict: The event dictionary to modify.

    Returns:
        EventDict: The modified event dictionary with service context.
    """
    event_dict["service"] = "uk-insurance-mdm"
    event_dict["version"] = "1.0.0"
    return event_dict


def setup_logging(
    level: str = "INFO",
    log_format: str = "json",
    log_file: Path | None = None,
    enable_console: bool = True,
) -> None:
    """Configure the logging system.

    Sets up structlog with the specified configuration, including
    processors for timestamp, service context, and output formatting.

    Args:
        level: The logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_format: Output format, either 'json' or 'console'.
        log_file: Path to log file, or None for stdout only.
        enable_console: Whether to enable console output.

    Example:
        >>> setup_logging(level="DEBUG", log_format="console")
        >>> logger = get_logger(__name__)
        >>> logger.debug("Debug message")
    """
    # Determine log level
    log_level = getattr(logging, level.upper(), logging.INFO)

    # Create handlers
    handlers: list[logging.Handler] = []

    if enable_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        handlers.append(console_handler)

    if log_file:
        # Ensure log directory exists
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(log_level)
        handlers.append(file_handler)

    # Configure standard logging
    logging.basicConfig(
        format="%(message)s",
        level=log_level,
        handlers=handlers,
        force=True,
    )

    # Configure structlog processors
    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.PositionalArgumentsFormatter(),
        add_timestamp,
        add_service_context,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    if log_format == "json":
        # JSON format for production
        processors = shared_processors + [
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ]
    else:
        # Console format for development
        processors = shared_processors + [
            structlog.dev.ConsoleRenderer(
                colors=True,
                exception_formatter=structlog.dev.rich_traceback,
            ),
        ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Get a logger instance for a module.

    Args:
        name: The module name, typically __name__.

    Returns:
        BoundLogger: A structlog bound logger instance.

    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Processing records", count=100)
    """
    return structlog.get_logger(name)


class LogContext:
    """Context manager for adding temporary log context.

    This class provides a context manager that adds key-value pairs
    to all log messages within its scope.

    Example:
        >>> logger = get_logger(__name__)
        >>> with LogContext(pipeline_stage="ingestion", source="PAS"):
        ...     logger.info("Processing started")
        ...     # Log will include pipeline_stage and source
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the log context.

        Args:
            **kwargs: Key-value pairs to add to log context.
        """
        self._context = kwargs
        self._token: Any = None

    def __enter__(self) -> "LogContext":
        """Enter the context and bind log variables."""
        self._token = structlog.contextvars.bind_contextvars(**self._context)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit the context and clear bound variables."""
        structlog.contextvars.clear_contextvars()


class PipelineLogger:
    """Specialised logger for pipeline stages.

    This class provides convenience methods for logging common pipeline
    events with consistent formatting and context.

    Attributes:
        logger: The underlying structlog logger.
        stage: The current pipeline stage name.

    Example:
        >>> pl = PipelineLogger("ingestion")
        >>> pl.start(total_records=100000)
        >>> pl.progress(processed=50000, total=100000)
        >>> pl.complete(duration_seconds=120.5)
    """

    def __init__(self, stage: str) -> None:
        """Initialize the pipeline logger.

        Args:
            stage: The pipeline stage name.
        """
        self.logger = get_logger(f"pipeline.{stage}")
        self.stage = stage

    def start(self, **kwargs: Any) -> None:
        """Log pipeline stage start.

        Args:
            **kwargs: Additional context to include.
        """
        
        self.logger.info(
            f"Stage '{self.stage}' started",
            event_type="stage_start",
            stage=self.stage,
            **kwargs,
        )

    def progress(
        self,
        processed: int,
        total: int,
        **kwargs: Any,
    ) -> None:
        """Log pipeline progress.

        Args:
            processed: Number of records processed.
            total: Total number of records.
            **kwargs: Additional context to include.
        """
        percentage = (processed / total * 100) if total > 0 else 0
        self.logger.info(
            f"Stage '{self.stage}' progress: {percentage:.1f}%",
            event_type="stage_progress",
            stage=self.stage,
            processed=processed,
            total=total,
            percentage=round(percentage, 2),
            **kwargs,
        )

    def complete(self, duration_seconds: float, **kwargs: Any) -> None:
        """Log pipeline stage completion.

        Args:
            duration_seconds: Time taken in seconds.
            **kwargs: Additional context to include.
        """
        self.logger.info(
            f"Stage '{self.stage}' completed in {duration_seconds:.2f}s",
            event_type="stage_complete",
            stage=self.stage,
            duration_seconds=round(duration_seconds, 2),
            **kwargs,
        )

    def error(self, message: str, **kwargs: Any) -> None:
        """Log pipeline error.

        Args:
            message: Error message.
            **kwargs: Additional context to include.
        """
        self.logger.error(
            f"Stage '{self.stage}' error: {message}",
            event_type="stage_error",
            stage=self.stage,
            **kwargs,
        )

    def warning(self, message: str, **kwargs: Any) -> None:
        """Log pipeline warning.

        Args:
            message: Warning message.
            **kwargs: Additional context to include.
        """
        self.logger.warning(
            f"Stage '{self.stage}' warning: {message}",
            event_type="stage_warning",
            stage=self.stage,
            **kwargs,
        )

    def metric(self, name: str, value: float, **kwargs: Any) -> None:
        """Log a metric value.

        Args:
            name: Metric name.
            value: Metric value.
            **kwargs: Additional context to include.
        """
        self.logger.info(
            f"Metric: {name}={value}",
            event_type="metric",
            stage=self.stage,
            metric_name=name,
            metric_value=value,
            **kwargs,
        )
