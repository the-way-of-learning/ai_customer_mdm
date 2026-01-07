"""UK Insurance Master Data Management.

A production-ready MDM solution for entity resolution across
multiple source systems in a UK insurance context.

This package provides:
- Data ingestion and normalisation
- Entity matching using embeddings and probabilistic scoring
- Graph-based entity clustering with Neo4j
- Golden record creation with survivorship rules
- Validation against ground truth

Example:
    >>> from uk_insurance_mdm.pipeline import MDMPipeline
    >>> pipeline = MDMPipeline.from_settings()
    >>> with pipeline:
    ...     results = pipeline.run()
"""

__version__ = "1.0.0"
__author__ = "Data Engineering Team"

from uk_insurance_mdm.main import app, main

__all__ = [
    "app",
    "main",
]
