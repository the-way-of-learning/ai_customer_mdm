"""Graph database operations for UK Insurance MDM.

This package provides Neo4j connectivity, schema management,
and graph operations for the MDM pipeline.

Modules:
    neo4j_client: Neo4j connection management.
    operations: High-level graph operations.
"""

from uk_insurance_mdm.graph.neo4j_client import Neo4jClient, Neo4jConnectionError
from uk_insurance_mdm.graph.operations import GraphOperations, GraphSchema

__all__ = [
    "Neo4jClient",
    "Neo4jConnectionError",
    "GraphOperations",
    "GraphSchema",
]
