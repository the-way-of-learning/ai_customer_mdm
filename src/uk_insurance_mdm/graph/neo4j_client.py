"""Neo4j database client for the MDM pipeline.

This module provides a connection manager and client for Neo4j operations,
with support for connection pooling, retry logic, and transaction management.

Classes:
    Neo4jClient: Main client for Neo4j database operations.
    Neo4jConnectionError: Custom exception for connection issues.

Example:
    >>> from uk_insurance_mdm.graph.neo4j_client import Neo4jClient
    >>> client = Neo4jClient.from_settings()
    >>> with client:
    ...     result = client.execute_query("MATCH (n) RETURN count(n)")
"""

import time
from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional

from neo4j import GraphDatabase, Session, Transaction
from neo4j.exceptions import (
    AuthError,
    ServiceUnavailable,
    SessionExpired,
    TransientError,
)

from uk_insurance_mdm.config.logging_config import get_logger

logger = get_logger(__name__)


class Neo4jConnectionError(Exception):
    """Custom exception for Neo4j connection errors."""

    pass


class Neo4jClient:
    """Client for Neo4j database operations.

    This class provides a high-level interface to Neo4j with support for
    connection pooling, automatic retries, and transaction management.

    Attributes:
        uri: Neo4j connection URI.
        database: Target database name.
        _driver: Neo4j driver instance.

    Example:
        >>> client = Neo4jClient(
        ...     uri="bolt://localhost:7687",
        ...     username="neo4j",
        ...     password="password"
        ... )
        >>> with client:
        ...     result = client.execute_query("RETURN 1 AS num")
        ...     print(result[0]["num"])
        1
    """

    def __init__(
        self,
        uri: str,
        username: str,
        password: str,
        database: str = "neo4j",
        max_connection_pool_size: int = 50,
        connection_timeout: int = 30,
    ) -> None:
        """Initialize the Neo4j client.

        Args:
            uri: Neo4j connection URI (e.g., bolt://localhost:7687).
            username: Database username.
            password: Database password.
            database: Target database name.
            max_connection_pool_size: Maximum connections in pool.
            connection_timeout: Connection timeout in seconds.

        Raises:
            Neo4jConnectionError: If connection cannot be established.
        """
        self.uri = uri
        self.database = database
        self._driver = None
        self._username = username
        self._password = password
        self._max_pool_size = max_connection_pool_size
        self._connection_timeout = connection_timeout

        logger.info(
            "Initializing Neo4j client",
            uri=uri,
            database=database,
            max_pool_size=max_connection_pool_size,
        )

    @classmethod
    def from_settings(cls) -> "Neo4jClient":
        """Create a client from application settings.

        Returns:
            Neo4jClient: Configured client instance.

        Example:
            >>> client = Neo4jClient.from_settings()
        """
        from uk_insurance_mdm.config.settings import get_settings

        settings = get_settings()
        return cls(
            uri=settings.neo4j.uri,
            username=settings.neo4j.username,
            password=settings.neo4j.password,
            database=settings.neo4j.database,
            max_connection_pool_size=settings.neo4j.max_connection_pool_size,
            connection_timeout=settings.neo4j.connection_timeout,
        )

    def connect(self) -> None:
        """Establish connection to Neo4j.

        Raises:
            Neo4jConnectionError: If connection fails.
        """
        try:
            self._driver = GraphDatabase.driver(
                self.uri,
                auth=(self._username, self._password),
                max_connection_pool_size=self._max_pool_size,
                connection_timeout=self._connection_timeout,
            )
            # Verify connection
            self._driver.verify_connectivity()
            logger.info("Successfully connected to Neo4j", uri=self.uri)
        except AuthError as e:
            logger.error("Neo4j authentication failed", error=str(e))
            raise Neo4jConnectionError(f"Authentication failed: {e}") from e
        except ServiceUnavailable as e:
            logger.error("Neo4j service unavailable", uri=self.uri, error=str(e))
            raise Neo4jConnectionError(f"Service unavailable: {e}") from e
        except Exception as e:
            logger.error("Failed to connect to Neo4j", error=str(e))
            raise Neo4jConnectionError(f"Connection failed: {e}") from e

    def close(self) -> None:
        """Close the Neo4j connection."""
        if self._driver:
            self._driver.close()
            self._driver = None
            logger.info("Neo4j connection closed")

    def __enter__(self) -> "Neo4jClient":
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit."""
        self.close()

    @property
    def is_connected(self) -> bool:
        """Check if client is connected.

        Returns:
            bool: True if connected.
        """
        if not self._driver:
            return False
        try:
            self._driver.verify_connectivity()
            return True
        except Exception:
            return False

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        """Get a database session.

        Yields:
            Session: Neo4j session.

        Raises:
            Neo4jConnectionError: If not connected.
        """
        if not self._driver:
            raise Neo4jConnectionError("Not connected to Neo4j")

        session = self._driver.session(database=self.database)
        try:
            yield session
        finally:
            session.close()

    def execute_query(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None,
        retry_count: int = 3,
        retry_delay: float = 1.0,
    ) -> List[Dict[str, Any]]:
        """Execute a Cypher query and return results.

        Args:
            query: Cypher query string.
            parameters: Query parameters.
            retry_count: Number of retries on transient errors.
            retry_delay: Delay between retries in seconds.

        Returns:
            List[Dict[str, Any]]: Query results as list of dictionaries.

        Raises:
            Neo4jConnectionError: If query execution fails.

        Example:
            >>> results = client.execute_query(
            ...     "MATCH (p:Person {name: $name}) RETURN p",
            ...     {"name": "John"}
            ... )
        """
        parameters = parameters or {}
        last_error = None

        for attempt in range(retry_count):
            try:
                with self.session() as session:
                    result = session.run(query, parameters)
                    records = [dict(record) for record in result]
                    return records

            except (TransientError, SessionExpired) as e:
                last_error = e
                logger.warning(
                    "Transient Neo4j error, retrying",
                    attempt=attempt + 1,
                    max_attempts=retry_count,
                    error=str(e),
                )
                time.sleep(retry_delay * (attempt + 1))

            except Exception as e:
                logger.error("Neo4j query failed", query=query[:100], error=str(e))
                raise Neo4jConnectionError(f"Query failed: {e}") from e

        raise Neo4jConnectionError(f"Query failed after {retry_count} retries: {last_error}")

    def execute_write(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute a write query within a transaction.

        Args:
            query: Cypher query string.
            parameters: Query parameters.

        Returns:
            Dict[str, Any]: Query summary statistics.

        Example:
            >>> stats = client.execute_write(
            ...     "CREATE (p:Person {name: $name})",
            ...     {"name": "John"}
            ... )
        """
        parameters = parameters or {}

        def _write_tx(tx: Transaction) -> Dict[str, Any]:
            result = tx.run(query, parameters)
            summary = result.consume()
            return {
                "nodes_created": summary.counters.nodes_created,
                "nodes_deleted": summary.counters.nodes_deleted,
                "relationships_created": summary.counters.relationships_created,
                "relationships_deleted": summary.counters.relationships_deleted,
                "properties_set": summary.counters.properties_set,
            }

        with self.session() as session:
            return session.execute_write(_write_tx)

    def execute_batch(
        self,
        query: str,
        batch_data: List[Dict[str, Any]],
        batch_size: int = 1000,
    ) -> Dict[str, int]:
        """Execute a query in batches using UNWIND.

        Args:
            query: Cypher query with $batch parameter for UNWIND.
            batch_data: List of parameter dictionaries.
            batch_size: Number of records per batch.

        Returns:
            Dict[str, int]: Aggregated statistics.

        Example:
            >>> stats = client.execute_batch(
            ...     "UNWIND $batch AS row CREATE (p:Person {name: row.name})",
            ...     [{"name": "John"}, {"name": "Jane"}]
            ... )
        """
        total_stats = {
            "nodes_created": 0,
            "nodes_deleted": 0,
            "relationships_created": 0,
            "relationships_deleted": 0,
            "properties_set": 0,
            "batches_processed": 0,
        }

        for i in range(0, len(batch_data), batch_size):
            batch = batch_data[i : i + batch_size]
            stats = self.execute_write(query, {"batch": batch})

            for key in ["nodes_created", "nodes_deleted", "relationships_created",
                        "relationships_deleted", "properties_set"]:
                total_stats[key] += stats.get(key, 0)
            total_stats["batches_processed"] += 1

            if total_stats["batches_processed"] % 10 == 0:
                logger.debug(
                    "Batch progress",
                    processed=i + len(batch),
                    total=len(batch_data),
                    batches=total_stats["batches_processed"],
                )

        return total_stats

    def create_indexes(self, indexes: List[Dict[str, Any]]) -> None:
        """Create database indexes.

        Args:
            indexes: List of index definitions with keys:
                - label: Node label
                - properties: List of property names
                - unique: Whether index should be unique

        Example:
            >>> client.create_indexes([
            ...     {"label": "Person", "properties": ["record_id"], "unique": True},
            ...     {"label": "Person", "properties": ["postcode"]},
            ... ])
        """
        for index_def in indexes:
            label = index_def["label"]
            properties = index_def["properties"]
            unique = index_def.get("unique", False)

            prop_list = ", ".join(f"n.{p}" for p in properties)

            if unique:
                query = f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE ({prop_list}) IS UNIQUE"
            else:
                index_name = f"idx_{label.lower()}_{'_'.join(properties)}"
                query = f"CREATE INDEX {index_name} IF NOT EXISTS FOR (n:{label}) ON ({prop_list})"

            try:
                self.execute_write(query)
                logger.info(
                    "Created index",
                    label=label,
                    properties=properties,
                    unique=unique,
                )
            except Exception as e:
                logger.warning(
                    "Failed to create index",
                    label=label,
                    properties=properties,
                    error=str(e),
                )

    def clear_database(self, confirm: bool = False) -> None:
        """Clear all nodes and relationships from the database.

        Args:
            confirm: Must be True to proceed with deletion.

        Raises:
            ValueError: If confirm is not True.
        """
        if not confirm:
            raise ValueError("Must set confirm=True to clear database")

        logger.warning("Clearing all data from Neo4j database", database=self.database)

        # Delete in batches to avoid memory issues
        while True:
            result = self.execute_query(
                "MATCH (n) WITH n LIMIT 10000 DETACH DELETE n RETURN count(*) AS deleted"
            )
            deleted = result[0]["deleted"] if result else 0
            if deleted == 0:
                break
            logger.debug("Deleted batch", count=deleted)

        logger.info("Database cleared")

    def get_statistics(self) -> Dict[str, int]:
        """Get database statistics.

        Returns:
            Dict[str, int]: Node and relationship counts by label/type.
        """
        # Count nodes by label
        node_result = self.execute_query("""
            CALL db.labels() YIELD label
            CALL apoc.cypher.run('MATCH (n:`' + label + '`) RETURN count(n) AS count', {})
            YIELD value
            RETURN label, value.count AS count
        """)

        # Fallback if APOC not available
        if not node_result:
            node_result = self.execute_query("""
                MATCH (n)
                WITH labels(n) AS labels, count(*) AS count
                UNWIND labels AS label
                RETURN label, count
            """)

        # Count relationships by type
        rel_result = self.execute_query("""
            MATCH ()-[r]->()
            RETURN type(r) AS type, count(*) AS count
        """)

        stats = {"nodes": {}, "relationships": {}}
        for record in node_result:
            stats["nodes"][record["label"]] = record["count"]
        for record in rel_result:
            stats["relationships"][record["type"]] = record["count"]

        return stats
