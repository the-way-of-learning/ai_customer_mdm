"""Neo4j schema definitions and graph operations.

This module defines the graph schema and provides operations for
creating nodes, relationships, and querying the graph.

Classes:
    GraphSchema: Schema definitions and index management.
    GraphOperations: High-level graph operations for MDM.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from uk_insurance_mdm.graph.neo4j_client import Neo4jClient
from uk_insurance_mdm.models import (
    EntityCluster,
    GoldenRecord,
    MatchResult,
    NormalisedRecord,
    SourceSystem,
)

from uk_insurance_mdm.config.logging_config import get_logger

logger = get_logger(__name__)


class GraphSchema:
    """Neo4j graph schema definitions.

    Defines node labels, relationship types, and indexes for the MDM graph.
    """

    # Node labels
    PERSON = "Person"
    SOURCE_RECORD = "SourceRecord"
    GOLDEN_RECORD = "GoldenRecord"
    ADDRESS = "Address"
    PHONE = "Phone"
    EMAIL = "Email"
    CLUSTER = "Cluster"

    # Relationship types
    HAS_SOURCE_RECORD = "HAS_SOURCE_RECORD"
    RESOLVED_TO = "RESOLVED_TO"
    MATCHED_TO = "MATCHED_TO"
    LIVES_AT = "LIVES_AT"
    HAS_PHONE = "HAS_PHONE"
    HAS_EMAIL = "HAS_EMAIL"
    BELONGS_TO_CLUSTER = "BELONGS_TO_CLUSTER"

    # Index definitions
    INDEXES = [
        {"label": "Person", "properties": ["record_id"], "unique": True},
        {"label": "Person", "properties": ["global_entity_id"]},
        {"label": "Person", "properties": ["postcode"]},
        {"label": "Person", "properties": ["surname"]},
        {"label": "SourceRecord", "properties": ["record_id"], "unique": True},
        {"label": "SourceRecord", "properties": ["source_system"]},
        {"label": "GoldenRecord", "properties": ["golden_id"], "unique": True},
        {"label": "GoldenRecord", "properties": ["cluster_id"]},
        {"label": "Address", "properties": ["postcode"]},
        {"label": "Phone", "properties": ["normalised_number"], "unique": True},
        {"label": "Email", "properties": ["normalised_email"], "unique": True},
        {"label": "Cluster", "properties": ["cluster_id"], "unique": True},
    ]

    @classmethod
    def create_schema(cls, client: Neo4jClient) -> None:
        """Create graph schema and indexes.

        Args:
            client: Neo4j client instance.
        """
        logger.info("Creating graph schema and indexes")
        client.create_indexes(cls.INDEXES)
        logger.info("Schema created successfully", index_count=len(cls.INDEXES))


class GraphOperations:
    """High-level graph operations for MDM.

    Provides methods for inserting records, creating matches,
    and querying the graph.

    Attributes:
        client: Neo4j client instance.
    """

    def __init__(self, client: Neo4jClient) -> None:
        """Initialize graph operations.

        Args:
            client: Neo4j client instance.
        """
        self.client = client

    def insert_normalised_records(
        self,
        records: List[NormalisedRecord],
        batch_size: int = 1000,
    ) -> Dict[str, int]:
        """Insert normalised records as Person nodes.

        Args:
            records: List of normalised records.
            batch_size: Records per batch.

        Returns:
            Dict[str, int]: Insert statistics.
        """
        logger.info("Inserting normalised records", count=len(records))

        query = """
        UNWIND $batch AS row
        MERGE (p:Person {record_id: row.record_id})
        SET p.global_entity_id = row.global_entity_id,
            p.source_system = row.source_system,
            p.original_record_id = row.original_record_id,
            p.first_name = row.first_name,
            p.surname = row.surname,
            p.full_name = row.full_name,
            p.title = row.title,
            p.date_of_birth = row.date_of_birth,
            p.postcode = row.postcode,
            p.postcode_area = row.postcode_area,
            p.address_normalised = row.address_normalised,
            p.mobile_phone = row.mobile_phone,
            p.home_phone = row.home_phone,
            p.email = row.email,
            p.email_domain = row.email_domain,
            p.ni_number_masked = row.ni_number_masked,
            p.last_updated = row.last_updated,
            p.data_quality_score = row.data_quality_score,
            p.name_embedding = row.name_embedding,
            p.address_embedding = row.address_embedding,
            p.inserted_at = datetime()
        """

        batch_data = [r.to_dict() for r in records]

        # Add placeholder embeddings (will be updated later)
        for item in batch_data:
            item["name_embedding"] = None
            item["address_embedding"] = None

        stats = self.client.execute_batch(query, batch_data, batch_size)
        logger.info(
            "Inserted normalised records",
            nodes_created=stats["nodes_created"],
            properties_set=stats["properties_set"],
        )
        return stats

    def update_embeddings(
        self,
        record_id: str,
        name_embedding: List[float],
        address_embedding: List[float],
    ) -> None:
        """Update embeddings for a record.

        Args:
            record_id: Record identifier.
            name_embedding: Name embedding vector.
            address_embedding: Address embedding vector.
        """
        query = """
        MATCH (p:Person {record_id: $record_id})
        SET p.name_embedding = $name_embedding,
            p.address_embedding = $address_embedding
        """
        self.client.execute_write(
            query,
            {
                "record_id": record_id,
                "name_embedding": name_embedding,
                "address_embedding": address_embedding,
            },
        )

    def batch_update_embeddings(
        self,
        embeddings: List[Dict[str, Any]],
        batch_size: int = 500,
    ) -> Dict[str, int]:
        """Batch update embeddings for multiple records.

        Args:
            embeddings: List of dicts with record_id, name_embedding, address_embedding.
            batch_size: Records per batch.

        Returns:
            Dict[str, int]: Update statistics.
        """
        query = """
        UNWIND $batch AS row
        MATCH (p:Person {record_id: row.record_id})
        SET p.name_embedding = row.name_embedding,
            p.address_embedding = row.address_embedding
        """
        return self.client.execute_batch(query, embeddings, batch_size)

    def create_match_relationship(
        self,
        match_result: MatchResult,
    ) -> None:
        """Create a MATCHED_TO relationship between two records.

        Args:
            match_result: Match result with scores and decision.
        """
        query = """
        MATCH (p1:Person {record_id: $record_id_1})
        MATCH (p2:Person {record_id: $record_id_2})
        MERGE (p1)-[m:MATCHED_TO]-(p2)
        SET m.overall_score = $overall_score,
            m.name_score = $name_score,
            m.address_score = $address_score,
            m.postcode_match = $postcode_match,
            m.dob_match = $dob_match,
            m.phone_score = $phone_score,
            m.email_score = $email_score,
            m.embedding_similarity = $embedding_similarity,
            m.match_method = $match_method,
            m.decision = $decision,
            m.confidence = $confidence,
            m.created_at = datetime()
        """
        self.client.execute_write(query, match_result.to_dict())

    def batch_create_matches(
        self,
        match_results: List[MatchResult],
        batch_size: int = 500,
    ) -> Dict[str, int]:
        """Batch create match relationships.

        Args:
            match_results: List of match results.
            batch_size: Matches per batch.

        Returns:
            Dict[str, int]: Creation statistics.
        """
        logger.info("Creating match relationships", count=len(match_results))

        query = """
        UNWIND $batch AS row
        MATCH (p1:Person {record_id: row.record_id_1})
        MATCH (p2:Person {record_id: row.record_id_2})
        MERGE (p1)-[m:MATCHED_TO]-(p2)
        SET m.overall_score = row.overall_score,
            m.name_score = row.name_score,
            m.address_score = row.address_score,
            m.match_method = row.match_method,
            m.decision = row.decision,
            m.confidence = row.confidence,
            m.created_at = datetime()
        """

        batch_data = [r.to_dict() for r in match_results]
        stats = self.client.execute_batch(query, batch_data, batch_size)
        logger.info(
            "Created match relationships",
            relationships_created=stats["relationships_created"],
        )
        return stats

    def create_cluster(
        self,
        cluster: EntityCluster,
    ) -> None:
        """Create a cluster and link records to it.

        Args:
            cluster: Entity cluster definition.
        """
        # Create cluster node
        create_query = """
        MERGE (c:Cluster {cluster_id: $cluster_id})
        SET c.confidence = $confidence,
            c.record_count = $record_count,
            c.created_at = datetime()
        """
        self.client.execute_write(
            create_query,
            {
                "cluster_id": cluster.cluster_id,
                "confidence": cluster.confidence,
                "record_count": len(cluster.record_ids),
            },
        )

        # Link records to cluster
        link_query = """
        MATCH (c:Cluster {cluster_id: $cluster_id})
        MATCH (p:Person {record_id: $record_id})
        MERGE (p)-[:BELONGS_TO_CLUSTER]->(c)
        """
        for record_id in cluster.record_ids:
            self.client.execute_write(
                link_query,
                {"cluster_id": cluster.cluster_id, "record_id": record_id},
            )

    def create_golden_record(
        self,
        golden_record: GoldenRecord,
    ) -> None:
        """Create a golden record node.

        Args:
            golden_record: Golden record data.
        """
        query = """
        MERGE (g:GoldenRecord {golden_id: $golden_id})
        SET g.cluster_id = $cluster_id,
            g.legal_forename = $legal_forename,
            g.legal_middle_name = $legal_middle_name,
            g.legal_surname = $legal_surname,
            g.title = $title,
            g.date_of_birth = $date_of_birth,
            g.ni_number_masked = $ni_number_masked,
            g.primary_address = $primary_address,
            g.primary_postcode = $primary_postcode,
            g.primary_mobile = $primary_mobile,
            g.primary_home_phone = $primary_home_phone,
            g.primary_email = $primary_email,
            g.confidence_score = $confidence_score,
            g.created_at = datetime(),
            g.updated_at = datetime()
        
        WITH g
        MATCH (c:Cluster {cluster_id: $cluster_id})
        MERGE (c)-[:HAS_GOLDEN_RECORD]->(g)
        """
        self.client.execute_write(query, golden_record.to_dict())

        # Link source records to golden record
        for record_id in golden_record.source_record_ids:
            link_query = """
            MATCH (g:GoldenRecord {golden_id: $golden_id})
            MATCH (p:Person {record_id: $record_id})
            MERGE (p)-[:RESOLVED_TO]->(g)
            """
            self.client.execute_write(
                link_query,
                {"golden_id": golden_record.golden_id, "record_id": record_id},
            )

    def get_candidate_pairs_by_blocking_key(
        self,
        blocking_key: str,
        blocking_value: str,
    ) -> List[Dict[str, Any]]:
        """Get candidate pairs within a blocking group.

        Args:
            blocking_key: Name of the blocking key property.
            blocking_value: Value to match.

        Returns:
            List[Dict]: Pairs of record IDs to compare.
        """
        query = f"""
        MATCH (p1:Person)
        WHERE p1.{blocking_key} = $value
        MATCH (p2:Person)
        WHERE p2.{blocking_key} = $value
        AND p1.record_id < p2.record_id
        AND NOT (p1)-[:MATCHED_TO]-(p2)
        RETURN p1.record_id AS record_id_1, p2.record_id AS record_id_2
        LIMIT 10000
        """
        return self.client.execute_query(query, {"value": blocking_value})

    def get_records_by_postcode_dob(
        self,
        postcode: str,
        dob_year: int,
    ) -> List[Dict[str, Any]]:
        """Get records matching postcode and DOB year.

        Args:
            postcode: Normalised postcode.
            dob_year: Year of birth.

        Returns:
            List[Dict]: Matching records.
        """
        query = """
        MATCH (p:Person)
        WHERE p.postcode = $postcode
        AND p.date_of_birth STARTS WITH $dob_prefix
        RETURN p.record_id AS record_id,
               p.first_name AS first_name,
               p.surname AS surname,
               p.postcode AS postcode,
               p.date_of_birth AS date_of_birth,
               p.global_entity_id AS global_entity_id
        """
        return self.client.execute_query(
            query,
            {"postcode": postcode, "dob_prefix": str(dob_year)},
        )

    def get_connected_components(self) -> List[List[str]]:
        """Find connected components in match graph.

        Uses graph traversal to find clusters of matched records.

        Returns:
            List[List[str]]: List of clusters (lists of record IDs).
        """
        # First, get all matched pairs
        query = """
        MATCH (p1:Person)-[m:MATCHED_TO]-(p2:Person)
        WHERE m.decision = 'MATCH'
        RETURN DISTINCT p1.record_id AS id1, p2.record_id AS id2
        """
        pairs = self.client.execute_query(query)

        # Build adjacency list
        adjacency: Dict[str, set] = {}
        for pair in pairs:
            id1, id2 = pair["id1"], pair["id2"]
            if id1 not in adjacency:
                adjacency[id1] = set()
            if id2 not in adjacency:
                adjacency[id2] = set()
            adjacency[id1].add(id2)
            adjacency[id2].add(id1)

        # Find connected components using BFS
        visited: set = set()
        components: List[List[str]] = []

        for node in adjacency:
            if node in visited:
                continue

            component = []
            queue = [node]
            while queue:
                current = queue.pop(0)
                if current in visited:
                    continue
                visited.add(current)
                component.append(current)
                queue.extend(adjacency[current] - visited)

            components.append(sorted(component))

        return components

    def get_cluster_ground_truth(
        self,
        cluster_record_ids: List[str],
    ) -> set:
        """Get ground truth entity IDs for a cluster.

        Args:
            cluster_record_ids: Record IDs in the cluster.

        Returns:
            set: Unique ground truth entity IDs.
        """
        query = """
        UNWIND $record_ids AS rid
        MATCH (p:Person {record_id: rid})
        RETURN DISTINCT p.global_entity_id AS entity_id
        """
        results = self.client.execute_query(query, {"record_ids": cluster_record_ids})
        return {r["entity_id"] for r in results if r["entity_id"]}

    def get_all_records(
        self,
        source_system: Optional[SourceSystem] = None,
        limit: int = 10000,
    ) -> List[Dict[str, Any]]:
        """Get all person records.

        Args:
            source_system: Optional filter by source system.
            limit: Maximum records to return.

        Returns:
            List[Dict]: Person records.
        """
        if source_system:
            query = """
            MATCH (p:Person)
            WHERE p.source_system = $source_system
            RETURN p
            LIMIT $limit
            """
            return self.client.execute_query(
                query,
                {"source_system": source_system.value, "limit": limit},
            )
        else:
            query = """
            MATCH (p:Person)
            RETURN p
            LIMIT $limit
            """
            return self.client.execute_query(query, {"limit": limit})

    def get_statistics(self) -> Dict[str, Any]:
        """Get MDM-specific statistics.

        Returns:
            Dict: Statistics about the MDM graph.
        """
        stats = {}

        # Record counts by source
        source_query = """
        MATCH (p:Person)
        RETURN p.source_system AS source, count(*) AS count
        """
        source_results = self.client.execute_query(source_query)
        stats["records_by_source"] = {r["source"]: r["count"] for r in source_results}

        # Match counts
        match_query = """
        MATCH ()-[m:MATCHED_TO]->()
        RETURN m.decision AS decision, count(*) AS count
        """
        match_results = self.client.execute_query(match_query)
        stats["matches_by_decision"] = {r["decision"]: r["count"] for r in match_results}

        # Cluster count
        cluster_query = "MATCH (c:Cluster) RETURN count(c) AS count"
        cluster_result = self.client.execute_query(cluster_query)
        stats["cluster_count"] = cluster_result[0]["count"] if cluster_result else 0

        # Golden record count
        golden_query = "MATCH (g:GoldenRecord) RETURN count(g) AS count"
        golden_result = self.client.execute_query(golden_query)
        stats["golden_record_count"] = golden_result[0]["count"] if golden_result else 0

        return stats
