"""Main MDM pipeline orchestrator.

This module provides the main pipeline class that orchestrates all
stages of the MDM process from data ingestion to golden record creation.

Classes:
    MDMPipeline: Main pipeline orchestrator.

Example:
    >>> pipeline = MDMPipeline.from_settings()
    >>> pipeline.run()
"""

import time
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from uk_insurance_mdm.config.logging_config import PipelineLogger, get_logger, setup_logging
from uk_insurance_mdm.config.settings import get_settings
from uk_insurance_mdm.graph import GraphOperations, GraphSchema, Neo4jClient
from uk_insurance_mdm.matching import (
    EmbeddingGenerator,
    HybridMatcher,
    SimilarityScorer,
)
from uk_insurance_mdm.models import (
    EntityCluster,
    GoldenRecord,
    MatchDecisionType,
    MatchResult,
    NormalisedRecord,
    SourceSystem,
    SurvivorshipSource,
    ValidationMetrics,
)
from uk_insurance_mdm.utils import (
    expand_nickname,
    extract_postcode_area,
    normalise_name,
    normalise_uk_phone,
    normalise_uk_postcode,
)

logger = get_logger(__name__)


class DataLoader:
    """Load and normalise data from source CSV files."""

    def __init__(self, data_dir: Path) -> None:
        """Initialize the data loader."""
        self.data_dir = data_dir
        self.pl = PipelineLogger("data_loader")

    def load_web_quote(self, filename: str) -> List[NormalisedRecord]:
        """Load and normalise web quote data."""
        self.pl.start(source="web_quote", file=filename)
        start = time.time()

        filepath = self.data_dir / filename
        df = pd.read_csv(filepath)
        records = []

        for _, row in df.iterrows():
            try:
                # Parse date
                dob = None
                if pd.notna(row.get("Date_of_Birth")):
                    try:
                        dob = pd.to_datetime(
                            row["Date_of_Birth"], format="%d/%m/%Y"
                        ).date()
                    except Exception:
                        pass

                record = NormalisedRecord(
                    record_id=f"WQ_{row['Quote_Ref']}",
                    global_entity_id=row["Global_Entity_ID"],
                    source_system=SourceSystem.WEB_QUOTE,
                    original_record_id=row["Quote_Ref"],
                    first_name=normalise_name(str(row.get("First_Name", ""))),
                    first_name_variants=expand_nickname(str(row.get("First_Name", ""))),
                    surname=normalise_name(str(row.get("Surname", ""))),
                    postcode=normalise_uk_postcode(str(row.get("Postcode", ""))),
                    postcode_area=extract_postcode_area(str(row.get("Postcode", ""))),
                    address_normalised=str(row.get("Address_Line", "")),
                    mobile_phone=normalise_uk_phone(str(row.get("Mobile_Number", ""))),
                    email=str(row.get("Email_Personal", "")).lower(),
                    email_domain=str(row.get("Email_Personal", "")).split("@")[-1].lower()
                    if "@" in str(row.get("Email_Personal", ""))
                    else "",
                    date_of_birth=dob,
                )
                records.append(record)
            except Exception as e:
                logger.warning(
                    "Failed to parse web quote record",
                    quote_ref=row.get("Quote_Ref"),
                    error=str(e),
                )

        self.pl.complete(time.time() - start, records_loaded=len(records))
        return records

    def load_pas(self, filename: str) -> List[NormalisedRecord]:
        """Load and normalise PAS data."""
        self.pl.start(source="pas", file=filename)
        start = time.time()

        filepath = self.data_dir / filename
        df = pd.read_csv(filepath)
        records = []

        for _, row in df.iterrows():
            try:
                dob = None
                if pd.notna(row.get("Date_of_Birth")):
                    try:
                        dob = pd.to_datetime(row["Date_of_Birth"]).date()
                    except Exception:
                        pass

                last_updated = None
                if pd.notna(row.get("Last_Updated")):
                    try:
                        last_updated = pd.to_datetime(row["Last_Updated"])
                    except Exception:
                        pass

                record = NormalisedRecord(
                    record_id=f"PAS_{row['Policy_ID']}",
                    global_entity_id=row["Global_Entity_ID"],
                    source_system=SourceSystem.PAS,
                    original_record_id=row["Policy_ID"],
                    first_name=normalise_name(str(row.get("Legal_Forename", ""))),
                    middle_name=normalise_name(str(row.get("Legal_Middle_Name", ""))),
                    surname=normalise_name(str(row.get("Legal_Surname", ""))),
                    full_name=str(row.get("Full_Name", "")),
                    title=str(row.get("Title", "")),
                    postcode=normalise_uk_postcode(str(row.get("Postcode", ""))),
                    postcode_area=extract_postcode_area(str(row.get("Postcode", ""))),
                    address_normalised=str(row.get("Full_UK_Address", "")),
                    mobile_phone=normalise_uk_phone(str(row.get("Mobile_Telephone", ""))),
                    home_phone=normalise_uk_phone(str(row.get("Home_Telephone", ""))),
                    email=str(row.get("Email_Address", "")).lower(),
                    email_domain=str(row.get("Email_Address", "")).split("@")[-1].lower()
                    if "@" in str(row.get("Email_Address", ""))
                    else "",
                    ni_number_masked=str(row.get("NINo_Masked", "")),
                    date_of_birth=dob,
                    last_updated=last_updated,
                )
                records.append(record)
            except Exception as e:
                logger.warning(
                    "Failed to parse PAS record",
                    policy_id=row.get("Policy_ID"),
                    error=str(e),
                )

        self.pl.complete(time.time() - start, records_loaded=len(records))
        return records

    def load_claims(self, filename: str) -> List[NormalisedRecord]:
        """Load and normalise claims data."""
        self.pl.start(source="claims", file=filename)
        start = time.time()

        filepath = self.data_dir / filename
        df = pd.read_csv(filepath)
        records = []

        for _, row in df.iterrows():
            try:
                claim_date = None
                if pd.notna(row.get("Claim_Date")):
                    try:
                        claim_date = pd.to_datetime(
                            row["Claim_Date"], format="%d-%m-%Y"
                        ).date()
                    except Exception:
                        pass

                record = NormalisedRecord(
                    record_id=f"CLM_{row['Claim_Ref']}",
                    global_entity_id=row["Global_Entity_ID"],
                    source_system=SourceSystem.CLAIMS,
                    original_record_id=row["Claim_Ref"],
                    first_name=normalise_name(str(row.get("Claimant_First_Name", ""))),
                    surname=normalise_name(str(row.get("Claimant_Surname", ""))),
                    full_name=str(row.get("Involved_Party_Name", "")),
                    postcode=normalise_uk_postcode(str(row.get("Postcode", ""))),
                    postcode_area=extract_postcode_area(str(row.get("Postcode", ""))),
                    address_normalised=str(row.get("Address_at_Incident", "")),
                    mobile_phone=normalise_uk_phone(str(row.get("Contact_Number", ""))),
                    home_phone=normalise_uk_phone(str(row.get("Alternative_Contact", ""))),
                    email=str(row.get("Email", "")).lower() if pd.notna(row.get("Email")) else "",
                    date_of_birth=claim_date,  # Using claim_date as proxy
                )
                records.append(record)
            except Exception as e:
                logger.warning(
                    "Failed to parse claims record",
                    claim_ref=row.get("Claim_Ref"),
                    error=str(e),
                )

        self.pl.complete(time.time() - start, records_loaded=len(records))
        return records

    def load_broker(self, filename: str) -> List[NormalisedRecord]:
        """Load and normalise broker data."""
        self.pl.start(source="broker", file=filename)
        start = time.time()

        filepath = self.data_dir / filename
        df = pd.read_csv(filepath)
        records = []

        for _, row in df.iterrows():
            try:
                dob = None
                if pd.notna(row.get("Date_of_Birth")):
                    try:
                        dob = pd.to_datetime(
                            row["Date_of_Birth"], format="%d/%m/%Y"
                        ).date()
                    except Exception:
                        pass

                last_updated = None
                if pd.notna(row.get("Data_Last_Updated")):
                    try:
                        last_updated = pd.to_datetime(row["Data_Last_Updated"])
                    except Exception:
                        pass

                record = NormalisedRecord(
                    record_id=f"BRK_{row['Broker_Client_ID']}",
                    global_entity_id=row["Global_Entity_ID"],
                    source_system=SourceSystem.BROKER,
                    original_record_id=row["Broker_Client_ID"],
                    first_name=normalise_name(str(row.get("Client_First_Name", ""))),
                    surname=normalise_name(str(row.get("Client_Last_Name", ""))),
                    full_name=str(row.get("Client_Full_Name", "")),
                    title=str(row.get("Client_Title", "")),
                    postcode=normalise_uk_postcode(str(row.get("Client_Postcode", ""))),
                    postcode_area=extract_postcode_area(str(row.get("Client_Postcode", ""))),
                    address_normalised=str(row.get("Client_Address", "")),
                    mobile_phone=normalise_uk_phone(str(row.get("Mobile_Phone", ""))),
                    home_phone=normalise_uk_phone(str(row.get("Home_Phone", ""))),
                    email=str(row.get("Personal_Email", "")).lower()
                    if pd.notna(row.get("Personal_Email"))
                    else str(row.get("Work_Email", "")).lower(),
                    date_of_birth=dob,
                    last_updated=last_updated,
                )
                records.append(record)
            except Exception as e:
                logger.warning(
                    "Failed to parse broker record",
                    client_id=row.get("Broker_Client_ID"),
                    error=str(e),
                )

        self.pl.complete(time.time() - start, records_loaded=len(records))
        return records


class BlockingStrategy:
    """Generate blocking keys to reduce comparison space."""

    def __init__(self) -> None:
        """Initialize blocking strategy."""
        self.pl = PipelineLogger("blocking")

    def generate_blocks(
        self,
        records: List[NormalisedRecord],
    ) -> Dict[str, List[str]]:
        """Generate blocking groups from records.

        Args:
            records: List of normalised records.

        Returns:
            Dict mapping blocking keys to lists of record IDs.
        """
        self.pl.start(total_records=len(records))
        start = time.time()

        blocks: Dict[str, List[str]] = defaultdict(list)

        for record in records:
            # Block 1: Postcode + DOB year
            if record.date_of_birth:
                key = f"pc_dob_{record.postcode}_{record.date_of_birth.year}"
                blocks[key].append(record.record_id)

            # Block 2: Surname prefix + DOB
            if record.surname and record.date_of_birth:
                key = f"sn_dob_{record.surname[:3].upper()}_{record.date_of_birth}"
                blocks[key].append(record.record_id)

            # Block 3: Phone suffix
            if record.mobile_phone and len(record.mobile_phone) >= 6:
                key = f"ph_{record.mobile_phone[-6:]}"
                blocks[key].append(record.record_id)

            # Block 4: Email username
            if record.email and "@" in record.email:
                user = record.email.split("@")[0]
                if len(user) >= 3:
                    key = f"em_{user[:10]}"
                    blocks[key].append(record.record_id)

        # Filter blocks with more than 1 record
        blocks = {k: v for k, v in blocks.items() if len(v) > 1}

        self.pl.complete(
            time.time() - start,
            total_blocks=len(blocks),
            avg_block_size=sum(len(v) for v in blocks.values()) / len(blocks) if blocks else 0,
        )

        return blocks

    def generate_candidate_pairs(
        self,
        blocks: Dict[str, List[str]],
        max_pairs_per_block: int = 1000,
    ) -> set:
        """Generate candidate pairs from blocking groups.

        Args:
            blocks: Blocking groups.
            max_pairs_per_block: Maximum pairs to generate per block.

        Returns:
            Set of (record_id_1, record_id_2) tuples.
        """
        pairs = set()

        for block_key, record_ids in blocks.items():
            # Skip very large blocks
            if len(record_ids) > 100:
                continue

            for i, id1 in enumerate(record_ids):
                for id2 in record_ids[i + 1 :]:
                    if len(pairs) < max_pairs_per_block:
                        pairs.add((min(id1, id2), max(id1, id2)))

        return pairs


class MDMPipeline:
    """Main MDM pipeline orchestrator.

    Coordinates all stages of the MDM process:
    1. Data loading and normalisation
    2. Embedding generation
    3. Blocking and candidate pair generation
    4. Entity matching
    5. Clustering
    6. Golden record creation
    7. Validation

    Example:
        >>> pipeline = MDMPipeline.from_settings()
        >>> with pipeline:
        ...     pipeline.run()
    """

    def __init__(
        self,
        neo4j_client: Neo4jClient,
        embedding_generator: EmbeddingGenerator,
        data_loader: DataLoader,
        settings: Any,
    ) -> None:
        """Initialize the MDM pipeline."""
        self.neo4j_client = neo4j_client
        self.embedding_generator = embedding_generator
        self.data_loader = data_loader
        self.settings = settings
        self.graph_ops: Optional[GraphOperations] = None
        self.matcher = HybridMatcher()
        self.blocking = BlockingStrategy()
        self.pl = PipelineLogger("mdm_pipeline")

        # Store records and embeddings
        self.records: Dict[str, NormalisedRecord] = {}
        self.name_embeddings: Dict[str, np.ndarray] = {}
        self.address_embeddings: Dict[str, np.ndarray] = {}

    @classmethod
    def from_settings(cls) -> "MDMPipeline":
        """Create pipeline from application settings."""
        settings = get_settings()

        neo4j_client = Neo4jClient(
            uri=settings.neo4j.uri,
            username=settings.neo4j.username,
            password=settings.neo4j.password,
            database=settings.neo4j.database,
        )

        embedding_generator = EmbeddingGenerator(
            model_name=settings.model.embedding_model,
            device=settings.model.device,
        )

        data_loader = DataLoader(settings.data.data_dir)

        return cls(
            neo4j_client=neo4j_client,
            embedding_generator=embedding_generator,
            data_loader=data_loader,
            settings=settings,
        )

    def __enter__(self) -> "MDMPipeline":
        """Context manager entry."""
        self.neo4j_client.connect()
        self.graph_ops = GraphOperations(self.neo4j_client)
        self.embedding_generator.load_model()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit."""
        self.neo4j_client.close()

    def load_all_data(self) -> None:
        """Load data from all source systems."""
        self.pl.start()
        start = time.time()

        # Load from each source
        settings = self.settings

        web_quote_records = self.data_loader.load_web_quote(settings.data.web_quote_file)
        pas_records = self.data_loader.load_pas(settings.data.pas_file)
        claims_records = self.data_loader.load_claims(settings.data.claims_file)
        broker_records = self.data_loader.load_broker(settings.data.broker_file)

        # Store all records
        for record in web_quote_records + pas_records + claims_records + broker_records:
            self.records[record.record_id] = record

        self.pl.complete(
            time.time() - start,
            total_records=len(self.records),
            web_quote=len(web_quote_records),
            pas=len(pas_records),
            claims=len(claims_records),
            broker=len(broker_records),
        )

    def generate_embeddings(self) -> None:
        """Generate embeddings for all records."""
        self.pl.start()
        start = time.time()

        records_list = list(self.records.values())

        # Generate embeddings in batches
        name_emb, addr_emb = self.embedding_generator.generate_record_embeddings(
            records_list,
            batch_size=self.settings.model.embedding_batch_size,
        )

        # Store embeddings
        for i, record in enumerate(records_list):
            self.name_embeddings[record.record_id] = name_emb[i]
            self.address_embeddings[record.record_id] = addr_emb[i]

        self.pl.complete(
            time.time() - start,
            embeddings_generated=len(self.name_embeddings),
        )

    def run_matching(self) -> List[MatchResult]:
        """Run the matching process."""
        self.pl.start()
        start = time.time()

        # Generate blocking groups
        blocks = self.blocking.generate_blocks(list(self.records.values()))

        # Generate candidate pairs
        candidate_pairs = self.blocking.generate_candidate_pairs(blocks)

        logger.info(
            "Generated candidate pairs",
            total_pairs=len(candidate_pairs),
        )

        # Match candidates
        match_results = []

        for id1, id2 in tqdm(candidate_pairs, desc="Matching pairs"):
            record1 = self.records.get(id1)
            record2 = self.records.get(id2)

            if not record1 or not record2:
                continue

            result = self.matcher.match(
                record1,
                record2,
                self.name_embeddings.get(id1),
                self.name_embeddings.get(id2),
                self.address_embeddings.get(id1),
                self.address_embeddings.get(id2),
            )

            if result.decision != MatchDecisionType.NO_MATCH:
                match_results.append(result)

        self.pl.complete(
            time.time() - start,
            candidate_pairs=len(candidate_pairs),
            matches_found=len([r for r in match_results if r.decision == MatchDecisionType.MATCH]),
            review_queue=len([r for r in match_results if r.decision == MatchDecisionType.REVIEW]),
        )

        return match_results

    def create_clusters(
        self,
        match_results: List[MatchResult],
    ) -> List[EntityCluster]:
        """Create entity clusters from match results."""
        self.pl.start()
        start = time.time()

        # Build adjacency list from MATCH decisions only
        adjacency: Dict[str, set] = defaultdict(set)

        for result in match_results:
            if result.decision == MatchDecisionType.MATCH:
                adjacency[result.record_id_1].add(result.record_id_2)
                adjacency[result.record_id_2].add(result.record_id_1)

        # Find connected components
        visited = set()
        clusters = []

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

            # Create cluster
            cluster = EntityCluster(
                cluster_id=str(uuid.uuid4()),
                record_ids=sorted(component),
                source_systems=list({
                    self.records[rid].source_system
                    for rid in component
                    if rid in self.records
                }),
                ground_truth_ids={
                    self.records[rid].global_entity_id
                    for rid in component
                    if rid in self.records
                },
            )
            clusters.append(cluster)

        # Add singleton clusters for unmatched records
        matched_ids = set(adjacency.keys())
        for record_id in self.records:
            if record_id not in matched_ids:
                cluster = EntityCluster(
                    cluster_id=str(uuid.uuid4()),
                    record_ids=[record_id],
                    source_systems=[self.records[record_id].source_system],
                    ground_truth_ids={self.records[record_id].global_entity_id},
                )
                clusters.append(cluster)

        self.pl.complete(
            time.time() - start,
            total_clusters=len(clusters),
            multi_record_clusters=len([c for c in clusters if len(c.record_ids) > 1]),
        )

        return clusters

    def create_golden_records(
        self,
        clusters: List[EntityCluster],
    ) -> List[GoldenRecord]:
        """Create golden records from clusters using survivorship rules."""
        self.pl.start()
        start = time.time()

        golden_records = []

        for cluster in clusters:
            # Get all records in cluster
            cluster_records = [
                self.records[rid] for rid in cluster.record_ids if rid in self.records
            ]

            if not cluster_records:
                continue

            # Find PAS record (authoritative for identity)
            pas_record = next(
                (r for r in cluster_records if r.source_system == SourceSystem.PAS),
                None,
            )

            # Base record for identity
            base = pas_record or cluster_records[0]

            # Find most recent phone
            records_with_phone = [r for r in cluster_records if r.home_phone or r.mobile_phone]
            records_with_phone.sort(
                key=lambda r: r.last_updated or datetime.min,
                reverse=True,
            )

            most_recent_phone = records_with_phone[0] if records_with_phone else base

            golden = GoldenRecord(
                golden_id=str(uuid.uuid4()),
                cluster_id=cluster.cluster_id,
                source_record_ids=cluster.record_ids,
                legal_forename=base.first_name,
                legal_middle_name=base.middle_name,
                legal_surname=base.surname,
                title=base.title,
                date_of_birth=base.date_of_birth,
                ni_number_masked=base.ni_number_masked,
                primary_address=base.address_normalised,
                primary_postcode=base.postcode,
                primary_mobile=most_recent_phone.mobile_phone,
                primary_home_phone=most_recent_phone.home_phone,
                primary_email=base.email,
                all_emails=list({r.email for r in cluster_records if r.email}),
                all_phones=list({
                    p for r in cluster_records
                    for p in [r.mobile_phone, r.home_phone] if p
                }),
                confidence_score=cluster.confidence,
                ground_truth_id=list(cluster.ground_truth_ids)[0]
                if len(cluster.ground_truth_ids) == 1
                else None,
            )

            # Add survivorship log
            if pas_record:
                golden.add_survivorship_decision(
                    "identity", SurvivorshipSource.PAS, base.full_name, "PAS is authoritative"
                )
            if most_recent_phone != base:
                golden.add_survivorship_decision(
                    "home_phone",
                    SurvivorshipSource.MOST_RECENT,
                    most_recent_phone.home_phone,
                    "Using most recently updated phone",
                )

            golden_records.append(golden)

        self.pl.complete(
            time.time() - start,
            golden_records_created=len(golden_records),
        )

        return golden_records

    def validate_results(
        self,
        clusters: List[EntityCluster],
    ) -> ValidationMetrics:
        """Validate clustering results against ground truth."""
        self.pl.start()
        start = time.time()

        metrics = ValidationMetrics(
            total_clusters=len(clusters),
            pure_clusters=len([c for c in clusters if c.is_pure]),
            total_records=len(self.records),
        )

        # Calculate true positives and false positives
        for cluster in clusters:
            if len(cluster.ground_truth_ids) == 1:
                # Pure cluster - all pairs are true positives
                n = len(cluster.record_ids)
                metrics.true_positives += n * (n - 1) // 2
            else:
                # Impure cluster - some pairs are false positives
                # This is a simplification
                metrics.false_positives += len(cluster.record_ids) - 1

        # Count matched and unmatched
        metrics.matched_records = sum(
            len(c.record_ids) for c in clusters if len(c.record_ids) > 1
        )
        metrics.unmatched_records = len(self.records) - metrics.matched_records

        self.pl.complete(
            time.time() - start,
            precision=metrics.precision,
            recall=metrics.recall,
            f1_score=metrics.f1_score,
            cluster_purity=metrics.cluster_purity,
        )

        return metrics

    def run(self) -> Dict[str, Any]:
        """Run the complete MDM pipeline.

        Returns:
            Dict with pipeline results and metrics.
        """
        self.pl.start()
        pipeline_start = time.time()

        # Step 1: Load data
        self.load_all_data()

        # Step 2: Generate embeddings
        self.generate_embeddings()

        # Step 3: Run matching
        match_results = self.run_matching()

        # Step 4: Create clusters
        clusters = self.create_clusters(match_results)

        # Step 5: Create golden records
        golden_records = self.create_golden_records(clusters)

        # Step 6: Validate results
        metrics = self.validate_results(clusters)

        # Step 7: Store in Neo4j (if connected)
        if self.graph_ops and self.neo4j_client.is_connected:
            logger.info("Storing results in Neo4j")
            GraphSchema.create_schema(self.neo4j_client)
            self.graph_ops.insert_normalised_records(list(self.records.values()))
            self.graph_ops.batch_create_matches(match_results)

        self.pl.complete(time.time() - pipeline_start)

        return {
            "total_records": len(self.records),
            "total_clusters": len(clusters),
            "golden_records": len(golden_records),
            "matches_found": len([r for r in match_results if r.decision == MatchDecisionType.MATCH]),
            "metrics": metrics.to_dict(),
            "duration_seconds": time.time() - pipeline_start,
        }
