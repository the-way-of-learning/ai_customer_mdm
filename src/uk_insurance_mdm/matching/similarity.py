"""Similarity scoring for entity matching.

This module provides functions for calculating similarity scores
between records using multiple matching strategies.

Classes:
    SimilarityScorer: Calculate weighted similarity scores.
    DeterministicMatcher: Apply deterministic matching rules.
    ProbabilisticMatcher: Apply probabilistic matching with embeddings.
    HybridMatcher: Combine deterministic and probabilistic approaches.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from uk_insurance_mdm.config.logging_config import get_logger
from uk_insurance_mdm.models import (
    MatchDecisionType,
    MatchMethod,
    MatchResult,
    NormalisedRecord,
)
from uk_insurance_mdm.utils import (
    calculate_full_name_similarity,
    ni_numbers_match,
    normalise_uk_phone,
    phone_similarity,
    postcodes_match,
)

logger = get_logger(__name__)


@dataclass
class ScoringWeights:
    """Weights for similarity scoring components."""

    name_similarity: float = 0.25
    address_similarity: float = 0.20
    postcode_match: float = 0.15
    dob_match: float = 0.15
    phone_similarity: float = 0.10
    email_similarity: float = 0.10
    ni_number_match: float = 0.05

    def validate(self) -> bool:
        """Validate that weights sum to 1.0."""
        total = (
            self.name_similarity
            + self.address_similarity
            + self.postcode_match
            + self.dob_match
            + self.phone_similarity
            + self.email_similarity
            + self.ni_number_match
        )
        return 0.99 <= total <= 1.01

    @classmethod
    def from_settings(cls) -> "ScoringWeights":
        """Create weights from application settings."""
        from uk_insurance_mdm.config.settings import get_settings

        settings = get_settings()
        return cls(
            name_similarity=settings.matching.weight_name_similarity,
            address_similarity=settings.matching.weight_address_similarity,
            postcode_match=settings.matching.weight_postcode_match,
            dob_match=settings.matching.weight_dob_match,
            phone_similarity=settings.matching.weight_phone_similarity,
            email_similarity=settings.matching.weight_email_similarity,
            ni_number_match=settings.matching.weight_ni_number_match,
        )


class SimilarityScorer:
    """Calculate weighted similarity scores between records."""

    def __init__(
        self,
        weights: Optional[ScoringWeights] = None,
        match_threshold: float = 0.85,
        review_threshold: float = 0.70,
    ) -> None:
        """Initialize the similarity scorer."""
        self.weights = weights or ScoringWeights()
        self.match_threshold = match_threshold
        self.review_threshold = review_threshold

    @classmethod
    def from_settings(cls) -> "SimilarityScorer":
        """Create scorer from application settings."""
        from uk_insurance_mdm.config.settings import get_settings

        settings = get_settings()
        return cls(
            weights=ScoringWeights.from_settings(),
            match_threshold=settings.matching.match_threshold,
            review_threshold=settings.matching.review_threshold,
        )

    def calculate_name_score(
        self,
        record1: NormalisedRecord,
        record2: NormalisedRecord,
    ) -> float:
        """Calculate name similarity score."""
        return calculate_full_name_similarity(
            record1.first_name,
            record1.surname,
            record2.first_name,
            record2.surname,
            expand_nicknames=True,
        )

    def calculate_address_score(
        self,
        record1: NormalisedRecord,
        record2: NormalisedRecord,
        embedding_similarity: Optional[float] = None,
    ) -> float:
        """Calculate address similarity score."""
        if embedding_similarity is not None:
            return embedding_similarity

        addr1 = record1.address_normalised.lower()
        addr2 = record2.address_normalised.lower()

        if not addr1 or not addr2:
            return 0.0

        if addr1 == addr2:
            return 1.0

        tokens1 = set(addr1.split())
        tokens2 = set(addr2.split())
        overlap = len(tokens1 & tokens2)
        total = len(tokens1 | tokens2)

        return overlap / total if total > 0 else 0.0

    def calculate_postcode_score(
        self,
        record1: NormalisedRecord,
        record2: NormalisedRecord,
    ) -> Tuple[bool, float]:
        """Calculate postcode match score."""
        if postcodes_match(record1.postcode, record2.postcode):
            return True, 1.0

        if record1.postcode_area and record2.postcode_area:
            if record1.postcode_area == record2.postcode_area:
                return False, 0.5

        return False, 0.0

    def calculate_dob_score(
        self,
        record1: NormalisedRecord,
        record2: NormalisedRecord,
    ) -> Tuple[bool, float]:
        """Calculate date of birth match score."""
        dob1 = record1.date_of_birth
        dob2 = record2.date_of_birth

        if not dob1 or not dob2:
            return False, 0.0

        if dob1 == dob2:
            return True, 1.0

        if dob1.year == dob2.year:
            return False, 0.5

        return False, 0.0

    def calculate_phone_score(
        self,
        record1: NormalisedRecord,
        record2: NormalisedRecord,
    ) -> float:
        """Calculate phone number similarity score."""
        scores = []

        if record1.mobile_phone and record2.mobile_phone:
            scores.append(phone_similarity(record1.mobile_phone, record2.mobile_phone))

        if record1.home_phone and record2.home_phone:
            scores.append(phone_similarity(record1.home_phone, record2.home_phone))

        if record1.mobile_phone and record2.home_phone:
            scores.append(
                phone_similarity(record1.mobile_phone, record2.home_phone) * 0.8
            )
        if record1.home_phone and record2.mobile_phone:
            scores.append(
                phone_similarity(record1.home_phone, record2.mobile_phone) * 0.8
            )

        return max(scores) if scores else 0.0

    def calculate_email_score(
        self,
        record1: NormalisedRecord,
        record2: NormalisedRecord,
    ) -> float:
        """Calculate email similarity score."""
        email1 = record1.email.lower() if record1.email else ""
        email2 = record2.email.lower() if record2.email else ""

        if not email1 or not email2:
            return 0.0

        if email1 == email2:
            return 1.0

        user1 = email1.split("@")[0] if "@" in email1 else email1
        user2 = email2.split("@")[0] if "@" in email2 else email2

        if user1 == user2:
            return 0.8

        if record1.email_domain and record2.email_domain:
            if record1.email_domain == record2.email_domain:
                return 0.3

        return 0.0

    def calculate_ni_score(
        self,
        record1: NormalisedRecord,
        record2: NormalisedRecord,
    ) -> Tuple[bool, float]:
        """Calculate NI number match score."""
        ni1 = record1.ni_number_masked
        ni2 = record2.ni_number_masked

        if not ni1 or not ni2:
            return False, 0.0

        if ni_numbers_match(ni1, ni2):
            return True, 1.0

        return False, 0.0

    def score_pair(
        self,
        record1: NormalisedRecord,
        record2: NormalisedRecord,
        name_embedding_similarity: Optional[float] = None,
        address_embedding_similarity: Optional[float] = None,
    ) -> MatchResult:
        """Calculate overall similarity score for a record pair."""
        name_score = self.calculate_name_score(record1, record2)
        if name_embedding_similarity is not None:
            name_score = (name_score + name_embedding_similarity) / 2

        address_score = self.calculate_address_score(
            record1, record2, address_embedding_similarity
        )

        postcode_match, postcode_score = self.calculate_postcode_score(record1, record2)
        dob_match, dob_score = self.calculate_dob_score(record1, record2)
        phone_score = self.calculate_phone_score(record1, record2)
        email_score = self.calculate_email_score(record1, record2)
        ni_match, ni_score = self.calculate_ni_score(record1, record2)

        overall_score = (
            name_score * self.weights.name_similarity
            + address_score * self.weights.address_similarity
            + postcode_score * self.weights.postcode_match
            + dob_score * self.weights.dob_match
            + phone_score * self.weights.phone_similarity
            + email_score * self.weights.email_similarity
            + ni_score * self.weights.ni_number_match
        )

        if overall_score >= self.match_threshold:
            decision = MatchDecisionType.MATCH
            confidence = min(1.0, overall_score / self.match_threshold)
        elif overall_score >= self.review_threshold:
            decision = MatchDecisionType.REVIEW
            confidence = (overall_score - self.review_threshold) / (
                self.match_threshold - self.review_threshold
            )
        else:
            decision = MatchDecisionType.NO_MATCH
            confidence = 1.0 - (overall_score / self.review_threshold)

        reasons = []
        if name_score >= 0.9:
            reasons.append("Strong name match")
        if postcode_match:
            reasons.append("Exact postcode match")
        if dob_match:
            reasons.append("Exact DOB match")
        if ni_match:
            reasons.append("NI number match")
        if phone_score >= 0.9:
            reasons.append("Phone number match")
        if email_score >= 0.9:
            reasons.append("Email match")

        emb_sim = 0.0
        if name_embedding_similarity or address_embedding_similarity:
            emb_sim = ((name_embedding_similarity or 0) + (address_embedding_similarity or 0)) / 2

        return MatchResult(
            record_id_1=record1.record_id,
            record_id_2=record2.record_id,
            overall_score=round(overall_score, 4),
            name_score=round(name_score, 4),
            address_score=round(address_score, 4),
            postcode_match=postcode_match,
            dob_match=dob_match,
            phone_score=round(phone_score, 4),
            email_score=round(email_score, 4),
            ni_number_match=ni_match,
            embedding_similarity=round(emb_sim, 4),
            match_method=MatchMethod.HYBRID,
            decision=decision,
            confidence=round(confidence, 4),
            decision_reasons=reasons,
        )


class DeterministicMatcher:
    """Apply deterministic matching rules."""

    def is_deterministic_match(
        self,
        record1: NormalisedRecord,
        record2: NormalisedRecord,
    ) -> Tuple[bool, List[str]]:
        """Check if records are a deterministic match."""
        matching_rules = []

        # Rule 1: Exact postcode + DOB + surname match
        if (
            postcodes_match(record1.postcode, record2.postcode)
            and record1.date_of_birth
            and record2.date_of_birth
            and record1.date_of_birth == record2.date_of_birth
            and record1.surname.lower() == record2.surname.lower()
        ):
            matching_rules.append("postcode_dob_surname")

        # Rule 2: Exact email + DOB match
        if (
            record1.email
            and record2.email
            and record1.email.lower() == record2.email.lower()
            and record1.date_of_birth
            and record2.date_of_birth
            and record1.date_of_birth == record2.date_of_birth
        ):
            matching_rules.append("email_dob")

        # Rule 3: Phone number + strong name match
        phone_match = False
        if record1.mobile_phone and record2.mobile_phone:
            phone_match = normalise_uk_phone(record1.mobile_phone) == normalise_uk_phone(
                record2.mobile_phone
            )
        if not phone_match and record1.home_phone and record2.home_phone:
            phone_match = normalise_uk_phone(record1.home_phone) == normalise_uk_phone(
                record2.home_phone
            )

        if phone_match:
            name_sim = calculate_full_name_similarity(
                record1.first_name,
                record1.surname,
                record2.first_name,
                record2.surname,
            )
            if name_sim >= 0.9:
                matching_rules.append("phone_name")

        # Rule 4: NI number match
        if (
            record1.ni_number_masked
            and record2.ni_number_masked
            and ni_numbers_match(record1.ni_number_masked, record2.ni_number_masked)
        ):
            matching_rules.append("ni_number")

        return len(matching_rules) > 0, matching_rules

    def create_deterministic_result(
        self,
        record1: NormalisedRecord,
        record2: NormalisedRecord,
        matching_rules: List[str],
    ) -> MatchResult:
        """Create a MatchResult for a deterministic match."""
        return MatchResult(
            record_id_1=record1.record_id,
            record_id_2=record2.record_id,
            overall_score=1.0,
            name_score=1.0 if "name" in str(matching_rules) else 0.0,
            address_score=0.0,
            postcode_match="postcode" in str(matching_rules),
            dob_match="dob" in str(matching_rules),
            phone_score=1.0 if "phone" in str(matching_rules) else 0.0,
            email_score=1.0 if "email" in str(matching_rules) else 0.0,
            ni_number_match="ni_number" in matching_rules,
            embedding_similarity=0.0,
            match_method=MatchMethod.DETERMINISTIC,
            decision=MatchDecisionType.MATCH,
            confidence=1.0,
            decision_reasons=[f"Deterministic rule: {r}" for r in matching_rules],
        )


class HybridMatcher:
    """Hybrid matching combining deterministic and probabilistic approaches."""

    def __init__(
        self,
        scorer: Optional[SimilarityScorer] = None,
    ) -> None:
        """Initialize the hybrid matcher."""
        self.deterministic = DeterministicMatcher()
        self.scorer = scorer or SimilarityScorer.from_settings()

    def match(
        self,
        record1: NormalisedRecord,
        record2: NormalisedRecord,
        name_emb1: Optional[np.ndarray] = None,
        name_emb2: Optional[np.ndarray] = None,
        addr_emb1: Optional[np.ndarray] = None,
        addr_emb2: Optional[np.ndarray] = None,
    ) -> MatchResult:
        """Match records using hybrid approach."""
        is_deterministic, rules = self.deterministic.is_deterministic_match(
            record1, record2
        )

        if is_deterministic:
            return self.deterministic.create_deterministic_result(
                record1, record2, rules
            )

        name_emb_sim = None
        addr_emb_sim = None

        if name_emb1 is not None and name_emb2 is not None:
            name_emb_sim = float(np.dot(name_emb1, name_emb2))

        if addr_emb1 is not None and addr_emb2 is not None:
            addr_emb_sim = float(np.dot(addr_emb1, addr_emb2))

        result = self.scorer.score_pair(
            record1,
            record2,
            name_embedding_similarity=name_emb_sim,
            address_embedding_similarity=addr_emb_sim,
        )

        result.match_method = MatchMethod.HYBRID
        return result
