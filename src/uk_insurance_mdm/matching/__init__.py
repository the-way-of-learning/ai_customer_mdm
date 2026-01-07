"""Entity matching for UK Insurance MDM.

This package provides embedding generation, similarity scoring,
and matching strategies for entity resolution.

Modules:
    embeddings: Sentence transformer embedding generation.
    similarity: Similarity scoring and matching strategies.
"""

from uk_insurance_mdm.matching.embeddings import (
    CachedEmbeddingGenerator,
    EmbeddingGenerator,
)
from uk_insurance_mdm.matching.similarity import (
    DeterministicMatcher,
    HybridMatcher,
    ScoringWeights,
    SimilarityScorer,
)

__all__ = [
    "EmbeddingGenerator",
    "CachedEmbeddingGenerator",
    "ScoringWeights",
    "SimilarityScorer",
    "DeterministicMatcher",
    "HybridMatcher",
]
