"""Embedding generation for entity matching.

This module provides embedding generation using sentence-transformers,
running locally on CPU or GPU.

Classes:
    EmbeddingGenerator: Generate embeddings for records.

Example:
    >>> generator = EmbeddingGenerator()
    >>> embeddings = generator.generate_embeddings(["John Smith, M1 1AA"])
"""

import os
from typing import List, Optional, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import ssl
from uk_insurance_mdm.config.logging_config import get_logger
from uk_insurance_mdm.models import NormalisedRecord
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['HF_HUB_DISABLE_SSL_VERIFY'] = '1'

logger = get_logger(__name__)


class EmbeddingGenerator:
    """Generate embeddings for entity matching.

    Uses sentence-transformers to generate dense vector representations
    of record fields for similarity comparison.

    Attributes:
        model_name: Name of the sentence-transformer model.
        device: Device for inference (cpu/cuda/mps).
        model: Loaded sentence-transformer model.
        dimension: Embedding dimension.

    Example:
        >>> generator = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
        >>> embeddings = generator.encode_texts(["John Smith", "Jane Doe"])
        >>> print(embeddings.shape)
        (2, 384)
    """

    # Available models with their dimensions
    AVAILABLE_MODELS = {
        "all-MiniLM-L6-v2": 384,  # Fast, good quality
        "all-mpnet-base-v2": 768,  # Higher quality, slower
        "paraphrase-MiniLM-L6-v2": 384,  # Good for paraphrase detection
        "multi-qa-MiniLM-L6-cos-v1": 384,  # Optimised for Q&A
    }

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        """Initialize the embedding generator.

        Args:
            model_name: Name of the sentence-transformer model.
            device: Device for inference. Auto-detected if None.
            cache_dir: Directory to cache downloaded models.
        """
        self.model_name = model_name
        self._cache_dir = cache_dir or os.path.expanduser("~/.cache/mdm_models")

        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.model: Optional[SentenceTransformer] = None
        self.dimension = self.AVAILABLE_MODELS.get(model_name, 384)

        logger.info(
            "Initializing embedding generator",
            model=model_name,
            device=self.device,
            dimension=self.dimension,
        )

    def load_model(self) -> None:
        """Load the sentence-transformer model.

        Downloads the model if not cached locally.
        """
        if self.model is not None:
            return

        logger.info("Loading embedding model", model=self.model_name)

        try:
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device,
                cache_folder=self._cache_dir,
            )
            logger.info(
                "Model loaded successfully",
                model=self.model_name,
                dimension=self.model.get_sentence_embedding_dimension(),
            )
        except Exception as e:
            logger.error("Failed to load model", model=self.model_name, error=str(e))
            raise

    def encode_texts(
        self,
        texts: List[str],
        batch_size: int = 256,
        show_progress: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode texts to embeddings.

        Args:
            texts: List of text strings to encode.
            batch_size: Batch size for encoding.
            show_progress: Whether to show progress bar.
            normalize: Whether to L2-normalize embeddings.

        Returns:
            np.ndarray: Array of embeddings with shape (len(texts), dimension).

        Example:
            >>> embeddings = generator.encode_texts(["Hello", "World"])
            >>> print(embeddings.shape)
            (2, 384)
        """
        self.load_model()

        if not texts:
            return np.array([])

        logger.debug("Encoding texts", count=len(texts), batch_size=batch_size)

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )

        return embeddings

    def generate_record_embeddings(
        self,
        records: List[NormalisedRecord],
        batch_size: int = 256,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate embeddings for normalised records.

        Creates two sets of embeddings:
        - Name embeddings: Based on full name
        - Composite embeddings: Based on name + address + postcode

        Args:
            records: List of normalised records.
            batch_size: Batch size for encoding.

        Returns:
            Tuple[np.ndarray, np.ndarray]: (name_embeddings, composite_embeddings)

        Example:
            >>> name_emb, comp_emb = generator.generate_record_embeddings(records)
            >>> print(name_emb.shape, comp_emb.shape)
            (100, 384) (100, 384)
        """
        if not records:
            return np.array([]), np.array([])

        # Prepare texts for name embeddings
        name_texts = []
        for record in records:
            name = record.full_name or f"{record.first_name} {record.surname}"
            # Include nickname variants if available
            if record.first_name_variants:
                variants = " ".join(record.first_name_variants[:2])
                name = f"{name} {variants}"
            name_texts.append(name)

        # Prepare texts for composite embeddings
        composite_texts = []
        for record in records:
            parts = [
                record.full_name or f"{record.first_name} {record.surname}",
                record.postcode,
                record.address_normalised,
            ]
            if record.date_of_birth:
                parts.append(record.date_of_birth.isoformat())
            composite_texts.append(" | ".join(filter(None, parts)))

        logger.debug(
            "Generating record embeddings",
            record_count=len(records),
        )

        # Generate embeddings
        name_embeddings = self.encode_texts(name_texts, batch_size)
        composite_embeddings = self.encode_texts(composite_texts, batch_size)

        return name_embeddings, composite_embeddings

    def calculate_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
    ) -> float:
        """Calculate cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector.
            embedding2: Second embedding vector.

        Returns:
            float: Cosine similarity score (0 to 1 for normalized vectors).

        Example:
            >>> sim = generator.calculate_similarity(emb1, emb2)
            >>> print(f"Similarity: {sim:.3f}")
        """
        # For normalized vectors, dot product equals cosine similarity
        return float(np.dot(embedding1, embedding2))

    def batch_calculate_similarity(
        self,
        embeddings1: np.ndarray,
        embeddings2: np.ndarray,
    ) -> np.ndarray:
        """Calculate pairwise cosine similarities.

        Args:
            embeddings1: First set of embeddings (N, D).
            embeddings2: Second set of embeddings (M, D).

        Returns:
            np.ndarray: Similarity matrix (N, M).
        """
        # Matrix multiplication for batch cosine similarity
        return np.dot(embeddings1, embeddings2.T)

    def find_similar_records(
        self,
        query_embedding: np.ndarray,
        candidate_embeddings: np.ndarray,
        threshold: float = 0.8,
        top_k: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        """Find similar records by embedding similarity.

        Args:
            query_embedding: Query embedding vector.
            candidate_embeddings: Matrix of candidate embeddings.
            threshold: Minimum similarity threshold.
            top_k: Maximum number of results (None for all above threshold).

        Returns:
            List[Tuple[int, float]]: List of (index, similarity) tuples.

        Example:
            >>> similar = generator.find_similar_records(query, candidates, 0.85)
            >>> for idx, sim in similar:
            ...     print(f"Record {idx}: similarity {sim:.3f}")
        """
        # Calculate similarities
        similarities = np.dot(candidate_embeddings, query_embedding)

        # Find indices above threshold
        above_threshold = np.where(similarities >= threshold)[0]

        # Get (index, similarity) pairs
        results = [(int(idx), float(similarities[idx])) for idx in above_threshold]

        # Sort by similarity descending
        results.sort(key=lambda x: x[1], reverse=True)

        # Limit to top_k if specified
        if top_k is not None:
            results = results[:top_k]

        return results

    @classmethod
    def from_settings(cls) -> "EmbeddingGenerator":
        """Create generator from application settings.

        Returns:
            EmbeddingGenerator: Configured generator instance.
        """
        from uk_insurance_mdm.config.settings import get_settings

        settings = get_settings()
        return cls(
            model_name=settings.model.embedding_model,
            device=settings.model.device,
        )


class CachedEmbeddingGenerator(EmbeddingGenerator):
    """Embedding generator with caching support.

    Caches embeddings to avoid recomputation for the same texts.
    Useful for iterative matching scenarios.

    Attributes:
        cache: Dictionary mapping text hashes to embeddings.
        cache_hits: Counter for cache hits.
        cache_misses: Counter for cache misses.
    """

    def __init__(self, *args, **kwargs) -> None:
        """Initialize with caching support."""
        super().__init__(*args, **kwargs)
        self._cache: dict = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def encode_texts(
        self,
        texts: List[str],
        batch_size: int = 256,
        show_progress: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode texts with caching.

        Args:
            texts: List of text strings to encode.
            batch_size: Batch size for encoding.
            show_progress: Whether to show progress bar.
            normalize: Whether to L2-normalize embeddings.

        Returns:
            np.ndarray: Array of embeddings.
        """
        self.load_model()

        if not texts:
            return np.array([])

        # Check cache and identify texts needing encoding
        results = [None] * len(texts)
        to_encode = []
        to_encode_indices = []

        for i, text in enumerate(texts):
            cache_key = hash(text)
            if cache_key in self._cache:
                results[i] = self._cache[cache_key]
                self.cache_hits += 1
            else:
                to_encode.append(text)
                to_encode_indices.append(i)
                self.cache_misses += 1

        # Encode uncached texts
        if to_encode:
            new_embeddings = self.model.encode(
                to_encode,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
            )

            # Update cache and results
            for j, idx in enumerate(to_encode_indices):
                embedding = new_embeddings[j]
                cache_key = hash(texts[idx])
                self._cache[cache_key] = embedding
                results[idx] = embedding

        return np.array(results)

    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self._cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        logger.debug("Embedding cache cleared")

    @property
    def cache_hit_rate(self) -> float:
        """Calculate cache hit rate.

        Returns:
            float: Cache hit rate (0 to 1).
        """
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total > 0 else 0.0
