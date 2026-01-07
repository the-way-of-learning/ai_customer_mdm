"""Unit tests for name utilities."""

import pytest

from uk_insurance_mdm.utils.name_utils import (
    calculate_full_name_similarity,
    calculate_name_similarity,
    expand_nickname,
    get_nickname_variants,
    normalise_name,
    parse_full_name,
    remove_title,
    surnames_match,
)


class TestNameNormalisation:
    """Tests for name normalisation."""

    def test_normalise_name_basic(self):
        """Test basic name normalisation."""
        assert normalise_name("john smith") == "John Smith"

    def test_normalise_name_extra_spaces(self):
        """Test name with extra spaces."""
        assert normalise_name("  john   smith  ") == "John Smith"

    def test_normalise_name_uppercase(self):
        """Test uppercase name."""
        assert normalise_name("JOHN SMITH") == "John Smith"

    def test_normalise_name_apostrophe(self):
        """Test name with apostrophe."""
        assert normalise_name("o'brien") == "O'Brien"

    def test_normalise_name_mc(self):
        """Test Mc surname."""
        assert normalise_name("mcdonald") == "McDonald"

    def test_normalise_name_mac(self):
        """Test Mac surname."""
        assert normalise_name("macdonald") == "MacDonald"

    def test_remove_title_mr(self):
        """Test removing Mr title."""
        assert remove_title("Mr John Smith") == "John Smith"

    def test_remove_title_dr(self):
        """Test removing Dr title."""
        assert remove_title("Dr. Jane Doe") == "Jane Doe"

    def test_remove_title_no_title(self):
        """Test name without title."""
        assert remove_title("John Smith") == "John Smith"


class TestNicknameHandling:
    """Tests for nickname expansion and variants."""

    def test_expand_nickname_tom(self):
        """Test expanding Tom to Thomas."""
        variants = expand_nickname("Tom")
        assert "Tom" in variants
        assert "Thomas" in variants

    def test_expand_nickname_no_match(self):
        """Test name with no nickname match."""
        variants = expand_nickname("John")
        assert variants == ["John"]

    def test_get_nickname_variants_thomas(self):
        """Test getting variants for Thomas."""
        variants = get_nickname_variants("Thomas")
        assert "Thomas" in variants
        assert "Tom" in variants
        assert "Tommy" in variants

    def test_get_nickname_variants_elizabeth(self):
        """Test getting variants for Elizabeth."""
        variants = get_nickname_variants("Elizabeth")
        assert "Elizabeth" in variants
        assert "Liz" in variants
        assert "Beth" in variants


class TestNameSimilarity:
    """Tests for name similarity calculation."""

    def test_calculate_name_similarity_exact(self):
        """Test exact name match."""
        score, match_type = calculate_name_similarity("John", "John")
        assert score == 1.0
        assert match_type == "exact"

    def test_calculate_name_similarity_nickname(self):
        """Test nickname match."""
        score, match_type = calculate_name_similarity("Tom", "Thomas")
        assert score == 1.0
        assert match_type == "nickname"

    def test_calculate_name_similarity_fuzzy(self):
        """Test fuzzy match."""
        score, match_type = calculate_name_similarity("Jon", "John")
        assert score > 0.8
        assert match_type == "fuzzy"

    def test_calculate_full_name_similarity_exact(self):
        """Test full name exact match."""
        score = calculate_full_name_similarity("John", "Smith", "John", "Smith")
        assert score == 1.0

    def test_calculate_full_name_similarity_nickname(self):
        """Test full name with nickname."""
        score = calculate_full_name_similarity("Tom", "Smith", "Thomas", "Smith")
        assert score == 1.0


class TestNameParsing:
    """Tests for full name parsing."""

    def test_parse_full_name_standard(self):
        """Test standard name format."""
        first, middle, last = parse_full_name("John Smith")
        assert first == "John"
        assert middle == ""
        assert last == "Smith"

    def test_parse_full_name_with_middle(self):
        """Test name with middle name."""
        first, middle, last = parse_full_name("John James Smith")
        assert first == "John"
        assert middle == "James"
        assert last == "Smith"

    def test_parse_full_name_comma_format(self):
        """Test surname-first format."""
        first, middle, last = parse_full_name("Smith, John")
        assert first == "John"
        assert middle == ""
        assert last == "Smith"

    def test_parse_full_name_with_title(self):
        """Test name with title."""
        first, middle, last = parse_full_name("Mr John Smith")
        assert first == "John"
        assert last == "Smith"


class TestSurnameMatching:
    """Tests for surname matching."""

    def test_surnames_match_exact(self):
        """Test exact surname match."""
        match, conf = surnames_match("Smith", "Smith")
        assert match is True
        assert conf == 1.0

    def test_surnames_match_hyphenated(self):
        """Test hyphenated surname match."""
        match, conf = surnames_match("Smith-Jones", "Smith")
        assert match is True
        assert conf > 0.7

    def test_surnames_match_typo(self):
        """Test surname with typo."""
        match, conf = surnames_match("Smtih", "Smith")
        assert match is True
        assert conf > 0.8

    def test_surnames_no_match(self):
        """Test non-matching surnames."""
        match, conf = surnames_match("Smith", "Jones")
        assert match is False
