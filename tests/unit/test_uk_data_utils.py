"""Unit tests for UK data utilities."""

import pytest

from uk_insurance_mdm.utils.uk_data_utils import (
    extract_postcode_area,
    is_uk_mobile,
    mask_ni_number,
    ni_numbers_match,
    normalise_uk_phone,
    normalise_uk_postcode,
    phone_similarity,
    phones_match,
    postcodes_match,
    validate_ni_number,
)


class TestPostcodeNormalisation:
    """Tests for UK postcode normalisation."""

    def test_normalise_postcode_with_space(self):
        """Test postcode already with space."""
        assert normalise_uk_postcode("M1 1AA") == "M1 1AA"

    def test_normalise_postcode_without_space(self):
        """Test postcode without space."""
        assert normalise_uk_postcode("M11AA") == "M1 1AA"

    def test_normalise_postcode_lowercase(self):
        """Test lowercase postcode."""
        assert normalise_uk_postcode("sw1a 1aa") == "SW1A 1AA"

    def test_normalise_postcode_extra_spaces(self):
        """Test postcode with extra spaces."""
        assert normalise_uk_postcode("  M1  1AA  ") == "M1 1AA"

    def test_normalise_postcode_london(self):
        """Test London postcode."""
        assert normalise_uk_postcode("EC1A1BB") == "EC1A 1BB"

    def test_normalise_empty_postcode(self):
        """Test empty postcode."""
        assert normalise_uk_postcode("") == ""

    def test_extract_postcode_area(self):
        """Test postcode area extraction."""
        assert extract_postcode_area("SW1A 1AA") == "SW1A"
        assert extract_postcode_area("M1 1AA") == "M1"

    def test_postcodes_match_same(self):
        """Test matching postcodes."""
        assert postcodes_match("M1 1AA", "M11AA") is True

    def test_postcodes_match_different(self):
        """Test non-matching postcodes."""
        assert postcodes_match("M1 1AA", "M2 2BB") is False


class TestPhoneNormalisation:
    """Tests for UK phone number normalisation."""

    def test_normalise_mobile_standard(self):
        """Test standard mobile format."""
        assert normalise_uk_phone("07123456789") == "07123456789"

    def test_normalise_mobile_with_spaces(self):
        """Test mobile with spaces."""
        assert normalise_uk_phone("07123 456 789") == "07123456789"

    def test_normalise_mobile_international(self):
        """Test international format."""
        assert normalise_uk_phone("+44 7123 456789") == "07123456789"

    def test_normalise_mobile_with_dashes(self):
        """Test mobile with dashes."""
        assert normalise_uk_phone("0712-345-6789") == "07123456789"

    def test_is_uk_mobile_true(self):
        """Test valid UK mobile."""
        assert is_uk_mobile("07123456789") is True

    def test_is_uk_mobile_false(self):
        """Test non-mobile number."""
        assert is_uk_mobile("02012345678") is False

    def test_phones_match_same(self):
        """Test matching phones."""
        assert phones_match("+44 7123 456789", "07123456789") is True

    def test_phone_similarity_exact(self):
        """Test exact phone similarity."""
        assert phone_similarity("07123456789", "07123456789") == 1.0

    def test_phone_similarity_suffix_match(self):
        """Test phone similarity with suffix match."""
        assert phone_similarity("07123456789", "07999456789") == 0.8


class TestNINumber:
    """Tests for NI number validation."""

    def test_validate_ni_valid(self):
        """Test valid NI number."""
        is_valid, result = validate_ni_number("AB123456C")
        assert is_valid is True
        assert result == "AB123456C"

    def test_validate_ni_with_spaces(self):
        """Test NI number with spaces."""
        is_valid, result = validate_ni_number("AB 12 34 56 C")
        assert is_valid is True

    def test_validate_ni_invalid_prefix(self):
        """Test invalid prefix."""
        is_valid, result = validate_ni_number("BG123456C")
        assert is_valid is False
        assert "Invalid prefix" in result

    def test_mask_ni_number(self):
        """Test NI number masking."""
        assert mask_ni_number("AB123456C") == "AB****C"

    def test_ni_numbers_match_full(self):
        """Test full NI number match."""
        assert ni_numbers_match("AB123456C", "AB123456C") is True

    def test_ni_numbers_match_masked(self):
        """Test masked NI number match."""
        assert ni_numbers_match("AB123456C", "AB****C") is True

    def test_ni_numbers_no_match(self):
        """Test non-matching NI numbers."""
        assert ni_numbers_match("AB123456C", "XY****Z") is False
