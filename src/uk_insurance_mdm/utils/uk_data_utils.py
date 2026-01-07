"""Utility functions for UK-specific data handling.

This module provides utilities for normalising UK postcodes,
phone numbers, and National Insurance numbers.

Functions:
    normalise_uk_postcode: Normalise UK postcode format.
    extract_postcode_area: Extract the postcode area (outward code).
    normalise_uk_phone: Normalise UK phone number.
    is_uk_mobile: Check if phone is a UK mobile.
    validate_ni_number: Validate NI number format.
"""

import re
from typing import Tuple

# UK postcode regex pattern
# Matches formats like: M1 1AA, M11 1AA, M1A 1AA, M11A 1AA
UK_POSTCODE_PATTERN = re.compile(
    r"^([A-Z]{1,2})(\d{1,2}[A-Z]?)\s*(\d)([A-Z]{2})$",
    re.IGNORECASE,
)

# UK phone patterns
UK_MOBILE_PATTERN = re.compile(r"^(?:\+44|0)7\d{9}$")
UK_LANDLINE_PATTERN = re.compile(r"^(?:\+44|0)[1-9]\d{8,9}$")


def normalise_uk_postcode(postcode: str) -> str:
    """Normalise a UK postcode to standard format.

    Converts postcode to uppercase and ensures proper spacing
    between outward and inward codes.

    Args:
        postcode: The postcode to normalise.

    Returns:
        str: Normalised postcode (e.g., "M1 1AA") or empty string if invalid.

    Example:
        >>> normalise_uk_postcode("m11aa")
        'M1 1AA'
        >>> normalise_uk_postcode("SW1A 1AA")
        'SW1A 1AA'
    """
    if not postcode:
        return ""

    # Remove all whitespace and convert to uppercase
    clean = re.sub(r"\s+", "", postcode.upper())

    # Match against postcode pattern
    match = UK_POSTCODE_PATTERN.match(clean)
    if not match:
        # Return cleaned version even if pattern doesn't match
        # Insert space before last 3 characters
        if len(clean) >= 4:
            return f"{clean[:-3]} {clean[-3:]}"
        return clean

    # Reconstruct with proper spacing
    area = match.group(1)
    district = match.group(2)
    sector = match.group(3)
    unit = match.group(4)

    return f"{area}{district} {sector}{unit}"


def extract_postcode_area(postcode: str) -> str:
    """Extract the postcode area (outward code) from a UK postcode.

    The postcode area is the first part before the space,
    e.g., "SW1A" from "SW1A 1AA".

    Args:
        postcode: The postcode to extract area from.

    Returns:
        str: Postcode area or empty string if invalid.

    Example:
        >>> extract_postcode_area("SW1A 1AA")
        'SW1A'
        >>> extract_postcode_area("M1 1AA")
        'M1'
    """
    normalised = normalise_uk_postcode(postcode)
    if not normalised:
        return ""

    parts = normalised.split()
    return parts[0] if parts else ""


def postcodes_match(postcode1: str, postcode2: str) -> bool:
    """Check if two postcodes match after normalisation.

    Args:
        postcode1: First postcode.
        postcode2: Second postcode.

    Returns:
        bool: True if postcodes match.

    Example:
        >>> postcodes_match("M1 1AA", "M11AA")
        True
    """
    norm1 = normalise_uk_postcode(postcode1)
    norm2 = normalise_uk_postcode(postcode2)
    return norm1 == norm2 and bool(norm1)


def normalise_uk_phone(phone: str) -> str:
    """Normalise a UK phone number.

    Removes all non-digit characters except leading +,
    converts +44 to 0, and formats consistently.

    Args:
        phone: The phone number to normalise.

    Returns:
        str: Normalised phone number or empty string if invalid.

    Example:
        >>> normalise_uk_phone("+44 7123 456789")
        '07123456789'
        >>> normalise_uk_phone("0712-345-6789")
        '07123456789'
    """
    if not phone:
        return ""

    # Remove all non-digit characters except leading +
    clean = phone.strip()

    # Handle +44 prefix
    if clean.startswith("+44"):
        clean = "0" + clean[3:]
    elif clean.startswith("44") and len(clean) > 10:
        clean = "0" + clean[2:]

    # Remove remaining non-digits
    clean = re.sub(r"\D", "", clean)

    # Validate length
    if len(clean) < 10 or len(clean) > 11:
        return ""

    # Ensure starts with 0
    if not clean.startswith("0"):
        clean = "0" + clean

    return clean


def is_uk_mobile(phone: str) -> bool:
    """Check if a phone number is a UK mobile.

    UK mobile numbers start with 07 and have 11 digits total.

    Args:
        phone: The phone number to check.

    Returns:
        bool: True if phone is a UK mobile.

    Example:
        >>> is_uk_mobile("07123456789")
        True
        >>> is_uk_mobile("02012345678")
        False
    """
    normalised = normalise_uk_phone(phone)
    return bool(normalised) and normalised.startswith("07") and len(normalised) == 11


def phones_match(phone1: str, phone2: str) -> bool:
    """Check if two phone numbers match after normalisation.

    Args:
        phone1: First phone number.
        phone2: Second phone number.

    Returns:
        bool: True if phones match.

    Example:
        >>> phones_match("+44 7123 456789", "07123456789")
        True
    """
    norm1 = normalise_uk_phone(phone1)
    norm2 = normalise_uk_phone(phone2)
    return norm1 == norm2 and bool(norm1)


def phone_similarity(phone1: str, phone2: str) -> float:
    """Calculate similarity between two phone numbers.

    Returns 1.0 for exact match, partial score for partial match.

    Args:
        phone1: First phone number.
        phone2: Second phone number.

    Returns:
        float: Similarity score (0-1).
    """
    norm1 = normalise_uk_phone(phone1)
    norm2 = normalise_uk_phone(phone2)

    if not norm1 or not norm2:
        return 0.0

    if norm1 == norm2:
        return 1.0

    # Check last 6 digits match (common for partial matches)
    if len(norm1) >= 6 and len(norm2) >= 6:
        if norm1[-6:] == norm2[-6:]:
            return 0.8

    # Calculate character overlap
    matches = sum(c1 == c2 for c1, c2 in zip(norm1, norm2))
    max_len = max(len(norm1), len(norm2))

    return matches / max_len if max_len > 0 else 0.0


def validate_ni_number(ni_number: str) -> Tuple[bool, str]:
    """Validate a UK National Insurance number.

    NI numbers have format: AB123456C
    - First two letters: not D, F, I, Q, U, V
    - Second letter: not O
    - Six digits
    - Final letter: A, B, C, or D
    - Prefixes BG, GB, NK, KN, TN, NT, ZZ not used

    Args:
        ni_number: The NI number to validate.

    Returns:
        Tuple[bool, str]: (is_valid, normalised_or_error_message)

    Example:
        >>> validate_ni_number("AB123456C")
        (True, 'AB123456C')
        >>> validate_ni_number("QQ123456C")
        (False, 'Invalid prefix: QQ')
    """
    if not ni_number:
        return False, "Empty NI number"

    # Remove spaces and convert to uppercase
    clean = re.sub(r"\s+", "", ni_number.upper())

    # Check length
    if len(clean) != 9:
        return False, f"Invalid length: {len(clean)} (expected 9)"

    # Check format with regex
    ni_pattern = re.compile(r"^([A-Z]{2})(\d{6})([A-D])$")
    match = ni_pattern.match(clean)

    if not match:
        return False, "Invalid format"

    prefix = match.group(1)
    suffix = match.group(3)

    # Check invalid prefixes
    invalid_prefixes = {"BG", "GB", "NK", "KN", "TN", "NT", "ZZ"}
    if prefix in invalid_prefixes:
        return False, f"Invalid prefix: {prefix}"

    # Check first letter not D, F, I, Q, U, V
    invalid_first = set("DFIQUV")
    if prefix[0] in invalid_first:
        return False, f"Invalid first letter: {prefix[0]}"

    # Check second letter not D, F, I, O, Q, U, V
    invalid_second = set("DFIOQUV")
    if prefix[1] in invalid_second:
        return False, f"Invalid second letter: {prefix[1]}"

    return True, clean


def mask_ni_number(ni_number: str) -> str:
    """Mask an NI number for display.

    Shows first 2 characters and last character only.

    Args:
        ni_number: The NI number to mask.

    Returns:
        str: Masked NI number (e.g., "AB****C")

    Example:
        >>> mask_ni_number("AB123456C")
        'AB****C'
    """
    is_valid, result = validate_ni_number(ni_number)
    if not is_valid:
        return ""

    return f"{result[:2]}****{result[-1]}"


def ni_numbers_match(ni1: str, ni2: str) -> bool:
    """Check if two NI numbers match.

    Handles both full and masked NI numbers.

    Args:
        ni1: First NI number.
        ni2: Second NI number.

    Returns:
        bool: True if NI numbers match.

    Example:
        >>> ni_numbers_match("AB123456C", "AB****C")
        True
    """
    if not ni1 or not ni2:
        return False

    # Clean both
    clean1 = re.sub(r"\s+", "", ni1.upper())
    clean2 = re.sub(r"\s+", "", ni2.upper())

    # If both are full NI numbers
    if len(clean1) == 9 and len(clean2) == 9:
        return clean1 == clean2

    # If one or both are masked (AB****C format)
    # Extract visible parts
    if "****" in clean1 or "****" in clean2:
        # Get prefix and suffix from each
        def extract_visible(ni: str) -> Tuple[str, str]:
            if "****" in ni:
                return ni[:2], ni[-1]
            return ni[:2], ni[-1] if len(ni) >= 3 else ""

        prefix1, suffix1 = extract_visible(clean1)
        prefix2, suffix2 = extract_visible(clean2)

        return prefix1 == prefix2 and suffix1 == suffix2

    return False
