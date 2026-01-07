"""Utility functions for UK Insurance MDM.

This package provides utility functions for UK-specific data handling,
including postcodes, phone numbers, NI numbers, and names.

Modules:
    uk_data_utils: UK postcode, phone, and NI number utilities.
    name_utils: Name normalisation and nickname handling.
"""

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

__all__ = [
    # UK data utilities
    "normalise_uk_postcode",
    "extract_postcode_area",
    "postcodes_match",
    "normalise_uk_phone",
    "is_uk_mobile",
    "phones_match",
    "phone_similarity",
    "validate_ni_number",
    "mask_ni_number",
    "ni_numbers_match",
    # Name utilities
    "normalise_name",
    "remove_title",
    "expand_nickname",
    "get_nickname_variants",
    "calculate_name_similarity",
    "calculate_full_name_similarity",
    "parse_full_name",
    "surnames_match",
]
