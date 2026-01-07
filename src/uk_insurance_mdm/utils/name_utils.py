"""Utility functions for name handling and nickname resolution.

This module provides utilities for normalising names, expanding
nicknames to legal names, and calculating name similarity.

Functions:
    normalise_name: Normalise a name string.
    expand_nickname: Expand a nickname to possible legal names.
    get_nickname_variants: Get all variants for a legal name.
    calculate_name_similarity: Calculate similarity between two names.
"""

import re
from typing import List, Set, Tuple

import jellyfish

# Comprehensive UK nickname mapping
# Maps legal names to their common nicknames
NICKNAME_MAP: dict[str, List[str]] = {
    # Male names
    "Thomas": ["Tom", "Tommy", "Thom"],
    "William": ["Will", "Bill", "Billy", "Willy", "Liam"],
    "Robert": ["Rob", "Bob", "Bobby", "Robbie", "Bert"],
    "Richard": ["Rich", "Rick", "Dick", "Ricky", "Richie"],
    "James": ["Jim", "Jimmy", "Jamie", "Jem"],
    "Michael": ["Mike", "Mick", "Mickey", "Mikey"],
    "Christopher": ["Chris", "Kit", "Topher"],
    "Matthew": ["Matt", "Matty"],
    "Daniel": ["Dan", "Danny"],
    "David": ["Dave", "Davey", "Dai"],
    "Jonathan": ["Jon", "Johnny", "Jonny", "Jono"],
    "Benjamin": ["Ben", "Benny", "Benji"],
    "Nicholas": ["Nick", "Nicky", "Nic"],
    "Alexander": ["Alex", "Lex", "Alec", "Sandy", "Xander"],
    "Anthony": ["Tony", "Ant"],
    "Andrew": ["Andy", "Drew"],
    "Stephen": ["Steve", "Stevie"],
    "Steven": ["Steve", "Stevie"],
    "Edward": ["Ed", "Eddie", "Ted", "Teddy", "Ned"],
    "Joseph": ["Joe", "Joey", "Jo"],
    "Charles": ["Charlie", "Chuck", "Chas"],
    "Patrick": ["Pat", "Paddy"],
    "Peter": ["Pete"],
    "Philip": ["Phil", "Pip"],
    "Frederick": ["Fred", "Freddie", "Freddy"],
    "Geoffrey": ["Geoff", "Jeff"],
    "Jeffrey": ["Jeff", "Geoff"],
    "Gregory": ["Greg"],
    "Harold": ["Harry", "Hal"],
    "Henry": ["Harry", "Hal", "Hank"],
    "Kenneth": ["Ken", "Kenny"],
    "Lawrence": ["Larry", "Laurie"],
    "Leonard": ["Len", "Lenny", "Leo"],
    "Martin": ["Marty"],
    "Nathaniel": ["Nat", "Nathan", "Nate"],
    "Raymond": ["Ray"],
    "Ronald": ["Ron", "Ronnie"],
    "Samuel": ["Sam", "Sammy"],
    "Theodore": ["Ted", "Teddy", "Theo"],
    "Timothy": ["Tim", "Timmy"],
    "Vincent": ["Vince", "Vinnie"],
    "Walter": ["Walt", "Wally"],
    "Zachary": ["Zach", "Zack"],
    # Female names
    "Elizabeth": ["Liz", "Lizzie", "Beth", "Betty", "Eliza", "Libby", "Bess"],
    "Margaret": ["Maggie", "Meg", "Peggy", "Marge", "Madge", "Mags"],
    "Catherine": ["Kate", "Katie", "Cathy", "Cat", "Kitty"],
    "Katherine": ["Kate", "Katie", "Kathy", "Kat", "Kitty"],
    "Jennifer": ["Jen", "Jenny", "Jenn"],
    "Victoria": ["Vicky", "Vic", "Tori"],
    "Rebecca": ["Becky", "Becca", "Bex"],
    "Charlotte": ["Charlie", "Lottie", "Char"],
    "Samantha": ["Sam", "Sammy"],
    "Alexandra": ["Alex", "Lexi", "Sandra", "Sandy"],
    "Patricia": ["Pat", "Patty", "Tricia", "Trish"],
    "Deborah": ["Deb", "Debbie", "Debs"],
    "Susan": ["Sue", "Susie", "Suzy"],
    "Dorothy": ["Dot", "Dottie", "Dotty"],
    "Josephine": ["Jo", "Josie", "Joey"],
    "Abigail": ["Abby", "Abi", "Gail"],
    "Penelope": ["Penny", "Pen", "Nell"],
    "Philippa": ["Pip", "Pippa", "Phil"],
    "Francesca": ["Fran", "Frankie"],
    "Harriet": ["Hattie", "Harry", "Hetty"],
    "Eleanor": ["Ellie", "Nell", "Nelly", "Nora"],
    "Jacqueline": ["Jackie", "Jacqui"],
    "Judith": ["Judy", "Jude"],
    "Kathleen": ["Kate", "Katie", "Kathy"],
    "Madeleine": ["Maddie", "Maddy"],
    "Madeline": ["Maddie", "Maddy"],
    "Natalie": ["Nat", "Natty"],
    "Olivia": ["Liv", "Livvy", "Ollie"],
    "Rosemary": ["Rose", "Rosie"],
    "Stephanie": ["Steph", "Stevie"],
    "Theresa": ["Terry", "Tess", "Tessa"],
    "Teresa": ["Terry", "Tess", "Tessa"],
    "Valerie": ["Val"],
    "Veronica": ["Ronnie", "Vera"],
    "Virginia": ["Ginny", "Ginger"],
    "Winifred": ["Winnie", "Win"],
    "Yvonne": ["Evie", "Vonnie"],
}

# Build reverse map (nickname -> legal names)
REVERSE_NICKNAME_MAP: dict[str, Set[str]] = {}
for legal_name, nicknames in NICKNAME_MAP.items():
    for nickname in nicknames:
        nickname_lower = nickname.lower()
        if nickname_lower not in REVERSE_NICKNAME_MAP:
            REVERSE_NICKNAME_MAP[nickname_lower] = set()
        REVERSE_NICKNAME_MAP[nickname_lower].add(legal_name)

# UK titles for removal during comparison
UK_TITLES = {
    "mr", "mrs", "ms", "miss", "dr", "rev", "prof",
    "sir", "dame", "lord", "lady", "hon",
}


def normalise_name(name: str) -> str:
    """Normalise a name string.

    Converts to title case, removes extra whitespace,
    and handles common formatting issues.

    Args:
        name: The name to normalise.

    Returns:
        str: Normalised name.

    Example:
        >>> normalise_name("  JOHN   SMITH  ")
        'John Smith'
    """
    if not name:
        return ""

    # Remove extra whitespace
    clean = " ".join(name.split())

    # Convert to title case
    clean = clean.title()

    # Handle apostrophes (O'Brien, McDonald)
    clean = re.sub(r"'(\w)", lambda m: f"'{m.group(1).upper()}", clean)

    # Handle Mc/Mac surnames
    clean = re.sub(r"\bMc(\w)", lambda m: f"Mc{m.group(1).upper()}", clean)
    clean = re.sub(r"\bMac(\w)", lambda m: f"Mac{m.group(1).upper()}", clean)

    return clean


def remove_title(name: str) -> str:
    """Remove title prefix from a name.

    Args:
        name: The name potentially containing a title.

    Returns:
        str: Name without title.

    Example:
        >>> remove_title("Mr John Smith")
        'John Smith'
        >>> remove_title("Dr. Jane Doe")
        'Jane Doe'
    """
    if not name:
        return ""

    parts = name.split()
    if not parts:
        return ""

    # Check if first part is a title
    first = parts[0].lower().rstrip(".")
    if first in UK_TITLES:
        return " ".join(parts[1:])

    return name


def expand_nickname(name: str) -> List[str]:
    """Expand a nickname to possible legal names.

    Args:
        name: The name (possibly a nickname) to expand.

    Returns:
        List[str]: List of possible legal names including the original.

    Example:
        >>> expand_nickname("Tom")
        ['Tom', 'Thomas']
        >>> expand_nickname("John")
        ['John']
    """
    if not name:
        return []

    normalised = normalise_name(name)
    result = [normalised]

    # Check if it's a known nickname
    name_lower = normalised.lower()
    if name_lower in REVERSE_NICKNAME_MAP:
        for legal_name in REVERSE_NICKNAME_MAP[name_lower]:
            if legal_name not in result:
                result.append(legal_name)

    return result


def get_nickname_variants(legal_name: str) -> List[str]:
    """Get all nickname variants for a legal name.

    Args:
        legal_name: The legal name to find variants for.

    Returns:
        List[str]: List of nickname variants including the original.

    Example:
        >>> get_nickname_variants("Thomas")
        ['Thomas', 'Tom', 'Tommy', 'Thom']
    """
    if not legal_name:
        return []

    normalised = normalise_name(legal_name)
    result = [normalised]

    # Check if it's a known legal name
    if normalised in NICKNAME_MAP:
        result.extend(NICKNAME_MAP[normalised])

    return result


def calculate_name_similarity(
    name1: str,
    name2: str,
    expand_nicknames: bool = True,
) -> Tuple[float, str]:
    """Calculate similarity between two names.

    Uses multiple string similarity algorithms and optionally
    considers nickname variants.

    Args:
        name1: First name.
        name2: Second name.
        expand_nicknames: Whether to consider nickname variants.

    Returns:
        Tuple[float, str]: (similarity_score, match_type)
            - similarity_score: 0.0 to 1.0
            - match_type: 'exact', 'nickname', 'fuzzy', 'no_match'

    Example:
        >>> calculate_name_similarity("Tom", "Thomas")
        (1.0, 'nickname')
        >>> calculate_name_similarity("John", "Jon")
        (0.857, 'fuzzy')
    """
    if not name1 or not name2:
        return 0.0, "no_match"

    # Normalise names
    norm1 = normalise_name(name1)
    norm2 = normalise_name(name2)

    # Remove titles for comparison
    clean1 = remove_title(norm1)
    clean2 = remove_title(norm2)

    if not clean1 or not clean2:
        return 0.0, "no_match"

    # Exact match
    if clean1.lower() == clean2.lower():
        return 1.0, "exact"

    # Check nickname match
    if expand_nicknames:
        variants1 = set(v.lower() for v in get_nickname_variants(clean1))
        variants1.update(v.lower() for v in expand_nickname(clean1))

        variants2 = set(v.lower() for v in get_nickname_variants(clean2))
        variants2.update(v.lower() for v in expand_nickname(clean2))

        if variants1 & variants2:
            return 1.0, "nickname"

    # Fuzzy matching using multiple algorithms
    # Jaro-Winkler (good for short strings like names)
    jw_score = jellyfish.jaro_winkler_similarity(clean1.lower(), clean2.lower())

    # Soundex match
    try:
        soundex1 = jellyfish.soundex(clean1)
        soundex2 = jellyfish.soundex(clean2)
        soundex_match = soundex1 == soundex2
    except Exception:
        soundex_match = False

    # Metaphone match
    try:
        metaphone1 = jellyfish.metaphone(clean1)
        metaphone2 = jellyfish.metaphone(clean2)
        metaphone_match = metaphone1 == metaphone2
    except Exception:
        metaphone_match = False

    # Boost score if phonetic matches
    if soundex_match or metaphone_match:
        jw_score = min(1.0, jw_score + 0.1)

    if jw_score >= 0.85:
        return round(jw_score, 3), "fuzzy"

    return round(jw_score, 3), "no_match" if jw_score < 0.7 else "fuzzy"


def calculate_full_name_similarity(
    first1: str,
    surname1: str,
    first2: str,
    surname2: str,
    expand_nicknames: bool = True,
) -> float:
    """Calculate similarity between two full names.

    Compares first names and surnames separately and combines scores.

    Args:
        first1: First person's first name.
        surname1: First person's surname.
        first2: Second person's first name.
        surname2: Second person's surname.
        expand_nicknames: Whether to consider nickname variants.

    Returns:
        float: Combined similarity score (0.0 to 1.0).

    Example:
        >>> calculate_full_name_similarity("Tom", "Smith", "Thomas", "Smith")
        1.0
    """
    first_score, _ = calculate_name_similarity(first1, first2, expand_nicknames)
    surname_score, _ = calculate_name_similarity(surname1, surname2, False)

    # Weighted combination (surname match is more important)
    return first_score * 0.4 + surname_score * 0.6


def parse_full_name(full_name: str) -> Tuple[str, str, str]:
    """Parse a full name into components.

    Handles various formats like "Smith, John", "John Smith",
    "Mr John Smith", etc.

    Args:
        full_name: The full name to parse.

    Returns:
        Tuple[str, str, str]: (first_name, middle_name, surname)

    Example:
        >>> parse_full_name("Smith, John")
        ('John', '', 'Smith')
        >>> parse_full_name("John James Smith")
        ('John', 'James', 'Smith')
    """
    if not full_name:
        return "", "", ""

    clean = normalise_name(full_name)

    # Remove title
    clean = remove_title(clean)

    if not clean:
        return "", "", ""

    # Check for "Surname, FirstName" format
    if "," in clean:
        parts = clean.split(",", 1)
        surname = parts[0].strip()
        rest = parts[1].strip().split() if len(parts) > 1 else []
        first_name = rest[0] if rest else ""
        middle_name = " ".join(rest[1:]) if len(rest) > 1 else ""
        return first_name, middle_name, surname

    # Standard "FirstName [MiddleName] Surname" format
    parts = clean.split()

    if len(parts) == 1:
        return parts[0], "", ""
    elif len(parts) == 2:
        return parts[0], "", parts[1]
    else:
        return parts[0], " ".join(parts[1:-1]), parts[-1]


def surnames_match(
    surname1: str,
    surname2: str,
    check_maiden: bool = True,
) -> Tuple[bool, float]:
    """Check if two surnames match, considering maiden names.

    Args:
        surname1: First surname.
        surname2: Second surname.
        check_maiden: Whether to consider partial matches for maiden names.

    Returns:
        Tuple[bool, float]: (is_match, confidence)

    Example:
        >>> surnames_match("Smith-Jones", "Smith")
        (True, 0.8)
    """
    if not surname1 or not surname2:
        return False, 0.0

    norm1 = normalise_name(surname1).lower()
    norm2 = normalise_name(surname2).lower()

    # Exact match
    if norm1 == norm2:
        return True, 1.0

    # Check hyphenated surnames
    parts1 = set(norm1.replace("-", " ").split())
    parts2 = set(norm2.replace("-", " ").split())

    # If one surname is part of a hyphenated surname
    if parts1 & parts2:
        overlap = len(parts1 & parts2)
        total = max(len(parts1), len(parts2))
        confidence = overlap / total if total > 0 else 0.0
        return True, 0.7 + (confidence * 0.2)

    # Fuzzy match for typos
    score, match_type = calculate_name_similarity(surname1, surname2, False)
    if score >= 0.85:
        return True, score

    return False, score
