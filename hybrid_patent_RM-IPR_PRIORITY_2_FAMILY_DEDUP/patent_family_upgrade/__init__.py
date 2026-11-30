
from .dedup import deduplicate_families, normalize_family_ids
from .search_wrapper import FamilyAwarePatentSearch

__all__ = [
    "FamilyAwarePatentSearch",
    "deduplicate_families",
    "normalize_family_ids",
]
