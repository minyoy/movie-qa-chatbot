import re
from datetime import datetime
from typing import Any, Dict, List, Optional


CURRENT_YEAR = datetime.now().year

SIMILARITY_PATTERNS = [
    r"(.+?)(?:과|와|랑|이랑)\s*비슷한\s*영화",
    r"(.+?)(?:과|와|랑|이랑)\s*유사한\s*영화",
    r"(.+?)(?:과|와|랑|이랑)\s*같은\s*영화",
    r"(.+?)(?:과|와|랑|이랑)\s*같은\s*느낌(?:의)?\s*영화",
    r"(.+?)(?:과|와|랑|이랑)\s*느낌이\s*비슷한\s*영화",
    r"(.+?)\s*같은\s*영화",
    r"(.+?)\s*같은\s*느낌(?:의)?\s*영화",
    r"(.+?)\s*비슷한\s*영화",
    r"(.+?)\s*유사한\s*영화",
    r"recommend\s+movies\s+similar\s+to\s+(.+)",
    r"recommend\s+movie\s+similar\s+to\s+(.+)",
    r"movies\s+similar\s+to\s+(.+)",
    r"movie\s+similar\s+to\s+(.+)",
    r"similar\s+to\s+(.+)",
    r"similar movies like\s+(.+)",
    r"similar movie like\s+(.+)",
    r"movies like\s+(.+)",
    r"movie like\s+(.+)",
    r"like\s+(.+)",
]

GENRE_ALIASES = {
    "action": "action",
    "액션": "action",
    "adventure": "adventure",
    "모험": "adventure",
    "animation": "animation",
    "애니메이션": "animation",
    "comedy": "comedy",
    "코미디": "comedy",
    "crime": "crime",
    "범죄": "crime",
    "documentary": "documentary",
    "다큐": "documentary",
    "드라마": "drama",
    "drama": "drama",
    "family": "family",
    "가족": "family",
    "fantasy": "fantasy",
    "판타지": "fantasy",
    "history": "history",
    "역사": "history",
    "horror": "horror",
    "공포": "horror",
    "music": "music",
    "음악": "music",
    "mystery": "mystery",
    "미스터리": "mystery",
    "romance": "romance",
    "로맨스": "romance",
    "sf": "science fiction",
    "sci-fi": "science fiction",
    "science fiction": "science fiction",
    "공상과학": "science fiction",
    "스릴러": "thriller",
    "thriller": "thriller",
    "tv movie": "tv movie",
    "전쟁": "war",
    "war": "war",
    "western": "western",
    "서부극": "western",
}

SEMANTIC_MARKERS = [
    "같은",
    "비슷한",
    "느낌",
    "분위기",
    "감정",
    "여운",
    "우울한",
    "잔잔",
    "잔잔한",
    "따뜻한",
    "무거운",
    "반전",
    "긴장감",
    "similar",
    "vibe",
    "mood",
    "emotional",
    "twist",
    "tense",
]

SERIES_MARKERS = [
    "시리즈",
    "속편",
    "후속작",
    "프랜차이즈",
    "part ",
    "sequel",
]

SORT_MARKERS = {
    "vote_average_desc": ["평점 높은", "평점순", "rating", "top rated", "highest rated"],
    "release_date_desc": ["최신", "최근 개봉", "newest", "latest", "recently released"],
    "vote_count_desc": ["인기", "popular", "popularity"],
}


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def extract_limit(query: str) -> Optional[int]:
    lowered = clean_text(query).lower()
    patterns = [
        r"\btop\s*(\d+)\b",
        r"\blimit\s*(\d+)\b",
        r"(\d+)\s*개",
        r"(\d+)\s*편",
    ]
    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match:
            return int(match.group(1))
    return None


def extract_year_filters(query: str) -> Dict[str, Optional[int]]:
    cleaned = clean_text(query)
    lowered = cleaned.lower()
    year_filters: Dict[str, Optional[int]] = {
        "year": None,
        "year_from": None,
        "year_to": None,
    }

    range_match = re.search(r"((?:19|20)\d{2})\s*(?:년)?\s*(?:부터|이후|after|since)\s*((?:19|20)\d{2})?", cleaned)
    if range_match:
        year_filters["year_from"] = int(range_match.group(1))
        if range_match.group(2):
            year_filters["year_to"] = int(range_match.group(2))
        return year_filters

    between_match = re.search(
        r"((?:19|20)\d{2})\s*(?:년)?\s*(?:부터|-|~|to)\s*((?:19|20)\d{2})\s*(?:년)?",
        cleaned,
    )
    if between_match:
        year_filters["year_from"] = int(between_match.group(1))
        year_filters["year_to"] = int(between_match.group(2))
        return year_filters

    decade_match = re.search(r"(\d{2})년대", cleaned)
    if decade_match:
        decade = int(decade_match.group(1))
        century = 2000 if decade <= (CURRENT_YEAR % 100) + 5 else 1900
        year_filters["year_from"] = century + decade
        year_filters["year_to"] = century + decade + 9
        return year_filters

    if "올해" in cleaned or "this year" in lowered:
        year_filters["year"] = CURRENT_YEAR
        return year_filters

    if "작년" in cleaned or "last year" in lowered:
        year_filters["year"] = CURRENT_YEAR - 1
        return year_filters

    years = re.findall(r"(?:19|20)\d{2}", cleaned)
    if years:
        year_filters["year"] = int(years[0])
    return year_filters


def extract_person_filter(query: str, role_markers: List[str]) -> Optional[str]:
    cleaned = clean_text(query)
    for marker in role_markers:
        match = re.search(rf"([가-힣A-Za-z0-9 .'\-]+?)\s*{marker}", cleaned, flags=re.IGNORECASE)
        if match:
            candidate = clean_text(match.group(1))
            if candidate and len(candidate) >= 2:
                return candidate
    return None


def extract_min_rating(query: str) -> Optional[float]:
    cleaned = clean_text(query)
    patterns = [
        r"평점\s*(\d+(?:\.\d+)?)\s*이상",
        r"(\d+(?:\.\d+)?)\s*점\s*이상",
        r"rating\s*(?:above|over|>=?)\s*(\d+(?:\.\d+)?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def extract_genres(query: str) -> List[str]:
    lowered = clean_text(query).lower()
    genres: List[str] = []
    for alias, canonical in GENRE_ALIASES.items():
        if alias in lowered and canonical not in genres:
            genres.append(canonical)
    return genres


def extract_reference_movie(query: str) -> Optional[str]:
    cleaned = clean_text(query)
    for pattern in SIMILARITY_PATTERNS:
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            title = clean_text(match.group(1))
            if title:
                return title.strip(" \"'“”‘’")
    return None


def detect_structured_conditions(query: str) -> Dict[str, Any]:
    cleaned = clean_text(query)
    lowered = cleaned.lower()

    year_filters = extract_year_filters(cleaned)
    genres = extract_genres(cleaned)
    director_name = extract_person_filter(cleaned, ["감독", "director"])
    actor_name = extract_person_filter(cleaned, ["배우", "출연", "주연", "actor", "starring"])
    min_rating = extract_min_rating(cleaned)
    limit = extract_limit(cleaned)

    sort_by: Optional[str] = None
    for sort_key, markers in SORT_MARKERS.items():
        if any(marker in lowered for marker in markers):
            sort_by = sort_key
            break

    has_release_term = any(term in cleaned for term in ["개봉", "상영", "출시"])
    has_release_term = has_release_term or any(
        term in lowered for term in ["release", "released", "release date"]
    )
    has_series_term = any(marker in lowered for marker in SERIES_MARKERS)
    has_count_or_order_term = (
        limit is not None
        or "top" in lowered
        or "순" in cleaned
        or "가장" in cleaned
        or "best" in lowered
    )

    filters: Dict[str, Any] = {
        "year": year_filters["year"],
        "year_from": year_filters["year_from"],
        "year_to": year_filters["year_to"],
        "genres": genres,
        "director_name": director_name,
        "actor_name": actor_name,
        "min_vote_average": min_rating,
        "series": has_series_term,
        "limit": limit,
        "sort_by": sort_by,
        "release": has_release_term,
    }

    has_structured = any(
        [
            filters["year"] is not None,
            filters["year_from"] is not None,
            filters["year_to"] is not None,
            bool(filters["genres"]),
            bool(filters["director_name"]),
            bool(filters["actor_name"]),
            filters["min_vote_average"] is not None,
            filters["series"],
            filters["limit"] is not None,
            bool(filters["sort_by"]),
            filters["release"],
            has_count_or_order_term,
        ]
    )

    filters["has_structured"] = has_structured
    return filters


def detect_semantic_conditions(query: str) -> Dict[str, Any]:
    cleaned = clean_text(query)
    lowered = cleaned.lower()
    matched_markers = [marker for marker in SEMANTIC_MARKERS if marker in lowered]
    semantic_query = cleaned if matched_markers else ""
    return {
        "matched_markers": matched_markers,
        "semantic_query": semantic_query,
        "has_semantic": bool(matched_markers),
    }


def build_query_route(query: str) -> Dict[str, Any]:
    structured_filters = detect_structured_conditions(query)
    semantic_info = detect_semantic_conditions(query)

    if structured_filters["has_structured"] and semantic_info["has_semantic"]:
        route = "hybrid"
    elif structured_filters["has_structured"]:
        route = "graph"
    else:
        route = "vector"

    return {
        "route": route,
        "structured_filters": structured_filters,
        "semantic_query": semantic_info["semantic_query"] or clean_text(query),
        "semantic_markers": semantic_info["matched_markers"],
    }


def route_query(query: str) -> str:
    return build_query_route(query)["route"]
