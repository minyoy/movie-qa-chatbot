import ast
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


MAX_CAST_PER_MOVIE = None

RAW_MOVIES_PATH = Path("data/raw/tmdb_5000_movies.csv")
RAW_CREDITS_PATH = Path("data/raw/tmdb_5000_credits.csv")
OUTPUT_DIR = Path("data/processed")


def clean_text(value: Any) -> str:
    """Convert values to stripped strings and map missing values to empty strings."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def safe_int(value: Any) -> Optional[int]:
    """Safely coerce a value to int."""
    if pd.isna(value):
        return None
    try:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def safe_float(value: Any) -> Optional[float]:
    """Safely coerce a value to float."""
    if pd.isna(value):
        return None
    try:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return None
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_parse_json_like(value: Any, field_name: str = "") -> List[Dict[str, Any]]:
    """Parse JSON-like list strings safely with ast.literal_eval."""
    if pd.isna(value):
        return []
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if not isinstance(value, str):
        return []

    text = value.strip()
    if not text:
        return []

    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []

    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def load_data(
    movies_path: Path = RAW_MOVIES_PATH,
    credits_path: Path = RAW_CREDITS_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw movies and credits CSV files."""
    movies_df = pd.read_csv(movies_path)
    credits_df = pd.read_csv(credits_path)
    return movies_df, credits_df


def normalize_movie_id_columns(
    movies_df: pd.DataFrame, credits_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize source-specific movie id column names."""
    movies_df = movies_df.copy()
    credits_df = credits_df.copy()

    if "movie_id" not in movies_df.columns:
        if "id" in movies_df.columns:
            movies_df = movies_df.rename(columns={"id": "movie_id"})
        else:
            raise KeyError("movies CSV must contain either 'movie_id' or 'id'.")

    if "movie_id" not in credits_df.columns:
        candidate_columns = ["id", "movieId", "movieID"]
        matched_column = next((col for col in candidate_columns if col in credits_df.columns), None)
        if matched_column is None:
            raise KeyError(
                "credits CSV must contain 'movie_id' or a compatible movie id column."
            )
        credits_df = credits_df.rename(columns={matched_column: "movie_id"})

    return movies_df, credits_df


def prepare_merged_data(movies_df: pd.DataFrame, credits_df: pd.DataFrame) -> pd.DataFrame:
    """Clean identifiers and merge movies with credits by movie_id."""
    movies_df, credits_df = normalize_movie_id_columns(movies_df, credits_df)

    movies_df = movies_df.copy()
    credits_df = credits_df.copy()

    movies_df["movie_id"] = movies_df["movie_id"].apply(safe_int)
    credits_df["movie_id"] = credits_df["movie_id"].apply(safe_int)

    movies_df = movies_df.dropna(subset=["movie_id"]).copy()
    credits_df = credits_df.dropna(subset=["movie_id"]).copy()

    movies_df["movie_id"] = movies_df["movie_id"].astype(int)
    credits_df["movie_id"] = credits_df["movie_id"].astype(int)

    movies_df = movies_df.drop_duplicates(subset=["movie_id"])
    credits_df = credits_df.drop_duplicates(subset=["movie_id"])

    merged_df = movies_df.merge(credits_df, on="movie_id", how="left", suffixes=("", "_credits"))
    return merged_df


def extract_movies(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Extract the Movie node CSV."""
    rows: List[Dict[str, Any]] = []

    for row in merged_df.itertuples(index=False):
        movie_id = safe_int(getattr(row, "movie_id", None))
        if movie_id is None:
            continue

        rows.append(
            {
                "movie_id": movie_id,
                "title": clean_text(getattr(row, "title", "")),
                "overview": clean_text(getattr(row, "overview", "")),
                "release_date": clean_text(getattr(row, "release_date", "")),
                "vote_average": safe_float(getattr(row, "vote_average", None)),
                "vote_count": safe_int(getattr(row, "vote_count", None)),
            }
        )

    movies_out = pd.DataFrame(
        rows,
        columns=[
            "movie_id",
            "title",
            "overview",
            "release_date",
            "vote_average",
            "vote_count",
        ],
    )
    movies_out = movies_out.drop_duplicates(subset=["movie_id"]).reset_index(drop=True)
    return movies_out


def iter_limited_cast(cast_items: List[Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
    """Optionally limit cast size per movie."""
    if MAX_CAST_PER_MOVIE is None:
        return cast_items
    return cast_items[:MAX_CAST_PER_MOVIE]


def extract_people_and_relationships(
    merged_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract Person nodes and ACTED_IN / DIRECTED relationships."""
    people_map: Dict[int, str] = {}
    acted_in_rows: List[Dict[str, int]] = []
    directed_by_rows: List[Dict[str, int]] = []

    for row in merged_df.itertuples(index=False):
        movie_id = safe_int(getattr(row, "movie_id", None))
        if movie_id is None:
            continue

        cast_items = safe_parse_json_like(getattr(row, "cast", ""), field_name="cast")
        crew_items = safe_parse_json_like(getattr(row, "crew", ""), field_name="crew")

        for person in iter_limited_cast(cast_items):
            person_id = safe_int(person.get("id"))
            name = clean_text(person.get("name", ""))
            if person_id is None or not name:
                continue
            people_map[person_id] = name
            acted_in_rows.append({"person_id": person_id, "movie_id": movie_id})

        for person in crew_items:
            if clean_text(person.get("job", "")).lower() != "director":
                continue
            person_id = safe_int(person.get("id"))
            name = clean_text(person.get("name", ""))
            if person_id is None or not name:
                continue
            people_map[person_id] = name
            directed_by_rows.append({"person_id": person_id, "movie_id": movie_id})

    people_df = pd.DataFrame(
        [{"person_id": person_id, "name": name} for person_id, name in people_map.items()],
        columns=["person_id", "name"],
    ).drop_duplicates(subset=["person_id"]).sort_values("person_id").reset_index(drop=True)

    acted_in_df = pd.DataFrame(acted_in_rows, columns=["person_id", "movie_id"])
    acted_in_df = acted_in_df.drop_duplicates().reset_index(drop=True)

    directed_by_df = pd.DataFrame(directed_by_rows, columns=["person_id", "movie_id"])
    directed_by_df = directed_by_df.drop_duplicates().reset_index(drop=True)

    return people_df, acted_in_df, directed_by_df


def extract_genres_and_relationships(
    merged_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract Genre nodes and IN_GENRE relationships."""
    genres_map: Dict[int, str] = {}
    relation_rows: List[Dict[str, int]] = []

    for row in merged_df.itertuples(index=False):
        movie_id = safe_int(getattr(row, "movie_id", None))
        if movie_id is None:
            continue

        genre_items = safe_parse_json_like(getattr(row, "genres", ""), field_name="genres")
        for genre in genre_items:
            genre_id = safe_int(genre.get("id"))
            name = clean_text(genre.get("name", ""))
            if genre_id is None or not name:
                continue
            genres_map[genre_id] = name
            relation_rows.append({"movie_id": movie_id, "genre_id": genre_id})

    genres_df = pd.DataFrame(
        [{"genre_id": genre_id, "name": name} for genre_id, name in genres_map.items()],
        columns=["genre_id", "name"],
    ).drop_duplicates(subset=["genre_id"]).sort_values("genre_id").reset_index(drop=True)

    movie_genres_df = pd.DataFrame(relation_rows, columns=["movie_id", "genre_id"])
    movie_genres_df = movie_genres_df.drop_duplicates().reset_index(drop=True)

    return genres_df, movie_genres_df


def extract_keywords_and_relationships(
    merged_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract Keyword nodes and HAS_KEYWORD relationships."""
    keywords_map: Dict[int, str] = {}
    relation_rows: List[Dict[str, int]] = []

    for row in merged_df.itertuples(index=False):
        movie_id = safe_int(getattr(row, "movie_id", None))
        if movie_id is None:
            continue

        keyword_items = safe_parse_json_like(getattr(row, "keywords", ""), field_name="keywords")
        for keyword in keyword_items:
            keyword_id = safe_int(keyword.get("id"))
            name = clean_text(keyword.get("name", ""))
            if keyword_id is None or not name:
                continue
            keywords_map[keyword_id] = name
            relation_rows.append({"movie_id": movie_id, "keyword_id": keyword_id})

    keywords_df = pd.DataFrame(
        [{"keyword_id": keyword_id, "name": name} for keyword_id, name in keywords_map.items()],
        columns=["keyword_id", "name"],
    ).drop_duplicates(subset=["keyword_id"]).sort_values("keyword_id").reset_index(drop=True)

    movie_keywords_df = pd.DataFrame(relation_rows, columns=["movie_id", "keyword_id"])
    movie_keywords_df = movie_keywords_df.drop_duplicates().reset_index(drop=True)

    return keywords_df, movie_keywords_df


def save_csv(df: pd.DataFrame, output_path: Path) -> None:
    """Save a DataFrame to CSV, creating parent directories if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main() -> None:
    """Run preprocessing and write Neo4j-ready CSV files."""
    movies_df, credits_df = load_data()

    merged_df = prepare_merged_data(movies_df, credits_df)

    movies_out = extract_movies(merged_df)

    people_out, acted_in_out, directed_by_out = extract_people_and_relationships(merged_df)

    genres_out, movie_genres_out = extract_genres_and_relationships(merged_df)

    keywords_out, movie_keywords_out = extract_keywords_and_relationships(merged_df)

    outputs = {
        "movies.csv": movies_out,
        "people.csv": people_out,
        "genres.csv": genres_out,
        "keywords.csv": keywords_out,
        "acted_in.csv": acted_in_out,
        "directed_by.csv": directed_by_out,
        "movie_genres.csv": movie_genres_out,
        "movie_keywords.csv": movie_keywords_out,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, dataframe in outputs.items():
        save_csv(dataframe, OUTPUT_DIR / filename)


if __name__ == "__main__":
    main()
