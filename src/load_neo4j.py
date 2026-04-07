import os
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List, Optional, Sequence

import pandas as pd
from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase
from openai import OpenAI


BATCH_SIZE = 500
EMBEDDING_BATCH_SIZE = 100
EMBEDDING_MODEL_NAME = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
PROCESSED_DIR = Path("data/processed")

MOVIES_CSV = PROCESSED_DIR / "movies.csv"
PEOPLE_CSV = PROCESSED_DIR / "people.csv"
GENRES_CSV = PROCESSED_DIR / "genres.csv"
KEYWORDS_CSV = PROCESSED_DIR / "keywords.csv"
ACTED_IN_CSV = PROCESSED_DIR / "acted_in.csv"
DIRECTED_BY_CSV = PROCESSED_DIR / "directed_by.csv"
MOVIE_GENRES_CSV = PROCESSED_DIR / "movie_genres.csv"
MOVIE_KEYWORDS_CSV = PROCESSED_DIR / "movie_keywords.csv"

OPENAI_CLIENT: Optional[OpenAI] = None

VECTOR_INDEX_CYPHER = """
CREATE VECTOR INDEX movie_overview_embedding_index IF NOT EXISTS
FOR (m:Movie)
ON (m.overview_embedding)
OPTIONS {
  indexConfig: {
    `vector.dimensions`: 1536,
    `vector.similarity_function`: 'cosine'
  }
}
""".strip()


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


def load_env() -> Dict[str, str]:
    """Load Neo4j and OpenAI settings from .env."""
    load_dotenv()

    uri = clean_text(os.getenv("NEO4J_URI", ""))
    username = clean_text(os.getenv("NEO4J_USERNAME", ""))
    password = clean_text(os.getenv("NEO4J_PASSWORD", ""))
    database = clean_text(os.getenv("NEO4J_DATABASE", ""))
    openai_api_key = clean_text(os.getenv("OPENAI_API_KEY", ""))

    missing = [
        key
        for key, value in {
            "NEO4J_URI": uri,
            "NEO4J_USERNAME": username,
            "NEO4J_PASSWORD": password,
            "OPENAI_API_KEY": openai_api_key,
        }.items()
        if not value
    ]
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")

    return {
        "uri": uri,
        "username": username,
        "password": password,
        "database": database,
        "openai_api_key": openai_api_key,
    }


def get_driver() -> Driver:
    """Create a Neo4j driver and verify connectivity."""
    env = load_env()
    driver = GraphDatabase.driver(
        env["uri"],
        auth=(env["username"], env["password"]),
    )
    driver.verify_connectivity()
    return driver


def get_openai_client() -> OpenAI:
    """Create the OpenAI client once for embedding generation."""
    global OPENAI_CLIENT

    if OPENAI_CLIENT is not None:
        return OPENAI_CLIENT

    env = load_env()
    OPENAI_CLIENT = OpenAI(api_key=env["openai_api_key"])
    return OPENAI_CLIENT


def create_constraints(driver: Driver) -> None:
    """Create unique constraints for graph node identifiers."""
    env = load_env()
    session_kwargs: Dict[str, Any] = {}
    if env["database"]:
        session_kwargs["database"] = env["database"]

    queries = [
        """
        CREATE CONSTRAINT movie_movie_id_unique IF NOT EXISTS
        FOR (m:Movie)
        REQUIRE m.movie_id IS UNIQUE
        """,
        """
        CREATE CONSTRAINT person_person_id_unique IF NOT EXISTS
        FOR (p:Person)
        REQUIRE p.person_id IS UNIQUE
        """,
        """
        CREATE CONSTRAINT genre_genre_id_unique IF NOT EXISTS
        FOR (g:Genre)
        REQUIRE g.genre_id IS UNIQUE
        """,
        """
        CREATE CONSTRAINT keyword_keyword_id_unique IF NOT EXISTS
        FOR (k:Keyword)
        REQUIRE k.keyword_id IS UNIQUE
        """,
    ]

    try:
        with driver.session(**session_kwargs) as session:
            for query in queries:
                session.run(query).consume()
    except Exception as exc:
        raise RuntimeError(f"Failed to create constraints: {exc}") from exc


def create_vector_index(driver: Driver) -> None:
    """Create the movie overview embedding vector index if it does not exist."""
    env = load_env()
    session_kwargs: Dict[str, Any] = {}
    if env["database"]:
        session_kwargs["database"] = env["database"]

    try:
        with driver.session(**session_kwargs) as session:
            session.run(VECTOR_INDEX_CYPHER).consume()
    except Exception as exc:
        raise RuntimeError(f"Failed to create vector index: {exc}") from exc


def read_csv_safe(path: Path) -> pd.DataFrame:
    """Read a CSV defensively and fail clearly if the file is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required CSV not found: {path}")

    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to read CSV {path}: {exc}") from exc


def clean_movies(df: pd.DataFrame) -> pd.DataFrame:
    """Clean movies.csv for Neo4j ingestion."""
    required_cols = [
        "movie_id",
        "title",
        "overview",
        "release_date",
        "vote_average",
        "vote_count",
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"movies.csv missing columns: {', '.join(missing)}")

    cleaned = df[required_cols].copy()
    cleaned["movie_id"] = cleaned["movie_id"].apply(safe_int)
    cleaned["title"] = cleaned["title"].apply(clean_text)
    cleaned["overview"] = cleaned["overview"].apply(clean_text)
    cleaned["release_date"] = cleaned["release_date"].apply(clean_text)
    cleaned["vote_average"] = cleaned["vote_average"].apply(safe_float)
    cleaned["vote_count"] = cleaned["vote_count"].apply(safe_int)

    cleaned = cleaned.dropna(subset=["movie_id"])
    cleaned["movie_id"] = cleaned["movie_id"].astype(int)
    cleaned = cleaned.drop_duplicates(subset=["movie_id"]).reset_index(drop=True)
    return cleaned


def clean_people(df: pd.DataFrame) -> pd.DataFrame:
    """Clean people.csv for Neo4j ingestion."""
    required_cols = ["person_id", "name"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"people.csv missing columns: {', '.join(missing)}")

    cleaned = df[required_cols].copy()
    cleaned["person_id"] = cleaned["person_id"].apply(safe_int)
    cleaned["name"] = cleaned["name"].apply(clean_text)

    cleaned = cleaned.dropna(subset=["person_id"])
    cleaned = cleaned[cleaned["name"] != ""]
    cleaned["person_id"] = cleaned["person_id"].astype(int)
    cleaned = cleaned.drop_duplicates(subset=["person_id"]).reset_index(drop=True)
    return cleaned


def clean_genres(df: pd.DataFrame) -> pd.DataFrame:
    """Clean genres.csv for Neo4j ingestion."""
    required_cols = ["genre_id", "name"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"genres.csv missing columns: {', '.join(missing)}")

    cleaned = df[required_cols].copy()
    cleaned["genre_id"] = cleaned["genre_id"].apply(safe_int)
    cleaned["name"] = cleaned["name"].apply(clean_text)

    cleaned = cleaned.dropna(subset=["genre_id"])
    cleaned = cleaned[cleaned["name"] != ""]
    cleaned["genre_id"] = cleaned["genre_id"].astype(int)
    cleaned = cleaned.drop_duplicates(subset=["genre_id"]).reset_index(drop=True)
    return cleaned


def clean_keywords(df: pd.DataFrame) -> pd.DataFrame:
    """Clean keywords.csv for Neo4j ingestion."""
    required_cols = ["keyword_id", "name"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"keywords.csv missing columns: {', '.join(missing)}")

    cleaned = df[required_cols].copy()
    cleaned["keyword_id"] = cleaned["keyword_id"].apply(safe_int)
    cleaned["name"] = cleaned["name"].apply(clean_text)

    cleaned = cleaned.dropna(subset=["keyword_id"])
    cleaned = cleaned[cleaned["name"] != ""]
    cleaned["keyword_id"] = cleaned["keyword_id"].astype(int)
    cleaned = cleaned.drop_duplicates(subset=["keyword_id"]).reset_index(drop=True)
    return cleaned


def clean_relationships(df: pd.DataFrame, required_cols: Sequence[str]) -> pd.DataFrame:
    """Clean relationship CSVs and remove invalid or duplicate rows."""
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Relationship CSV missing columns: {', '.join(missing)}")

    cleaned = df[list(required_cols)].copy()
    for col in required_cols:
        cleaned[col] = cleaned[col].apply(safe_int)

    cleaned = cleaned.dropna(subset=list(required_cols))
    for col in required_cols:
        cleaned[col] = cleaned[col].astype(int)

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def chunked_records(df: pd.DataFrame, batch_size: int) -> Generator[List[Dict[str, Any]], None, None]:
    """Yield DataFrame records in fixed-size batches."""
    records = df.to_dict(orient="records")
    for start in range(0, len(records), batch_size):
        yield records[start : start + batch_size]


def run_batch_query(
    driver: Driver,
    query: str,
    records: Iterable[Dict[str, Any]],
    stage_name: str,
) -> None:
    """Run a single UNWIND batch query."""
    env = load_env()
    session_kwargs: Dict[str, Any] = {}
    if env["database"]:
        session_kwargs["database"] = env["database"]

    try:
        with driver.session(**session_kwargs) as session:
            session.run(query, rows=list(records)).consume()
    except Exception as exc:
        raise RuntimeError(f"{stage_name} failed: {exc}") from exc


def load_movie_nodes(driver: Driver, df: pd.DataFrame) -> None:
    """Load Movie nodes in batches."""
    query = """
    UNWIND $rows AS row
    MERGE (m:Movie {movie_id: row.movie_id})
    SET m.title = row.title,
        m.overview = row.overview,
        m.release_date = row.release_date,
        m.vote_average = row.vote_average,
        m.vote_count = row.vote_count
    """

    total = 0
    for batch in chunked_records(df, BATCH_SIZE):
        run_batch_query(driver, query, batch, "load_movie_nodes")
        total += len(batch)


def generate_embeddings(texts: Sequence[str]) -> List[List[float]]:
    """Generate embeddings for a batch of overview texts."""
    client = get_openai_client()
    response = client.embeddings.create(
        model=EMBEDDING_MODEL_NAME,
        input=list(texts),
    )

    embeddings: List[List[float]] = []
    for item in response.data:
        embedding = item.embedding
        if len(embedding) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Unexpected embedding dimension: {len(embedding)} (expected {EMBEDDING_DIMENSION})"
            )
        embeddings.append(embedding)
    return embeddings


def chunk_records(records: Sequence[Dict[str, Any]], batch_size: int) -> Generator[List[Dict[str, Any]], None, None]:
    """Yield plain record batches."""
    for start in range(0, len(records), batch_size):
        yield list(records[start : start + batch_size])


def populate_movie_overview_embeddings(driver: Driver) -> None:
    """Backfill overview_embedding on Movie nodes using OpenAI embeddings."""
    env = load_env()
    session_kwargs: Dict[str, Any] = {}
    if env["database"]:
        session_kwargs["database"] = env["database"]

    fetch_query = """
    MATCH (m:Movie)
    OPTIONAL MATCH (m)-[:IN_GENRE]->(g:Genre)
    OPTIONAL MATCH (m)-[:HAS_KEYWORD]->(k:Keyword)
    WITH
      m,
      collect(DISTINCT g.name) AS genres,
      collect(DISTINCT k.name) AS keywords
    WITH
      m,
      [genre IN genres WHERE genre IS NOT NULL AND trim(genre) <> ''] AS genre_names,
      [keyword IN keywords WHERE keyword IS NOT NULL AND trim(keyword) <> ''] AS keyword_names
    WITH
      m,
      genre_names,
      keyword_names,
      trim(
        coalesce(m.title, '') + ' ' +
        coalesce(m.overview, '') + ' ' +
        coalesce(m.plot, '') + ' ' +
        coalesce(reduce(acc = '', genre IN genre_names | acc + CASE WHEN acc = '' THEN genre ELSE ' ' + genre END), '') + ' ' +
        coalesce(reduce(acc = '', keyword IN keyword_names | acc + CASE WHEN acc = '' THEN keyword ELSE ' ' + keyword END), '')
      ) AS text_for_embedding
    WHERE text_for_embedding <> ''
      AND (
        m.text_for_embedding IS NULL
        OR m.text_for_embedding <> text_for_embedding
        OR m.overview_embedding IS NULL
        OR size(m.overview_embedding) <> $dimension
      )
    RETURN
      m.movie_id AS movie_id,
      text_for_embedding
    ORDER BY m.movie_id
    """
    update_query = """
    UNWIND $rows AS row
    MATCH (m:Movie {movie_id: row.movie_id})
    SET m.text_for_embedding = row.text_for_embedding,
        m.overview_embedding = row.overview_embedding
    """

    try:
        with driver.session(**session_kwargs) as session:
            records = [
                record.data()
                for record in session.run(fetch_query, dimension=EMBEDDING_DIMENSION)
            ]
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch movies for embedding backfill: {exc}") from exc

    if not records:
        return

    total = 0
    for batch in chunk_records(records, EMBEDDING_BATCH_SIZE):
        texts_for_embedding = [clean_text(row["text_for_embedding"]) for row in batch]
        embeddings = generate_embeddings(texts_for_embedding)
        rows = []
        for row, embedding in zip(batch, embeddings):
            rows.append(
                {
                    "movie_id": row["movie_id"],
                    "text_for_embedding": row["text_for_embedding"],
                    "overview_embedding": embedding,
                }
            )
        run_batch_query(driver, update_query, rows, "populate_movie_overview_embeddings")
        total += len(rows)


def load_person_nodes(driver: Driver, df: pd.DataFrame) -> None:
    """Load Person nodes in batches."""
    query = """
    UNWIND $rows AS row
    MERGE (p:Person {person_id: row.person_id})
    SET p.name = row.name
    """

    total = 0
    for batch in chunked_records(df, BATCH_SIZE):
        run_batch_query(driver, query, batch, "load_person_nodes")
        total += len(batch)


def load_genre_nodes(driver: Driver, df: pd.DataFrame) -> None:
    """Load Genre nodes in batches."""
    query = """
    UNWIND $rows AS row
    MERGE (g:Genre {genre_id: row.genre_id})
    SET g.name = row.name
    """

    total = 0
    for batch in chunked_records(df, BATCH_SIZE):
        run_batch_query(driver, query, batch, "load_genre_nodes")
        total += len(batch)


def load_keyword_nodes(driver: Driver, df: pd.DataFrame) -> None:
    """Load Keyword nodes in batches."""
    query = """
    UNWIND $rows AS row
    MERGE (k:Keyword {keyword_id: row.keyword_id})
    SET k.name = row.name
    """

    total = 0
    for batch in chunked_records(df, BATCH_SIZE):
        run_batch_query(driver, query, batch, "load_keyword_nodes")
        total += len(batch)


def load_acted_in(driver: Driver, df: pd.DataFrame) -> None:
    """Load ACTED_IN relationships in batches."""
    query = """
    UNWIND $rows AS row
    MATCH (p:Person {person_id: row.person_id})
    MATCH (m:Movie {movie_id: row.movie_id})
    MERGE (p)-[:ACTED_IN]->(m)
    """

    total = 0
    for batch in chunked_records(df, BATCH_SIZE):
        run_batch_query(driver, query, batch, "load_acted_in")
        total += len(batch)


def load_directed_by(driver: Driver, df: pd.DataFrame) -> None:
    """Load DIRECTED relationships in batches."""
    query = """
    UNWIND $rows AS row
    MATCH (p:Person {person_id: row.person_id})
    MATCH (m:Movie {movie_id: row.movie_id})
    MERGE (p)-[:DIRECTED]->(m)
    """

    total = 0
    for batch in chunked_records(df, BATCH_SIZE):
        run_batch_query(driver, query, batch, "load_directed_by")
        total += len(batch)


def load_movie_genres(driver: Driver, df: pd.DataFrame) -> None:
    """Load IN_GENRE relationships in batches."""
    query = """
    UNWIND $rows AS row
    MATCH (m:Movie {movie_id: row.movie_id})
    MATCH (g:Genre {genre_id: row.genre_id})
    MERGE (m)-[:IN_GENRE]->(g)
    """

    total = 0
    for batch in chunked_records(df, BATCH_SIZE):
        run_batch_query(driver, query, batch, "load_movie_genres")
        total += len(batch)


def load_movie_keywords(driver: Driver, df: pd.DataFrame) -> None:
    """Load HAS_KEYWORD relationships in batches."""
    query = """
    UNWIND $rows AS row
    MATCH (m:Movie {movie_id: row.movie_id})
    MATCH (k:Keyword {keyword_id: row.keyword_id})
    MERGE (m)-[:HAS_KEYWORD]->(k)
    """

    total = 0
    for batch in chunked_records(df, BATCH_SIZE):
        run_batch_query(driver, query, batch, "load_movie_keywords")
        total += len(batch)


def print_graph_summary(driver: Driver) -> None:
    """Print a compact graph summary after loading."""
    env = load_env()
    session_kwargs: Dict[str, Any] = {}
    if env["database"]:
        session_kwargs["database"] = env["database"]

    summary_queries = {
        "Movie": "MATCH (n:Movie) RETURN count(n) AS count",
        "Person": "MATCH (n:Person) RETURN count(n) AS count",
        "Genre": "MATCH (n:Genre) RETURN count(n) AS count",
        "Keyword": "MATCH (n:Keyword) RETURN count(n) AS count",
        "ACTED_IN": "MATCH ()-[r:ACTED_IN]->() RETURN count(r) AS count",
        "DIRECTED": "MATCH ()-[r:DIRECTED]->() RETURN count(r) AS count",
        "IN_GENRE": "MATCH ()-[r:IN_GENRE]->() RETURN count(r) AS count",
        "HAS_KEYWORD": "MATCH ()-[r:HAS_KEYWORD]->() RETURN count(r) AS count",
    }

    try:
        with driver.session(**session_kwargs) as session:
            for name, query in summary_queries.items():
                session.run(query).single()["count"]
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch graph summary: {exc}") from exc


def main() -> None:
    """Load processed CSVs into Neo4j using batched UNWIND queries."""
    driver: Optional[Driver] = None

    try:
        movies_df = clean_movies(read_csv_safe(MOVIES_CSV))
        people_df = clean_people(read_csv_safe(PEOPLE_CSV))
        genres_df = clean_genres(read_csv_safe(GENRES_CSV))
        keywords_df = clean_keywords(read_csv_safe(KEYWORDS_CSV))
        acted_in_df = clean_relationships(read_csv_safe(ACTED_IN_CSV), ["person_id", "movie_id"])
        directed_by_df = clean_relationships(
            read_csv_safe(DIRECTED_BY_CSV), ["person_id", "movie_id"]
        )
        movie_genres_df = clean_relationships(
            read_csv_safe(MOVIE_GENRES_CSV), ["movie_id", "genre_id"]
        )
        movie_keywords_df = clean_relationships(
            read_csv_safe(MOVIE_KEYWORDS_CSV), ["movie_id", "keyword_id"]
        )

        driver = get_driver()

        create_constraints(driver)
        create_vector_index(driver)

        load_movie_nodes(driver, movies_df)
        load_person_nodes(driver, people_df)
        load_genre_nodes(driver, genres_df)
        load_keyword_nodes(driver, keywords_df)

        load_acted_in(driver, acted_in_df)
        load_directed_by(driver, directed_by_df)
        load_movie_genres(driver, movie_genres_df)
        load_movie_keywords(driver, movie_keywords_df)
        populate_movie_overview_embeddings(driver)

        print_graph_summary(driver)

    except FileNotFoundError:
        pass
    except Exception:
        pass
    finally:
        if driver is not None:
            driver.close()


if __name__ == "__main__":
    main()
