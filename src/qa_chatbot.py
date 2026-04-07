import atexit
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase
from openai import OpenAI

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI
from query_router import build_query_route, extract_reference_movie

try:
    from langchain_neo4j import GraphCypherQAChain
    from langchain_neo4j.graphs.graph_document import GraphDocument
    from langchain_neo4j.graphs.graph_store import GraphStore
except ImportError:
    from langchain_community.chains.graph_qa.cypher import GraphCypherQAChain
    from langchain_community.graphs.graph_document import GraphDocument
    from langchain_community.graphs.graph_store import GraphStore


BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
DEFAULT_MODEL_NAME = "gpt-4o-mini"
DEFAULT_LIMIT = 10
EMBEDDING_MODEL_NAME = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
VECTOR_INDEX_NAME = "movie_overview_embedding_index"

GRAPH_SCHEMA = """
Nodes:
- (:Movie {movie_id, title, overview, text_for_embedding, overview_embedding, release_date, vote_average, vote_count})
- (:Person {person_id, name})
- (:Genre {genre_id, name})
- (:Keyword {keyword_id, name})

Relationships:
- (:Person)-[:ACTED_IN]->(:Movie)
- (:Person)-[:DIRECTED]->(:Movie)
- (:Movie)-[:IN_GENRE]->(:Genre)
- (:Movie)-[:HAS_KEYWORD]->(:Keyword)
""".strip()

STRUCTURED_SCHEMA: Dict[str, Any] = {
    "node_props": {
        "Movie": [
            {"property": "movie_id", "type": "INTEGER"},
            {"property": "title", "type": "STRING"},
            {"property": "overview", "type": "STRING"},
            {"property": "text_for_embedding", "type": "STRING"},
            {"property": "overview_embedding", "type": "LIST<FLOAT>"},
            {"property": "release_date", "type": "STRING"},
            {"property": "vote_average", "type": "FLOAT"},
            {"property": "vote_count", "type": "INTEGER"},
        ],
        "Person": [
            {"property": "person_id", "type": "INTEGER"},
            {"property": "name", "type": "STRING"},
        ],
        "Genre": [
            {"property": "genre_id", "type": "INTEGER"},
            {"property": "name", "type": "STRING"},
        ],
        "Keyword": [
            {"property": "keyword_id", "type": "INTEGER"},
            {"property": "name", "type": "STRING"},
        ],
    },
    "rel_props": {},
    "relationships": [
        {"start": "Person", "type": "ACTED_IN", "end": "Movie"},
        {"start": "Person", "type": "DIRECTED", "end": "Movie"},
        {"start": "Movie", "type": "IN_GENRE", "end": "Genre"},
        {"start": "Movie", "type": "HAS_KEYWORD", "end": "Keyword"},
    ],
}

GRAPH: Optional["SimpleNeo4jGraph"] = None
LLM: Optional[ChatOpenAI] = None
CYPHER_CHAIN: Optional[GraphCypherQAChain] = None
NEO4J_DRIVER: Optional[Driver] = None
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


class SimpleNeo4jGraph(GraphStore):
    """Minimal graph wrapper for GraphCypherQAChain."""

    def __init__(self, driver: Driver, database: Optional[str] = None) -> None:
        self._driver = driver
        self._database = database or None
        self._enhanced_schema = False
        self.schema = GRAPH_SCHEMA
        self.structured_schema = STRUCTURED_SCHEMA

    @property
    def get_schema(self) -> str:
        return self.schema

    @property
    def get_structured_schema(self) -> Dict[str, Any]:
        return self.structured_schema

    def query(self, query: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        query_params = params or {}
        if self._database:
            result = self._driver.execute_query(
                query,
                parameters_=query_params,
                database_=self._database,
            )
        else:
            result = self._driver.execute_query(query, parameters_=query_params)
        return [record.data() for record in result.records]

    def refresh_schema(self) -> None:
        """Refresh the static schema."""
        self.schema = GRAPH_SCHEMA
        self.structured_schema = STRUCTURED_SCHEMA

    def add_graph_documents(
        self, graph_documents: List[GraphDocument], include_source: bool = False
    ) -> None:
        """Graph writes are not supported in this chatbot."""
        raise NotImplementedError("add_graph_documents is not supported in this project.")


def clean_text(value: Any) -> str:
    """Normalize text inputs safely."""
    if value is None:
        return ""
    return str(value).strip()


def load_env() -> Dict[str, str]:
    """Load required environment variables from .env."""
    load_dotenv(dotenv_path=ENV_PATH)
    config = {
        "NEO4J_URI": clean_text(os.getenv("NEO4J_URI", "")),
        "NEO4J_USERNAME": clean_text(os.getenv("NEO4J_USERNAME", "")),
        "NEO4J_PASSWORD": clean_text(os.getenv("NEO4J_PASSWORD", "")),
        "NEO4J_DATABASE": clean_text(os.getenv("NEO4J_DATABASE", "")),
        "OPENAI_API_KEY": clean_text(os.getenv("OPENAI_API_KEY", "")),
    }
    required_keys = ["NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "OPENAI_API_KEY"]
    missing = [key for key in required_keys if not config[key]]
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")
    return config


def init_neo4j_graph() -> SimpleNeo4jGraph:
    """Initialize Neo4j driver and graph wrapper."""
    global GRAPH, NEO4J_DRIVER

    if GRAPH is not None and NEO4J_DRIVER is not None:
        return GRAPH

    config = load_env()
    driver = GraphDatabase.driver(
        config["NEO4J_URI"],
        auth=(config["NEO4J_USERNAME"], config["NEO4J_PASSWORD"]),
    )
    driver.verify_connectivity()

    graph = SimpleNeo4jGraph(driver=driver, database=config["NEO4J_DATABASE"] or None)
    NEO4J_DRIVER = driver
    GRAPH = graph
    return graph


def init_llm() -> ChatOpenAI:
    """Initialize the OpenAI chat model."""
    global LLM

    if LLM is not None:
        return LLM

    load_env()
    LLM = ChatOpenAI(model=DEFAULT_MODEL_NAME, temperature=0)
    return LLM


def init_openai_client() -> OpenAI:
    """Initialize the OpenAI client for embeddings."""
    global OPENAI_CLIENT

    if OPENAI_CLIENT is not None:
        return OPENAI_CLIENT

    config = load_env()
    OPENAI_CLIENT = OpenAI(api_key=config["OPENAI_API_KEY"])
    return OPENAI_CLIENT


def ensure_vector_index() -> None:
    """Ensure the Movie overview vector index exists before similarity search."""
    graph = init_neo4j_graph()
    graph.query(VECTOR_INDEX_CYPHER)


def get_embedding(text: str) -> List[float]:
    """Generate an embedding vector for the given text."""
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Cannot generate embedding from empty text.")

    client = init_openai_client()
    response = client.embeddings.create(
        model=EMBEDDING_MODEL_NAME,
        input=cleaned,
    )
    embedding = response.data[0].embedding
    if len(embedding) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Unexpected embedding dimension: {len(embedding)} (expected {EMBEDDING_DIMENSION})"
        )
    return embedding


def get_cypher_chain() -> GraphCypherQAChain:
    """Create the text-to-Cypher chain once."""
    global CYPHER_CHAIN

    if CYPHER_CHAIN is not None:
        return CYPHER_CHAIN

    graph = init_neo4j_graph()
    llm = init_llm()

    cypher_prompt = PromptTemplate(
        input_variables=["schema", "question"],
        template="""
You are a Neo4j Cypher expert.
Generate a single read-only Cypher query for the user's question.

Rules:
- Output only Cypher.
- Do not add explanations.
- Do not use markdown fences.
- Use only the schema below.
- Never use labels, relationships, or properties outside the schema.
- Prefer returning movie title and overview when relevant.
- Use LIMIT 10 unless a smaller limit is clearly required.
- Use ORDER BY m.vote_average DESC when ranking movies is helpful.
- For person or movie name matching, prefer case-insensitive partial matching with toLower(...) CONTAINS toLower(...).
- Never write data. Do not use CREATE, MERGE, DELETE, SET, REMOVE, DROP, CALL db.*, or APOC.

Schema:
{schema}

Question:
{question}
""".strip(),
    )

    qa_prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
Answer the question using only the provided context.

Context:
{context}

Question:
{question}
""".strip(),
    )

    try:
        CYPHER_CHAIN = GraphCypherQAChain.from_llm(
            llm=llm,
            graph=graph,
            cypher_prompt=cypher_prompt,
            qa_prompt=qa_prompt,
            top_k=DEFAULT_LIMIT,
            return_intermediate_steps=True,
            return_direct=False,
            verbose=False,
            allow_dangerous_requests=True,
        )
    except TypeError:
        CYPHER_CHAIN = GraphCypherQAChain.from_llm(
            llm=llm,
            graph=graph,
            cypher_prompt=cypher_prompt,
            qa_prompt=qa_prompt,
            top_k=DEFAULT_LIMIT,
            return_intermediate_steps=True,
            return_direct=False,
            verbose=False,
        )
    return CYPHER_CHAIN


def normalize_question_for_graph(question: str) -> str:
    """Normalize Korean entity mentions into graph-friendly English terms."""
    llm = init_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You rewrite user questions for an English TMDB-style graph database.

Rules:
- Preserve the user's intent exactly.
- Translate Korean person names, movie titles, genres, and keywords into the most likely English TMDB form.
- Keep the output as a single plain sentence.
- Do not explain anything.
- If translation is uncertain, keep the original text.
""".strip(),
            ),
            ("human", "Question: {question}"),
        ]
    )
    response = llm.invoke(prompt.format_messages(question=clean_text(question)))
    normalized = clean_text(response.content)
    return normalized or clean_text(question)


def map_movie_title_to_english(title: str) -> str:
    """Normalize a movie title into the most likely English TMDB-style title."""
    cleaned = clean_text(title)
    if not cleaned:
        return ""

    llm = init_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You normalize movie titles for an English TMDB-style database.

Rules:
- Return only the most likely English movie title.
- Do not add quotes, explanations, years, or extra text.
- If the input is already an English title, keep it.
- If you are uncertain, return the original input unchanged.
""".strip(),
            ),
            ("human", "Movie title: {title}"),
        ]
    )
    response = llm.invoke(prompt.format_messages(title=cleaned))
    normalized = clean_text(response.content)
    return normalized or cleaned


def get_reference_movie(movie_title: str) -> Dict[str, Any]:
    """Fetch the reference movie metadata used for vector similarity."""
    graph = init_neo4j_graph()
    query = """
MATCH (m:Movie)
WHERE toLower(m.title) CONTAINS toLower($movie_title)
RETURN
    m.movie_id AS movie_id,
    m.title AS title,
    m.overview AS overview,
    m.text_for_embedding AS text_for_embedding
ORDER BY size(m.title) ASC, m.vote_count DESC
LIMIT 1
""".strip()
    records = graph.query(query, {"movie_title": clean_text(movie_title)})
    if not records:
        raise ValueError(f"Reference movie not found: {movie_title}")

    movie = records[0]
    text_for_embedding = clean_text(movie.get("text_for_embedding"))
    if not text_for_embedding:
        raise ValueError(f"Reference movie text_for_embedding is empty: {movie.get('title')}")
    return movie


def generate_vector_search_cypher(
    semantic_query: str,
    structured_filters: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Generate a vector or hybrid search query from a semantic query."""
    reference_movie_id: Optional[int] = None
    embedding_source_text = clean_text(semantic_query)

    reference_movie = extract_reference_movie(semantic_query)
    if reference_movie:
        mapped_movie_title = map_movie_title_to_english(reference_movie)
        try:
            matched_movie = get_reference_movie(mapped_movie_title)
            reference_movie_id = matched_movie["movie_id"]
            embedding_source_text = clean_text(matched_movie["text_for_embedding"])
        except Exception:
            pass

    query_embedding = get_embedding(embedding_source_text)

    filters = structured_filters or {}
    limit = filters.get("limit") or DEFAULT_LIMIT
    candidate_limit = max(limit * 5, 50)
    genres = [clean_text(genre).lower() for genre in filters.get("genres", []) if clean_text(genre)]

    cypher = f"""
WITH $query_embedding AS queryEmbedding
CALL db.index.vector.queryNodes(
  '{VECTOR_INDEX_NAME}',
  $candidate_limit,
  queryEmbedding
) YIELD node, score
WHERE ($reference_movie_id IS NULL OR node.movie_id <> $reference_movie_id)
  AND ($year IS NULL OR substring(coalesce(node.release_date, ''), 0, 4) = toString($year))
  AND ($year_from IS NULL OR substring(coalesce(node.release_date, ''), 0, 4) >= toString($year_from))
  AND ($year_to IS NULL OR substring(coalesce(node.release_date, ''), 0, 4) <= toString($year_to))
  AND (
    $min_vote_average IS NULL
    OR coalesce(node.vote_average, 0.0) >= $min_vote_average
  )
  AND (
    $director_name IS NULL
    OR EXISTS {{
      MATCH (p:Person)-[:DIRECTED]->(node)
      WHERE toLower(p.name) CONTAINS toLower($director_name)
    }}
  )
  AND (
    $actor_name IS NULL
    OR EXISTS {{
      MATCH (p:Person)-[:ACTED_IN]->(node)
      WHERE toLower(p.name) CONTAINS toLower($actor_name)
    }}
  )
WITH node, score
OPTIONAL MATCH (node)-[:IN_GENRE]->(g:Genre)
WITH node, score, collect(DISTINCT toLower(g.name)) AS genre_names
WHERE size($genres) = 0 OR any(genre IN genre_names WHERE genre IN $genres)
RETURN
  node.title AS title,
  node.overview AS overview,
  node.release_date AS release_date,
  node.vote_average AS vote_average,
  score
ORDER BY score DESC, vote_average DESC
LIMIT $limit
""".strip()
    params = {
        "query_embedding": query_embedding,
        "candidate_limit": candidate_limit,
        "reference_movie_id": reference_movie_id,
        "year": filters.get("year"),
        "year_from": filters.get("year_from"),
        "year_to": filters.get("year_to"),
        "min_vote_average": filters.get("min_vote_average"),
        "director_name": filters.get("director_name"),
        "actor_name": filters.get("actor_name"),
        "genres": genres,
        "limit": limit,
    }
    return cypher, params


def extract_cypher_from_intermediate_steps(steps: Any) -> str:
    """Pull the generated Cypher from chain intermediate steps."""
    if isinstance(steps, list):
        for step in steps:
            if isinstance(step, dict):
                for key in ("query", "cypher", "generated_cypher"):
                    value = step.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()
    if isinstance(steps, dict):
        for key in ("query", "cypher", "generated_cypher"):
            value = steps.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def sanitize_cypher(cypher: str) -> str:
    """Clean up and validate the generated Cypher."""
    cleaned = cypher.strip().strip("`").strip()
    if cleaned.lower().startswith("cypher"):
        cleaned = cleaned[6:].strip()

    upper = cleaned.upper()
    forbidden = [
        "CREATE ",
        "MERGE ",
        "DELETE ",
        "DETACH ",
        "SET ",
        "REMOVE ",
        "DROP ",
        "APOC.",
        "DB.",
    ]
    if any(token in upper for token in forbidden):
        raise ValueError("Generated Cypher is not read-only.")

    if "LIMIT" not in upper:
        cleaned = f"{cleaned}\nLIMIT {DEFAULT_LIMIT}"
    return cleaned


def generate_cypher(question: str) -> Tuple[str, Dict[str, Any]]:
    """Generate Cypher and parameters from a natural-language question."""
    chain = get_cypher_chain()
    cleaned_question = clean_text(question)
    normalized_question = normalize_question_for_graph(cleaned_question)
    route_info = build_query_route(cleaned_question)
    route = route_info["route"]

    if route in {"vector", "hybrid"}:
        cypher, params = generate_vector_search_cypher(
            semantic_query=route_info["semantic_query"],
            structured_filters=route_info["structured_filters"] if route == "hybrid" else {},
        )
        return cypher, params

    cypher_generation_chain = getattr(chain, "cypher_generation_chain", None)
    cypher = ""

    if cypher_generation_chain is not None:
        try:
            generated = cypher_generation_chain.invoke(
                {"question": normalized_question, "schema": chain.graph_schema}
            )
            if isinstance(generated, dict):
                cypher = clean_text(
                    generated.get("text") or generated.get("query") or generated.get("result")
                )
            else:
                cypher = clean_text(generated)
        except Exception:
            cypher = ""

    if not cypher:
        try:
            result = chain.invoke({"query": normalized_question})
            cypher = extract_cypher_from_intermediate_steps(result.get("intermediate_steps"))
        except Exception:
            raise

    if not cypher:
        raise ValueError("Cypher generation failed.")

    sanitized = sanitize_cypher(cypher)
    return sanitized, {}


def run_cypher_query(cypher: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Execute a Cypher query against Neo4j."""
    graph = init_neo4j_graph()
    return graph.query(cypher, params)


def build_context_from_result(records: List[Dict[str, Any]]) -> str:
    """Convert Neo4j records into answer-generation context."""
    if not records:
        return ""

    lines: List[str] = []
    for index, record in enumerate(records[:DEFAULT_LIMIT], start=1):
        parts: List[str] = [f"결과 {index}"]
        for key, value in record.items():
            if value is None:
                continue
            text = clean_text(value)
            if not text:
                continue
            parts.append(f"{key}: {text}")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def generate_answer(question: str, context: str) -> str:
    """Generate a Korean answer grounded only in graph context."""
    llm = init_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
너는 영화 그래프 DB 기반 질의응답 챗봇이다.
반드시 제공된 context만 사용해서 답변해라.
없는 정보를 지어내지 마라.
답변은 한국어로, 간결하지만 자연스럽게 작성해라.
similarity 추천 결과라면 score를 유사도 점수로 해석해서, 점수가 높은 영화부터 추천 이유를 자연스럽게 설명해라.
""".strip(),
            ),
            (
                "human",
                """
질문:
{question}

Context:
{context}
""".strip(),
            ),
        ]
    )
    response = llm.invoke(prompt.format_messages(question=clean_text(question), context=context))
    return clean_text(response.content)


def chat_pipeline(message: str, history: Optional[List[Dict[str, Any]]] = None) -> str:
    """Run the full query-routing movie QA pipeline for one user message."""
    question = clean_text(message)
    if not question:
        return "질문을 입력해 주세요"

    try:
        cypher, params = generate_cypher(question)
    except Exception:
        return "질문을 이해하지 못했습니다"

    try:
        records = run_cypher_query(cypher, params)
    except Exception:
        return "질문을 이해하지 못했습니다"

    if not records:
        return "조건에 맞는 영화를 찾지 못했습니다"

    context = build_context_from_result(records)
    if not context:
        return "조건에 맞는 영화를 찾지 못했습니다"

    try:
        answer = generate_answer(question, context)
        return answer or "조건에 맞는 영화를 찾지 못했습니다"
    except Exception:
        return "질문을 이해하지 못했습니다"


def close_resources() -> None:
    """Close open Neo4j resources on shutdown."""
    global GRAPH, NEO4J_DRIVER

    try:
        if GRAPH is not None and hasattr(GRAPH, "close"):
            GRAPH.close()
    except Exception:
        pass

    try:
        if NEO4J_DRIVER is not None:
            NEO4J_DRIVER.close()
    except Exception:
        pass


def launch_gradio() -> None:
    """Launch the Gradio chat interface."""
    init_neo4j_graph()
    ensure_vector_index()
    init_llm()
    init_openai_client()
    get_cypher_chain()

    demo = gr.ChatInterface(
        fn=chat_pipeline,
        title="Movie Graph + Vector QA Chatbot",
        description="명시적 조건은 graph search, 의미 기반 추천은 vector search, 둘 다 있으면 hybrid search로 처리합니다.",
    )
    demo.launch()


atexit.register(close_resources)


if __name__ == "__main__":
    launch_gradio()
