# Movie QA Chatbot

TMDB 5000 Movie Dataset을 전처리해서 Neo4j 그래프로 적재하고, OpenAI LLM, Neo4j vector index, query router를 이용해 영화 질의응답을 수행하는 프로젝트입니다.

사용 데이터: [TMDB 5000 Movie Dataset (Kaggle)](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata?resource=download)

## 아키텍처 구조도

![DB Architecture](assets/architecture.svg)
Neo4j 그래프 스키마와 Movie 중심의 관계 구조, 그리고 vector index 구성을 보여줍니다.

## 파이프라인 구조도

![Pipeline](assets/pipeline.svg)
원본 데이터 전처리부터 Neo4j 적재, query routing, graph/vector 기반 질의응답까지의 전체 처리 흐름을 보여줍니다.

## 데모 화면

### Demo 1

![Demo 1](assets/demo1.png)
챗봇 UI에서 영화 질의를 입력하고 추천 결과를 확인하는 기본 사용 예시입니다.

### Demo 2

![Demo 2](assets/demo2.png)
의미 기반 추천 질문에 대해 vector search 결과가 반환되는 예시 화면입니다.

### Demo 3

![Demo 3](assets/demo3.png)
구조적 조건과 의미 조건이 함께 적용된 hybrid 검색 결과를 보여주는 예시입니다.

## 프로젝트 구조

```text
movie-qa-chatbot/
├── data/
│   ├── raw/
│   │   ├── tmdb_5000_movies.csv
│   │   └── tmdb_5000_credits.csv
│   └── processed/
├── src/
│   ├── preprocess.py
│   ├── load_neo4j.py
│   ├── qa_chatbot.py
│   └── query_router.py
├── .env
├── requirements.txt
└── README.md
```

## 기능

- `src/preprocess.py`
  - TMDB 원본 CSV를 읽어 Neo4j 적재용 CSV 8개를 생성합니다.
- `src/load_neo4j.py`
  - 전처리 결과 CSV를 Neo4j에 배치 적재하고 `Movie.text_for_embedding`, `Movie.overview_embedding`, vector index를 준비합니다.
- `src/qa_chatbot.py`
  - query router 결과에 따라 graph search, vector search, hybrid search를 실행하고 답변을 생성합니다.
- `src/query_router.py`
  - 질문에서 structured condition과 semantic condition을 감지하고 `graph`, `vector`, `hybrid` 중 하나로 라우팅합니다.

## 설치

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 환경 변수

프로젝트 루트의 `.env` 파일에 아래 값을 설정합니다.

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j
OPENAI_API_KEY=your_openai_api_key
```

`NEO4J_DATABASE`는 선택값이지만, Aura나 커스텀 DB 이름을 쓰는 경우 설정하는 편이 안전합니다.

## 실행 순서

### 1. 전처리

```bash
python src/preprocess.py
```

생성 파일:

- `data/processed/movies.csv`
- `data/processed/people.csv`
- `data/processed/genres.csv`
- `data/processed/keywords.csv`
- `data/processed/acted_in.csv`
- `data/processed/directed_by.csv`
- `data/processed/movie_genres.csv`
- `data/processed/movie_keywords.csv`

### 2. Neo4j 적재

```bash
python src/load_neo4j.py
```

동작:

- Neo4j 연결 확인
- unique constraint 생성
- vector index 생성
- 노드 적재
- 관계 적재
- `Movie.text_for_embedding` 생성
- `Movie.overview_embedding` 백필
- 적재 결과 summary 출력

### 3. 챗봇 실행

```bash
python src/qa_chatbot.py
```

Gradio UI가 실행되면 브라우저에서 질문할 수 있습니다.

## 검색 구조

- structured query
  - 연도, 개봉 시기, 감독, 배우, 장르, 평점, 시리즈, 개수, 정렬 같은 명시적 조건은 graph search로 처리합니다.
- semantic query
  - `~같은`, `비슷한`, `느낌`, `분위기`, `여운`, `우울한`, `잔잔한`, `반전`, `긴장감` 같은 추상적 조건은 vector search로 처리합니다.
- hybrid query
  - semantic query와 structured condition이 함께 있으면 vector search 결과에 structured filter를 적용합니다.

## 그래프 스키마

노드:

- `(:Movie {movie_id, title, overview, text_for_embedding, overview_embedding, release_date, vote_average, vote_count})`
- `(:Person {person_id, name})`
- `(:Genre {genre_id, name})`
- `(:Keyword {keyword_id, name})`

관계:

- `(:Person)-[:ACTED_IN]->(:Movie)`
- `(:Person)-[:DIRECTED]->(:Movie)`
- `(:Movie)-[:IN_GENRE]->(:Genre)`
- `(:Movie)-[:HAS_KEYWORD]->(:Keyword)`

## 임베딩

- 임베딩 모델: `text-embedding-3-small`
- 차원 수: `1536`
- 저장 속성: `Movie.overview_embedding`
- 검색용 텍스트: `Movie.text_for_embedding`

`Movie.text_for_embedding`은 아래 텍스트를 합쳐 생성합니다.

- `title`
- `overview`
- `plot`가 있으면 `plot`
- 연결된 `Genre.name`
- 연결된 `Keyword.name`

Neo4j vector index:

```cypher
CREATE VECTOR INDEX movie_overview_embedding_index IF NOT EXISTS
FOR (m:Movie)
ON (m.overview_embedding)
OPTIONS {
  indexConfig: {
    `vector.dimensions`: 1536,
    `vector.similarity_function`: 'cosine'
  }
}
```

## 예시 질문

- `크리스토퍼 놀란이 감독한 영화 알려줘`
- `SF 장르 영화 추천해줘`
- `레오나르도 디카프리오가 출연한 영화는 뭐야?`
- `평점이 높은 액션 영화 알려줘`
- `인터스텔라 같은 영화 추천해줘`
- `잔잔하고 여운이 남는 영화 추천해줘`
- `2010년 이후에 개봉한 우울한 SF 영화 추천해줘`

## 주의 사항

- `data/raw/` 아래에 TMDB CSV 두 파일이 있어야 합니다.
- Neo4j 서버가 실행 중이어야 합니다.
- OpenAI API 키가 유효해야 챗봇 답변 생성이 동작합니다.
- `qa_chatbot.py`는 query router로 `graph`, `vector`, `hybrid` 경로를 분기합니다.
- `비슷한 영화`류 질의는 graph score가 아니라 `overview_embedding` 기반 vector similarity로 처리합니다.
