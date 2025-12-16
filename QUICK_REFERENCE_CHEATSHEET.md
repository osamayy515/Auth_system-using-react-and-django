# Quick Reference Cheat Sheet - Generative AI & RAG Interview

## 🚀 Quick Review Before Interview

---

## RAG (Retrieval-Augmented Generation)

### Core Concepts
```
Query → Embed → Vector Search → Retrieve Top-K → Augment Prompt → LLM → Response
```

**Key Parameters:**
- `chunk_size`: 500-1000 tokens (balance context vs. specificity)
- `chunk_overlap`: 10-20% of chunk_size
- `top_k`: 3-5 documents
- `similarity_threshold`: 0.7-0.8

**Common Issues:**
- Hallucinations → Use stricter prompts, lower temperature
- Irrelevant results → Improve chunking, better embeddings
- Slow performance → Cache frequent queries, batch requests
- Context overflow → Summarize or filter retrieved docs

---

## LLMs - Quick Facts

### Model Comparison
| Model | Context | Cost (per 1M tokens) | Best For |
|-------|---------|---------------------|----------|
| GPT-4 | 8K-128K | $30-$60 | Complex reasoning |
| GPT-3.5-turbo | 4K-16K | $1-$2 | General use |
| Claude 3 | 200K | $15-$75 | Long documents |
| Llama 2 | 4K | Free (self-host) | Privacy |

### Key Parameters
```python
temperature = 0       # Deterministic (fact-based)
temperature = 0.7     # Balanced (creative)
temperature = 1.0     # Highly creative

top_p = 0.9          # Nucleus sampling
max_tokens = 500     # Response length limit
```

---

## Prompt Engineering

### Template Structure
```python
"""
[Role]: You are an expert in {domain}

[Context]: {background_information}

[Few-shot Examples]:
Input: {example1_input}
Output: {example1_output}

[Task]: {clear_instructions}

[Constraints]:
- {constraint1}
- {constraint2}

[Output Format]: {desired_format}

[Input]: {user_input}
"""
```

### Common Patterns

**Chain-of-Thought:**
```python
"Let's solve this step by step:
1. First, {step1}
2. Then, {step2}
3. Finally, {step3}"
```

**ReAct (Reasoning + Acting):**
```
Thought: What do I need to find?
Action: search("query")
Observation: {result}
Thought: Based on this...
Final Answer: {answer}
```

**Self-Consistency:**
- Generate multiple answers
- Use majority voting
- Improves accuracy 10-30%

---

## Vector Databases

### Distance Metrics
```python
# Cosine Similarity (most common for text)
similarity = dot(A, B) / (norm(A) * norm(B))
# Range: [-1, 1], higher is better

# Euclidean Distance
distance = sqrt(sum((A - B)^2))
# Range: [0, ∞], lower is better

# Dot Product (for normalized vectors)
similarity = dot(A, B)
# Range: [-1, 1], higher is better
```

### When to Use Each DB
- **Pinecone**: Production, need managed service, <100M vectors
- **Weaviate**: Need hybrid search, GraphQL, open-source
- **Qdrant**: High performance, Rust-based, 100M+ vectors
- **ChromaDB**: Development, prototyping, embedded
- **FAISS**: Research, custom solutions, not full DB

### Performance Tips
```python
# 1. Batch operations
vectorstore.add_texts(texts, batch_size=100)

# 2. Use approximate search (ANN)
index = faiss.IndexIVFFlat(quantizer, dimension, nlist=100)

# 3. Compress vectors (PQ)
index = faiss.IndexIVFPQ(quantizer, dimension, nlist, m, 8)

# 4. Filter before vector search when possible
results = vectorstore.query(
    query_vector,
    filter={"category": "tech"},  # Pre-filter
    top_k=5
)
```

---

## Embeddings

### Popular Models
```python
# General Purpose
"text-embedding-ada-002"        # OpenAI, 1536 dim, $0.0001/1K tokens
"all-MiniLM-L6-v2"             # 384 dim, fast, free
"all-mpnet-base-v2"            # 768 dim, better quality

# Domain-Specific
"allenai/scibert_scivocab"     # Scientific
"emilyalsentzer/Bio_ClinicalBERT"  # Medical
"microsoft/codebert-base"      # Code
```

### Embedding Best Practices
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

# 1. Normalize for cosine similarity
embeddings = model.encode(texts, normalize_embeddings=True)

# 2. Batch for efficiency
embeddings = model.encode(texts, batch_size=32)

# 3. Use GPU if available
model = model.to('cuda')

# 4. Different embeddings for query vs documents
query_emb = model.encode(query, prompt_name="query")
doc_emb = model.encode(docs, prompt_name="passage")
```

---

## LangChain Quick Reference

### Essential Chains
```python
# 1. LLM Chain (Basic)
from langchain.chains import LLMChain
chain = LLMChain(llm=llm, prompt=prompt)
result = chain.run(input="question")

# 2. RetrievalQA (RAG)
from langchain.chains import RetrievalQA
chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3})
)

# 3. Conversational (with memory)
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)
chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    memory=memory
)
```

### Custom Tools for Agents
```python
from langchain.tools import Tool

def my_function(query: str) -> str:
    # Your logic
    return result

tool = Tool(
    name="ToolName",
    func=my_function,
    description="When to use this tool"
)

# Use with agent
from langchain.agents import initialize_agent, AgentType
agent = initialize_agent(
    [tool],
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)
```

---

## Neo4j Cypher Quick Reference

### Common Queries
```cypher
// Create node
CREATE (n:Person {name: "John", age: 30})

// Create relationship
MATCH (a:Person {name: "John"}), (b:Company {name: "SparkAI"})
CREATE (a)-[:WORKS_AT]->(b)

// Find patterns
MATCH (p:Person)-[:WORKS_AT]->(c:Company)
WHERE c.location = "Lahore"
RETURN p.name, c.name

// Shortest path
MATCH path = shortestPath(
  (a:Person {name: "John"})-[*..5]-(b:Person {name: "Jane"})
)
RETURN path

// Degree centrality (most connected)
MATCH (n)-[r]-(m)
RETURN n, count(r) as degree
ORDER BY degree DESC
LIMIT 10

// Community detection
CALL gds.louvain.stream('myGraph')
YIELD nodeId, communityId
```

### Graph RAG Pattern
```python
# 1. Extract entities from query
entities = extract_entities(query)  # Use NER

# 2. Query graph for context
cypher = """
MATCH (e:Entity)-[r]-(connected)
WHERE e.name IN $entities
RETURN e, r, connected
LIMIT 20
"""
graph_context = graph.query(cypher, {"entities": entities})

# 3. Combine with vector search
vector_context = vectorstore.similarity_search(query, k=3)

# 4. Generate answer with both contexts
prompt = f"""
Graph context: {graph_context}
Document context: {vector_context}
Question: {query}
"""
```

---

## API Development (FastAPI)

### Complete RAG API Template
```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

app = FastAPI(title="RAG API", version="1.0")

class Query(BaseModel):
    question: str
    top_k: Optional[int] = 3
    temperature: Optional[float] = 0.0

class Response(BaseModel):
    answer: str
    sources: List[dict]
    confidence: float

# Dependency injection for auth
from fastapi import Depends, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security = HTTPBearer()

async def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    token = credentials.credentials
    # Verify token logic
    return user_id

# Rate limiting
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

# Main endpoint
@app.post("/query", response_model=Response)
@limiter.limit("10/minute")
async def query_rag(
    query: Query,
    user_id: str = Depends(verify_token)
):
    try:
        # 1. Retrieve
        docs = vectorstore.similarity_search(query.question, k=query.top_k)
        
        # 2. Generate
        context = "\n\n".join([doc.page_content for doc in docs])
        prompt = f"Context: {context}\n\nQuestion: {query.question}\nAnswer:"
        answer = llm(prompt, temperature=query.temperature)
        
        return Response(
            answer=answer,
            sources=[{"content": doc.page_content[:200]} for doc in docs],
            confidence=calculate_confidence(docs)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Health check
@app.get("/health")
async def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

---

## Docker Deployment

### Dockerfile
```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app
COPY . .

# Non-root user
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### docker-compose.yml
```yaml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - DATABASE_URL=${DATABASE_URL}
    depends_on:
      - redis
      - vectordb
    restart: unless-stopped
    
  redis:
    image: redis:alpine
    ports:
      - "6379:6379"
    
  vectordb:
    image: qdrant/qdrant
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage

volumes:
  qdrant_data:
```

---

## MLOps Essentials

### Model Versioning (MLflow)
```python
import mlflow

mlflow.set_experiment("rag-system")

with mlflow.start_run():
    # Log parameters
    mlflow.log_param("embedding_model", "all-MiniLM-L6-v2")
    mlflow.log_param("chunk_size", 1000)
    mlflow.log_param("llm_model", "gpt-3.5-turbo")
    
    # Log metrics
    mlflow.log_metric("accuracy", 0.92)
    mlflow.log_metric("avg_latency_ms", 450)
    mlflow.log_metric("cost_per_query", 0.005)
    
    # Log model
    mlflow.pyfunc.log_model("model", python_model=model)
```

### Monitoring (Prometheus)
```python
from prometheus_client import Counter, Histogram, Gauge

# Define metrics
request_count = Counter(
    'api_requests_total',
    'Total requests',
    ['endpoint', 'status']
)

request_duration = Histogram(
    'api_request_duration_seconds',
    'Request duration',
    ['endpoint']
)

llm_tokens = Counter('llm_tokens_total', 'Total LLM tokens')

# Use in code
@app.post("/query")
async def query(request: Query):
    with request_duration.labels(endpoint="query").time():
        result = process_query(request)
        request_count.labels(endpoint="query", status="success").inc()
        llm_tokens.inc(result.tokens_used)
        return result
```

---

## Common Algorithms

### BM25 (Keyword Search)
```python
from rank_bm25 import BM25Okapi
import numpy as np

# Tokenize documents
tokenized_docs = [doc.split() for doc in documents]

# Create BM25 object
bm25 = BM25Okapi(tokenized_docs)

# Search
query = "machine learning algorithms"
tokenized_query = query.split()
doc_scores = bm25.get_scores(tokenized_query)

# Get top-k
top_k_idx = np.argsort(doc_scores)[-5:][::-1]
results = [documents[i] for i in top_k_idx]
```

### Reciprocal Rank Fusion
```python
def reciprocal_rank_fusion(rankings_list: List[List[str]], k: int = 60) -> List[str]:
    """
    Combine multiple rankings
    RRF score = sum(1 / (k + rank))
    """
    scores = {}
    
    for rankings in rankings_list:
        for rank, doc_id in enumerate(rankings):
            if doc_id not in scores:
                scores[doc_id] = 0
            scores[doc_id] += 1 / (k + rank + 1)
    
    # Sort by score
    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, score in sorted_docs]

# Usage
vector_results = ["doc3", "doc1", "doc5"]
bm25_results = ["doc1", "doc2", "doc3"]
combined = reciprocal_rank_fusion([vector_results, bm25_results])
```

---

## Performance Optimization

### Caching Strategy
```python
import hashlib
from functools import lru_cache

# 1. Function-level caching
@lru_cache(maxsize=1000)
def get_embedding(text: str):
    return model.encode(text)

# 2. Redis caching
import redis
r = redis.Redis()

def get_with_cache(key: str, compute_fn, ttl: int = 3600):
    # Check cache
    cached = r.get(key)
    if cached:
        return json.loads(cached)
    
    # Compute
    result = compute_fn()
    
    # Cache
    r.setex(key, ttl, json.dumps(result))
    return result

# 3. Semantic caching (cache similar queries)
def semantic_cache_key(query: str) -> str:
    emb = get_embedding(query)
    # Find similar cached query
    similar = find_similar_cached_query(emb, threshold=0.95)
    return similar or query
```

### Batch Processing
```python
# Batch embeddings
texts = ["text1", "text2", ..., "text100"]
embeddings = model.encode(texts, batch_size=32)  # Much faster

# Batch LLM requests
questions = ["q1", "q2", "q3"]
combined_prompt = "\n\n".join([f"Q{i}: {q}" for i, q in enumerate(questions)])
response = llm(combined_prompt)
```

---

## Error Handling

### Retry Logic with Exponential Backoff
```python
import time
from functools import wraps

def retry_with_backoff(max_retries=3, base_delay=1):
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise
                    delay = base_delay * (2 ** attempt)
                    print(f"Attempt {attempt + 1} failed. Retrying in {delay}s...")
                    await asyncio.sleep(delay)
        return wrapper
    return decorator

@retry_with_backoff(max_retries=3)
async def call_llm_api(prompt: str):
    # API call that might fail
    return await openai.ChatCompletion.acreate(...)
```

### Graceful Degradation
```python
async def query_with_fallback(query: str):
    try:
        # Try primary LLM
        return await openai_llm(query)
    except RateLimitError:
        # Fallback to secondary
        return await anthropic_llm(query)
    except Exception:
        # Fallback to cached response
        return get_cached_similar_answer(query)
```

---

## Testing

### Unit Test Example
```python
import pytest
from unittest.mock import Mock, patch

def test_rag_query():
    # Mock dependencies
    mock_vectorstore = Mock()
    mock_vectorstore.similarity_search.return_value = [
        Document(page_content="Test content")
    ]
    
    mock_llm = Mock()
    mock_llm.return_value = "Test answer"
    
    # Test
    rag = RAGSystem(vectorstore=mock_vectorstore, llm=mock_llm)
    result = rag.query("test question")
    
    assert "Test answer" in result
    mock_vectorstore.similarity_search.assert_called_once()

@pytest.mark.asyncio
async def test_api_endpoint(client):
    response = await client.post(
        "/query",
        json={"question": "What is RAG?"}
    )
    assert response.status_code == 200
    assert "answer" in response.json()
```

---

## Common Interview Questions - Quick Answers

### "How would you handle LLM hallucinations?"
1. Use RAG to ground responses in facts
2. Lower temperature (0-0.3)
3. Explicit instructions in prompt ("Only use provided context")
4. Add confidence scores
5. Implement fact-checking layer

### "How do you evaluate a RAG system?"
**Retrieval:**
- Precision@K, Recall@K
- Mean Reciprocal Rank (MRR)

**Generation:**
- Faithfulness (answer grounded in context)
- Answer relevance
- Context relevance

**Tools:** RAGAS, TruLens, LangSmith

### "How would you scale to millions of users?"
1. **Horizontal scaling**: Load balancer + multiple API servers
2. **Caching**: Redis for frequent queries, semantic caching
3. **Database sharding**: Partition by tenant_id
4. **Async processing**: Celery for heavy tasks
5. **CDN**: For static content
6. **Rate limiting**: Protect from abuse
7. **Monitoring**: Prometheus + Grafana

### "What's the difference between fine-tuning and RAG?"
**Fine-tuning:**
- Trains model on specific data
- Better for style/format
- Expensive, requires retraining
- Use for: Specific writing style, domain language

**RAG:**
- No retraining needed
- Better for facts/knowledge
- Easy to update
- Use for: Q&A, search, current information

---

## Time & Space Complexity

### Common Operations
```
Embedding generation: O(n) - n = text length
Vector similarity: O(d) - d = dimension
ANN search: O(log n) - n = number of vectors
Exact search: O(n * d)

Storage:
- Vector (float32): dimension * 4 bytes
- 1M vectors (384 dim): ~1.5 GB
- 1M vectors (1536 dim): ~6 GB
```

---

## Quick Calculation Formulas

### Token Estimation
```
1 token ≈ 4 characters (English)
1 token ≈ 0.75 words

Example:
"Hello world" = ~2-3 tokens
1000 words ≈ 1333 tokens
```

### Cost Estimation
```
GPT-3.5-turbo: $0.002 / 1K tokens
GPT-4: $0.03 / 1K tokens (input)

Example RAG query:
- Prompt: 2000 tokens (context + question)
- Response: 500 tokens
- Total: 2500 tokens
- Cost (GPT-3.5): $0.005
- Cost (GPT-4): $0.075

1M queries/day with GPT-3.5: $5,000/day = $150K/month
```

---

## Useful Code Snippets

### Text Chunking
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""]
)
chunks = splitter.split_text(text)
```

### Streaming Response
```python
async def stream_response(prompt: str):
    async for chunk in openai.ChatCompletion.acreate(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        stream=True
    ):
        if chunk.choices[0].delta.get("content"):
            yield chunk.choices[0].delta.content
```

---

## Last-Minute Review Checklist

- [ ] Explain RAG in 2 minutes
- [ ] Know 3 embedding models and trade-offs
- [ ] Understand cosine similarity formula
- [ ] Can write FastAPI endpoint
- [ ] Know Docker basics
- [ ] Explain prompt engineering techniques
- [ ] Understand LangChain chains vs agents
- [ ] Know Neo4j Cypher basics
- [ ] Can discuss system scaling
- [ ] Understand MLOps fundamentals

---

**Good Luck! 🚀**

*Review this 30 minutes before your interview for a quick refresh!*
