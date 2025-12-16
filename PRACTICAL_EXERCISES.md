# Practical Coding Exercises for RAG & LLM Interview Prep

## Table of Contents
1. [Vector Search Implementations](#vector-search-implementations)
2. [RAG System Variations](#rag-system-variations)
3. [LangChain Exercises](#langchain-exercises)
4. [API Development](#api-development)
5. [Neo4j & Graph Databases](#neo4j--graph-databases)
6. [Prompt Engineering Challenges](#prompt-engineering-challenges)
7. [System Optimization](#system-optimization)

---

## Vector Search Implementations

### Exercise 1: Build a Vector Search Engine from Scratch

```python
"""
Task: Implement a simple vector search engine without using external libraries
Requirements:
- Store documents with their embeddings
- Perform similarity search using cosine similarity
- Support filtering by metadata
"""

import numpy as np
from typing import List, Dict, Tuple

class SimpleVectorStore:
    def __init__(self):
        self.vectors = []
        self.documents = []
        self.metadata = []
    
    def add(self, text: str, embedding: np.ndarray, metadata: Dict = None):
        """Add a document with its embedding"""
        # TODO: Implement
        pass
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        # TODO: Implement
        # Formula: (A · B) / (||A|| × ||B||)
        pass
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 5,
        filters: Dict = None
    ) -> List[Tuple[str, float]]:
        """
        Search for similar documents
        Returns: List of (document, similarity_score) tuples
        """
        # TODO: Implement
        # 1. Calculate similarity with all vectors
        # 2. Apply filters if provided
        # 3. Sort by similarity
        # 4. Return top_k results
        pass

# Test your implementation
if __name__ == "__main__":
    store = SimpleVectorStore()
    
    # Add sample documents (using random embeddings for demo)
    store.add("Python is a programming language", 
              np.random.rand(384), 
              {"category": "tech"})
    store.add("Machine learning is a subset of AI", 
              np.random.rand(384), 
              {"category": "ai"})
    store.add("Cooking pasta is easy", 
              np.random.rand(384), 
              {"category": "food"})
    
    # Search
    query_vec = np.random.rand(384)
    results = store.search(query_vec, top_k=2)
    
    for doc, score in results:
        print(f"Score: {score:.4f} - {doc}")
```

**Solution:**
```python
class SimpleVectorStore:
    def __init__(self):
        self.vectors = []
        self.documents = []
        self.metadata = []
    
    def add(self, text: str, embedding: np.ndarray, metadata: Dict = None):
        self.documents.append(text)
        self.vectors.append(embedding)
        self.metadata.append(metadata or {})
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        return dot_product / (norm1 * norm2)
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 5,
        filters: Dict = None
    ) -> List[Tuple[str, float]]:
        results = []
        
        for i, vec in enumerate(self.vectors):
            # Apply filters
            if filters:
                if not all(self.metadata[i].get(k) == v for k, v in filters.items()):
                    continue
            
            # Calculate similarity
            sim = self.cosine_similarity(query_embedding, vec)
            results.append((self.documents[i], sim, i))
        
        # Sort by similarity (descending)
        results.sort(key=lambda x: x[1], reverse=True)
        
        # Return top_k
        return [(doc, score) for doc, score, _ in results[:top_k]]
```

---

### Exercise 2: Implement Hybrid Search

```python
"""
Task: Combine BM25 (keyword search) with vector search
Requirements:
- Implement BM25 scoring
- Combine with vector search results
- Use reciprocal rank fusion for merging
"""

from typing import List, Tuple
import math
from collections import Counter

class HybridSearchEngine:
    def __init__(self, alpha: float = 0.5):
        """
        alpha: weight for vector search (1-alpha for BM25)
        """
        self.alpha = alpha
        self.documents = []
        self.vectors = []
        self.doc_frequencies = {}
        self.avg_doc_length = 0
    
    def add_documents(self, documents: List[str], vectors: List[np.ndarray]):
        """Add documents and their embeddings"""
        self.documents = documents
        self.vectors = vectors
        
        # Calculate document frequencies for BM25
        # TODO: Implement
        pass
    
    def bm25_score(self, query: str, doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        """
        Calculate BM25 score for a document
        k1: term frequency saturation parameter
        b: length normalization parameter
        """
        # TODO: Implement BM25 formula
        pass
    
    def vector_search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """Return document indices and scores"""
        # TODO: Implement
        pass
    
    def keyword_search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Return document indices and BM25 scores"""
        # TODO: Implement
        pass
    
    def hybrid_search(self, query: str, query_vec: np.ndarray, top_k: int = 5) -> List[str]:
        """
        Combine vector and keyword search using reciprocal rank fusion
        """
        # TODO: Implement
        # 1. Get results from both searches
        # 2. Apply reciprocal rank fusion: score = 1 / (rank + k)
        # 3. Combine scores
        # 4. Return top_k documents
        pass

# Test
if __name__ == "__main__":
    docs = [
        "Python programming language is great for machine learning",
        "Machine learning requires understanding of algorithms",
        "Deep learning is a subset of machine learning",
        "Natural language processing uses transformers"
    ]
    
    # Generate random embeddings (in practice, use real embeddings)
    vectors = [np.random.rand(384) for _ in docs]
    
    engine = HybridSearchEngine()
    engine.add_documents(docs, vectors)
    
    query = "machine learning algorithms"
    query_vec = np.random.rand(384)
    
    results = engine.hybrid_search(query, query_vec, top_k=3)
    print("Hybrid search results:")
    for doc in results:
        print(f"  - {doc}")
```

---

## RAG System Variations

### Exercise 3: Implement Multi-Query RAG

```python
"""
Task: Generate multiple variations of a user query to improve retrieval
Requirements:
- Generate 3-5 query variations
- Retrieve documents for each variation
- Deduplicate and rank results
"""

from langchain.llms import OpenAI
from langchain.embeddings import OpenAIEmbeddings
from typing import List, Set

class MultiQueryRAG:
    def __init__(self):
        self.llm = OpenAI(temperature=0.7)
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore = None  # Initialize with your vector store
    
    def generate_query_variations(self, original_query: str, num_variations: int = 3) -> List[str]:
        """
        Generate multiple variations of the query
        """
        prompt = f"""
        Generate {num_variations} different ways to ask the following question.
        Make them semantically similar but use different wording.
        
        Original question: {original_query}
        
        Variations:
        1."""
        
        # TODO: Implement
        # Use LLM to generate variations
        pass
    
    def retrieve_for_queries(self, queries: List[str], k: int = 3) -> List[Dict]:
        """
        Retrieve documents for multiple queries and deduplicate
        """
        seen_docs = set()
        all_results = []
        
        for query in queries:
            # TODO: Implement
            # 1. Retrieve for each query
            # 2. Track document IDs to avoid duplicates
            # 3. Keep track of which queries matched each document
            pass
        
        return all_results
    
    def reciprocal_rank_fusion(self, results: List[List[Dict]]) -> List[Dict]:
        """
        Merge results from multiple queries using RRF
        RRF score = sum(1 / (rank + k)) for each query where doc appears
        """
        # TODO: Implement
        pass
    
    def query(self, user_query: str, top_k: int = 5) -> str:
        """
        Full multi-query RAG pipeline
        """
        # TODO: Implement full pipeline
        # 1. Generate query variations
        # 2. Retrieve for all variations
        # 3. Merge and rank results
        # 4. Generate answer using top documents
        pass

# Test
rag = MultiQueryRAG()
answer = rag.query("How does attention mechanism work in transformers?")
print(answer)
```

---

### Exercise 4: Implement Parent Document Retrieval

```python
"""
Task: Retrieve small chunks but return larger parent documents for context
Requirements:
- Split documents into parent and child chunks
- Index child chunks for retrieval
- Return parent chunks in context
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List, Dict

class ParentDocumentRetriever:
    def __init__(self, parent_chunk_size: int = 2000, child_chunk_size: int = 400):
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=200
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=50
        )
        
        self.parent_documents = {}  # parent_id -> document
        self.child_to_parent = {}   # child_id -> parent_id
        self.vectorstore = None
    
    def add_documents(self, documents: List[str]):
        """
        Split documents into parent and child chunks
        """
        # TODO: Implement
        # 1. Split into parent chunks
        # 2. For each parent, split into child chunks
        # 3. Index child chunks in vector store
        # 4. Maintain parent-child mapping
        pass
    
    def retrieve(self, query: str, k: int = 3) -> List[str]:
        """
        Retrieve child chunks but return parent documents
        """
        # TODO: Implement
        # 1. Search for similar child chunks
        # 2. Get their parent IDs
        # 3. Return parent documents (deduplicated)
        pass

# Example usage
retriever = ParentDocumentRetriever()

long_doc = """
[Your long document here - multiple paragraphs]
"""

retriever.add_documents([long_doc])
results = retriever.retrieve("specific query")
```

---

## LangChain Exercises

### Exercise 5: Build a Custom LangChain Tool

```python
"""
Task: Create a custom tool that searches a database
Requirements:
- Implement BaseTool interface
- Handle errors gracefully
- Return structured results
"""

from langchain.tools import BaseTool
from typing import Optional, Type
from pydantic import BaseModel, Field
import sqlite3

class DatabaseSearchInput(BaseModel):
    """Input schema for database search"""
    query: str = Field(description="SQL query to execute")
    limit: int = Field(default=10, description="Maximum number of results")

class DatabaseSearchTool(BaseTool):
    name = "database_search"
    description = """
    Useful for searching a database. 
    Input should be a valid SQL SELECT query.
    """
    args_schema: Type[BaseModel] = DatabaseSearchInput
    
    def __init__(self, db_path: str):
        super().__init__()
        self.db_path = db_path
    
    def _run(self, query: str, limit: int = 10) -> str:
        """Execute the query"""
        try:
            # TODO: Implement
            # 1. Connect to database
            # 2. Execute query with limit
            # 3. Format results
            # 4. Handle errors
            pass
        except Exception as e:
            return f"Error executing query: {str(e)}"
    
    async def _arun(self, query: str, limit: int = 10) -> str:
        """Async version"""
        # TODO: Implement async version
        raise NotImplementedError("Async not implemented")

# Use with an agent
from langchain.agents import initialize_agent, AgentType
from langchain.llms import OpenAI

tools = [DatabaseSearchTool(db_path="products.db")]
llm = OpenAI(temperature=0)

agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

result = agent.run("Find all products with price less than $50")
```

---

### Exercise 6: Implement Conversation Memory with Summarization

```python
"""
Task: Create a memory system that summarizes old conversations
Requirements:
- Keep recent messages verbatim
- Summarize older messages
- Maintain conversation coherence
"""

from langchain.memory import ConversationBufferMemory
from langchain.llms import OpenAI
from typing import List, Dict

class SummarizingMemory:
    def __init__(self, max_recent_messages: int = 5):
        self.max_recent_messages = max_recent_messages
        self.recent_messages = []
        self.summary = ""
        self.llm = OpenAI(temperature=0)
    
    def add_message(self, role: str, content: str):
        """Add a new message to memory"""
        self.recent_messages.append({"role": role, "content": content})
        
        # If we have too many recent messages, summarize older ones
        if len(self.recent_messages) > self.max_recent_messages:
            # TODO: Implement
            # 1. Take oldest messages
            # 2. Combine with existing summary
            # 3. Generate new summary
            # 4. Keep only recent messages
            pass
    
    def get_context(self) -> str:
        """Get conversation context for the LLM"""
        # TODO: Implement
        # Format: [Summary] + Recent messages
        pass
    
    def _summarize(self, messages: List[Dict]) -> str:
        """Generate summary of messages"""
        messages_text = "\n".join([
            f"{msg['role']}: {msg['content']}" for msg in messages
        ])
        
        prompt = f"""
        Summarize the following conversation concisely, 
        keeping important details:
        
        {messages_text}
        
        Summary:"""
        
        # TODO: Use LLM to generate summary
        pass

# Test
memory = SummarizingMemory(max_recent_messages=3)

# Simulate conversation
conversation = [
    ("user", "What is machine learning?"),
    ("assistant", "Machine learning is..."),
    ("user", "Tell me about supervised learning"),
    ("assistant", "Supervised learning uses..."),
    ("user", "What about unsupervised learning?"),
    ("assistant", "Unsupervised learning..."),
    ("user", "Can you give an example?"),  # This should trigger summarization
]

for role, content in conversation:
    memory.add_message(role, content)
    print(memory.get_context())
    print("---")
```

---

## API Development

### Exercise 7: Build Rate-Limited API with Token Bucket

```python
"""
Task: Implement token bucket rate limiting
Requirements:
- Support different limits per user
- Allow burst requests
- Async support
"""

import asyncio
import time
from typing import Dict
from dataclasses import dataclass

@dataclass
class TokenBucket:
    capacity: int
    refill_rate: float  # tokens per second
    tokens: float
    last_refill: float

class TokenBucketRateLimiter:
    def __init__(self):
        self.buckets: Dict[str, TokenBucket] = {}
    
    def _refill(self, bucket: TokenBucket) -> None:
        """Refill the bucket based on time elapsed"""
        # TODO: Implement
        # Calculate tokens to add based on time elapsed
        pass
    
    async def allow_request(
        self, 
        user_id: str, 
        tokens_needed: int = 1,
        capacity: int = 100,
        refill_rate: float = 10.0
    ) -> bool:
        """
        Check if request is allowed
        tokens_needed: number of tokens this request costs
        capacity: bucket capacity
        refill_rate: tokens added per second
        """
        # TODO: Implement
        # 1. Get or create bucket for user
        # 2. Refill bucket
        # 3. Check if enough tokens
        # 4. Deduct tokens if allowed
        pass

# Integration with FastAPI
from fastapi import FastAPI, HTTPException, Depends, Request

app = FastAPI()
rate_limiter = TokenBucketRateLimiter()

async def check_rate_limit(request: Request, tokens: int = 1):
    """Dependency for rate limiting"""
    user_id = request.client.host  # In production, use auth
    
    allowed = await rate_limiter.allow_request(
        user_id=user_id,
        tokens_needed=tokens
    )
    
    if not allowed:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

@app.post("/expensive-operation")
async def expensive_op(
    _: None = Depends(lambda req: check_rate_limit(req, tokens=10))
):
    """This endpoint costs 10 tokens"""
    return {"result": "success"}

@app.post("/cheap-operation")
async def cheap_op(
    _: None = Depends(check_rate_limit)
):
    """This endpoint costs 1 token"""
    return {"result": "success"}
```

---

### Exercise 8: Implement API Response Caching with Redis

```python
"""
Task: Cache API responses with TTL and cache invalidation
Requirements:
- Use Redis for caching
- Support TTL
- Implement cache warming
- Handle cache misses
"""

import redis
import json
import hashlib
from functools import wraps
from typing import Optional, Callable

class APICache:
    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self.redis_client = redis.from_url(redis_url)
    
    def generate_key(self, prefix: str, *args, **kwargs) -> str:
        """Generate cache key from function arguments"""
        # TODO: Implement
        # Create a unique key based on function args
        pass
    
    def get(self, key: str) -> Optional[dict]:
        """Get value from cache"""
        # TODO: Implement
        pass
    
    def set(self, key: str, value: dict, ttl: int = 3600):
        """Set value in cache with TTL"""
        # TODO: Implement
        pass
    
    def invalidate(self, pattern: str):
        """Invalidate all keys matching pattern"""
        # TODO: Implement
        # Use Redis SCAN to find and delete matching keys
        pass
    
    def cache_decorator(self, ttl: int = 3600, prefix: str = "api"):
        """Decorator to cache function results"""
        def decorator(func: Callable):
            @wraps(func)
            async def wrapper(*args, **kwargs):
                # TODO: Implement
                # 1. Generate cache key
                # 2. Check cache
                # 3. If miss, call function and cache result
                # 4. Return result
                pass
            return wrapper
        return decorator

# Usage with FastAPI
cache = APICache()

@app.get("/search")
@cache.cache_decorator(ttl=300, prefix="search")
async def search(query: str, limit: int = 10):
    """This endpoint will be cached for 5 minutes"""
    # Expensive operation
    results = perform_search(query, limit)
    return results

@app.post("/documents")
async def add_document(doc: Document):
    """Adding a document should invalidate search cache"""
    # Add document
    save_document(doc)
    
    # Invalidate cache
    cache.invalidate("search:*")
    
    return {"status": "success"}
```

---

## Neo4j & Graph Databases

### Exercise 9: Build a Knowledge Graph from Text

```python
"""
Task: Extract entities and relationships from text to build a knowledge graph
Requirements:
- Extract entities using NER
- Identify relationships
- Store in Neo4j
- Query the graph
"""

import spacy
from neo4j import GraphDatabase
from typing import List, Tuple, Dict

class KnowledgeGraphBuilder:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.nlp = spacy.load("en_core_web_sm")
    
    def extract_entities(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract named entities from text
        Returns: List of (entity_text, entity_label) tuples
        """
        # TODO: Implement using spaCy
        pass
    
    def extract_relationships(self, text: str) -> List[Tuple[str, str, str]]:
        """
        Extract relationships from text
        Returns: List of (subject, predicate, object) tuples
        """
        # TODO: Implement
        # Use dependency parsing to find relationships
        # Look for patterns like SUBJECT -> VERB -> OBJECT
        pass
    
    def add_to_graph(self, entities: List[Tuple[str, str]], 
                     relationships: List[Tuple[str, str, str]]):
        """Add entities and relationships to Neo4j"""
        with self.driver.session() as session:
            # TODO: Implement
            # 1. Create nodes for entities
            # 2. Create relationships
            
            # Example Cypher:
            # MERGE (e:Entity {name: $name, type: $type})
            # MATCH (a:Entity {name: $subj}), (b:Entity {name: $obj})
            # MERGE (a)-[r:RELATIONSHIP {type: $pred}]->(b)
            pass
    
    def query_graph(self, entity: str, max_depth: int = 2) -> Dict:
        """
        Query graph for entity and its connections
        """
        with self.driver.session() as session:
            query = """
            MATCH path = (e:Entity {name: $entity})-[*1..%d]-(connected)
            RETURN path
            LIMIT 50
            """ % max_depth
            
            # TODO: Execute query and format results
            pass
    
    def process_document(self, text: str):
        """Full pipeline: extract and add to graph"""
        entities = self.extract_entities(text)
        relationships = self.extract_relationships(text)
        self.add_to_graph(entities, relationships)

# Test
kg = KnowledgeGraphBuilder("bolt://localhost:7687", "neo4j", "password")

text = """
OpenAI developed ChatGPT, which is based on GPT-4. 
Sam Altman is the CEO of OpenAI.
The company is headquartered in San Francisco.
"""

kg.process_document(text)
result = kg.query_graph("OpenAI")
print(result)
```

---

### Exercise 10: Implement GraphRAG

```python
"""
Task: Combine graph traversal with RAG
Requirements:
- Build knowledge graph from documents
- Use graph for structured retrieval
- Combine with vector search
"""

from neo4j import GraphDatabase
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from typing import List, Dict

class GraphRAG:
    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_password: str):
        self.graph_driver = GraphDatabase.driver(
            neo4j_uri, 
            auth=(neo4j_user, neo4j_password)
        )
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore = None
    
    def build_graph_from_documents(self, documents: List[str]):
        """Extract entities and build graph"""
        # TODO: Implement
        # 1. Extract entities and relationships from documents
        # 2. Build graph in Neo4j
        # 3. Also build vector store for documents
        pass
    
    def graph_retrieval(self, entity: str, relationship_types: List[str] = None) -> List[str]:
        """
        Retrieve information from graph
        """
        with self.graph_driver.session() as session:
            # TODO: Implement
            # Query graph for relevant information about entity
            # Example: Find all connected entities and their relationships
            query = """
            MATCH (e:Entity {name: $entity})-[r]->(connected)
            WHERE type(r) IN $rel_types OR $rel_types IS NULL
            RETURN e, r, connected
            """
            pass
    
    def vector_retrieval(self, query: str, k: int = 3) -> List[str]:
        """Standard vector search"""
        docs = self.vectorstore.similarity_search(query, k=k)
        return [doc.page_content for doc in docs]
    
    def hybrid_retrieval(self, query: str, extract_entities: bool = True) -> str:
        """
        Combine graph and vector retrieval
        """
        # TODO: Implement
        # 1. Extract entities from query
        # 2. Get structured info from graph
        # 3. Get semantic info from vector store
        # 4. Combine both contexts
        # 5. Generate answer
        pass

# Usage
graph_rag = GraphRAG("bolt://localhost:7687", "neo4j", "password")

documents = [
    "Paris is the capital of France. It is known for the Eiffel Tower.",
    "The Eiffel Tower was built in 1889. It is 330 meters tall.",
    "France is located in Western Europe. It borders Spain and Germany."
]

graph_rag.build_graph_from_documents(documents)
answer = graph_rag.hybrid_retrieval("Tell me about Paris landmarks")
print(answer)
```

---

## Prompt Engineering Challenges

### Exercise 11: Build a Prompt Template System

```python
"""
Task: Create a flexible prompt templating system
Requirements:
- Support variable substitution
- Support conditional sections
- Support few-shot examples
- Validate inputs
"""

from typing import Dict, List, Optional
from jinja2 import Template

class PromptTemplate:
    def __init__(self, template: str):
        self.template = Template(template)
        self.required_vars = set()
        self.optional_vars = set()
    
    def add_few_shot_examples(self, examples: List[Dict]):
        """Add few-shot examples to prompt"""
        # TODO: Implement
        pass
    
    def validate(self, variables: Dict) -> bool:
        """Validate that all required variables are provided"""
        # TODO: Implement
        pass
    
    def render(self, **kwargs) -> str:
        """Render the template with variables"""
        # TODO: Implement
        pass

# Example usage
template = """
You are a helpful AI assistant specialized in {{ domain }}.

{% if few_shot_examples %}
Here are some examples:
{% for example in few_shot_examples %}
Question: {{ example.question }}
Answer: {{ example.answer }}
{% endfor %}
{% endif %}

Now answer the following question:
Question: {{ question }}
Answer:"""

prompt = PromptTemplate(template)

result = prompt.render(
    domain="machine learning",
    question="What is gradient descent?",
    few_shot_examples=[
        {
            "question": "What is a neural network?",
            "answer": "A neural network is..."
        }
    ]
)

print(result)
```

---

### Exercise 12: Implement Chain-of-Thought Prompting

```python
"""
Task: Implement automatic chain-of-thought prompting
Requirements:
- Generate reasoning steps automatically
- Verify intermediate steps
- Handle multi-step problems
"""

from langchain.llms import OpenAI
from typing import List, Dict

class ChainOfThoughtSolver:
    def __init__(self):
        self.llm = OpenAI(temperature=0)
    
    def decompose_problem(self, problem: str) -> List[str]:
        """
        Break down a complex problem into steps
        """
        prompt = f"""
        Break down the following problem into clear, logical steps:
        
        Problem: {problem}
        
        Steps:
        1."""
        
        # TODO: Implement
        # Generate and parse steps
        pass
    
    def solve_step(self, step: str, previous_results: List[str]) -> str:
        """
        Solve a single step, using previous results
        """
        context = "\n".join([
            f"Previous step {i+1}: {result}" 
            for i, result in enumerate(previous_results)
        ])
        
        prompt = f"""
        Previous steps:
        {context}
        
        Current step: {step}
        
        Solution for this step:"""
        
        # TODO: Implement
        pass
    
    def verify_step(self, step: str, solution: str) -> bool:
        """
        Verify if a step's solution is correct
        """
        # TODO: Implement
        # Use LLM to verify the solution makes sense
        pass
    
    def solve(self, problem: str) -> Dict:
        """
        Full chain-of-thought solving
        """
        steps = self.decompose_problem(problem)
        results = []
        
        for step in steps:
            solution = self.solve_step(step, results)
            
            if self.verify_step(step, solution):
                results.append(solution)
            else:
                # Retry with more explicit instructions
                pass
        
        return {
            "steps": steps,
            "solutions": results,
            "final_answer": results[-1] if results else None
        }

# Test
solver = ChainOfThoughtSolver()
result = solver.solve("""
A store had 45 items. On Monday, they sold 18 items and received a shipment of 30 items.
On Tuesday, they sold 22 items. How many items do they have now?
""")

print(result)
```

---

## System Optimization

### Exercise 13: Implement Request Batching

```python
"""
Task: Batch multiple API requests to reduce costs
Requirements:
- Accumulate requests over a time window
- Process batch when full or time expires
- Return results to correct requesters
"""

import asyncio
from typing import List, Dict, Any
from datetime import datetime, timedelta
import uuid

class RequestBatcher:
    def __init__(self, max_batch_size: int = 10, max_wait_time: float = 0.5):
        self.max_batch_size = max_batch_size
        self.max_wait_time = max_wait_time
        self.pending_requests: Dict[str, asyncio.Future] = {}
        self.batch_queue: List[tuple] = []
        self.processing = False
    
    async def add_request(self, data: Any) -> Any:
        """
        Add a request to the batch
        Returns: Future that will contain the result
        """
        request_id = str(uuid.uuid4())
        future = asyncio.Future()
        
        self.pending_requests[request_id] = future
        self.batch_queue.append((request_id, data))
        
        # Start processing if not already running
        if not self.processing:
            asyncio.create_task(self._process_batch())
        
        # Wait for result
        return await future
    
    async def _process_batch(self):
        """Process accumulated batch"""
        self.processing = True
        
        # Wait for batch to fill or timeout
        start_time = datetime.now()
        while len(self.batch_queue) < self.max_batch_size:
            if (datetime.now() - start_time).total_seconds() > self.max_wait_time:
                break
            await asyncio.sleep(0.01)
        
        if not self.batch_queue:
            self.processing = False
            return
        
        # Get current batch
        batch = self.batch_queue[:self.max_batch_size]
        self.batch_queue = self.batch_queue[self.max_batch_size:]
        
        # Process batch
        try:
            results = await self._process_batch_requests(
                [data for _, data in batch]
            )
            
            # Return results to requesters
            for (request_id, _), result in zip(batch, results):
                future = self.pending_requests.pop(request_id)
                future.set_result(result)
        
        except Exception as e:
            # Handle errors
            for request_id, _ in batch:
                future = self.pending_requests.pop(request_id)
                future.set_exception(e)
        
        # Continue processing if more requests
        if self.batch_queue:
            await self._process_batch()
        else:
            self.processing = False
    
    async def _process_batch_requests(self, requests: List[Any]) -> List[Any]:
        """
        Process a batch of requests
        Override this method for specific implementations
        """
        # TODO: Implement actual batch processing
        # For example, batch embeddings generation
        await asyncio.sleep(0.1)  # Simulate API call
        return [f"Result for {req}" for req in requests]

# Usage example
class EmbeddingBatcher(RequestBatcher):
    def __init__(self):
        super().__init__(max_batch_size=20, max_wait_time=0.1)
        self.embeddings_model = OpenAIEmbeddings()
    
    async def _process_batch_requests(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings in batch"""
        # This is more efficient than individual calls
        return self.embeddings_model.embed_documents(texts)

# FastAPI integration
from fastapi import FastAPI

app = FastAPI()
batcher = EmbeddingBatcher()

@app.post("/embed")
async def embed_text(text: str):
    """This endpoint automatically batches requests"""
    embedding = await batcher.add_request(text)
    return {"embedding": embedding}

# Multiple requests will be automatically batched
async def test():
    results = await asyncio.gather(*[
        batcher.add_request(f"Text {i}")
        for i in range(25)
    ])
    print(f"Processed {len(results)} requests in batches")
```

---

### Exercise 14: Implement Semantic Caching

```python
"""
Task: Cache similar queries instead of exact matches
Requirements:
- Use embeddings to find similar queries
- Return cached result if similarity > threshold
- Update cache strategically
"""

import numpy as np
from typing import Optional, Dict
from datetime import datetime, timedelta

class SemanticCache:
    def __init__(self, similarity_threshold: float = 0.95, max_size: int = 1000):
        self.similarity_threshold = similarity_threshold
        self.max_size = max_size
        
        self.cache: Dict[str, Dict] = {}  # query_id -> {embedding, result, timestamp, hits}
        self.query_embeddings = []
        self.query_ids = []
    
    def _generate_embedding(self, query: str) -> np.ndarray:
        """Generate embedding for query"""
        # TODO: Implement using your embedding model
        pass
    
    def _calculate_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Calculate cosine similarity"""
        return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    
    def get(self, query: str) -> Optional[any]:
        """
        Get cached result if similar query exists
        """
        query_emb = self._generate_embedding(query)
        
        # Find most similar cached query
        max_similarity = 0
        best_match_id = None
        
        for i, cached_emb in enumerate(self.query_embeddings):
            similarity = self._calculate_similarity(query_emb, cached_emb)
            
            if similarity > max_similarity:
                max_similarity = similarity
                best_match_id = self.query_ids[i]
        
        # Return if above threshold
        if max_similarity >= self.similarity_threshold and best_match_id:
            entry = self.cache[best_match_id]
            entry['hits'] += 1
            entry['last_accessed'] = datetime.now()
            return entry['result']
        
        return None
    
    def set(self, query: str, result: any):
        """
        Add query and result to cache
        """
        # Check if cache is full
        if len(self.cache) >= self.max_size:
            self._evict()
        
        # Generate embedding
        query_emb = self._generate_embedding(query)
        query_id = hash(query)
        
        # Add to cache
        self.cache[query_id] = {
            'embedding': query_emb,
            'result': result,
            'timestamp': datetime.now(),
            'last_accessed': datetime.now(),
            'hits': 0
        }
        
        self.query_embeddings.append(query_emb)
        self.query_ids.append(query_id)
    
    def _evict(self):
        """
        Evict least valuable entries
        Use a combination of age, hits, and last access
        """
        # TODO: Implement eviction strategy
        # Consider: LRU, LFU, or combination
        pass

# Usage with RAG
class CachedRAG:
    def __init__(self):
        self.cache = SemanticCache(similarity_threshold=0.93)
        self.rag_system = RAGSystem()  # Your RAG implementation
    
    async def query(self, question: str) -> str:
        # Check cache
        cached_result = self.cache.get(question)
        if cached_result:
            print("Cache hit!")
            return cached_result
        
        # Generate new result
        result = await self.rag_system.query(question)
        
        # Cache it
        self.cache.set(question, result)
        
        return result

# Test
rag = CachedRAG()

# These queries are similar and should hit the cache
q1 = "What is machine learning?"
q2 = "Can you explain machine learning?"
q3 = "Tell me about ML"

r1 = await rag.query(q1)  # Cache miss
r2 = await rag.query(q2)  # Cache hit (similar to q1)
r3 = await rag.query(q3)  # Cache hit (similar to q1)
```

---

## Practice Projects

### Project 1: Build a Multi-Document QA System
**Requirements:**
- Upload multiple documents (PDF, DOCX, TXT)
- Extract and chunk text
- Build vector index
- Support follow-up questions with memory
- Show source citations

### Project 2: Create a Code Documentation Assistant
**Requirements:**
- Index GitHub repository
- Answer questions about codebase
- Generate documentation
- Suggest improvements

### Project 3: Implement a Customer Support Chatbot
**Requirements:**
- RAG from knowledge base
- Handle multiple conversation threads
- Escalate to human when needed
- Track conversation quality

### Project 4: Build a Research Paper Analyzer
**Requirements:**
- Extract paper content (title, abstract, sections)
- Build citation graph in Neo4j
- Find related papers
- Summarize and compare papers

---

## Additional Challenges

1. **Implement streaming responses** for better UX
2. **Add multi-language support** to RAG system
3. **Create A/B testing framework** for prompts
4. **Build monitoring dashboard** for LLM metrics
5. **Implement prompt injection detection**
6. **Create evaluation framework** for RAG quality
7. **Add support for images** in RAG (multimodal)
8. **Implement federated search** across multiple sources
9. **Build query understanding** with intent classification
10. **Create automatic prompt optimization** system

---

## Tips for Practicing

1. **Start Simple**: Implement basic version first, then add features
2. **Test Thoroughly**: Write unit tests for your implementations
3. **Measure Performance**: Track latency, accuracy, costs
4. **Read Code**: Study open-source implementations (LangChain, LlamaIndex)
5. **Iterate**: Improve based on testing and feedback
6. **Document**: Write clear docstrings and README files

---

## Next Steps

1. Complete at least 5 exercises from this guide
2. Build one end-to-end project
3. Deploy your project to cloud
4. Create a GitHub portfolio
5. Write blog posts about your learnings
6. Practice explaining your implementations

Good luck with your interview preparation! 🚀
