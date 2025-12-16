# Code Examples for Generative AI & RAG Interview

## Table of Contents
1. [OpenAI API Examples](#openai-api-examples)
2. [RAG Implementation](#rag-implementation)
3. [LangChain Examples](#langchain-examples)
4. [Hugging Face Examples](#hugging-face-examples)
5. [Vector Database Examples](#vector-database-examples)
6. [Neo4j Examples](#neo4j-examples)
7. [FastAPI RAG Service](#fastapi-rag-service)
8. [Docker Deployment](#docker-deployment)

---

## OpenAI API Examples

### Basic Chat Completion
```python
from openai import OpenAI

client = OpenAI(api_key="your-api-key")

def chat_completion(messages, model="gpt-4", temperature=0.7):
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=500
    )
    return response.choices[0].message.content

# Usage
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain RAG in simple terms."}
]
answer = chat_completion(messages)
print(answer)
```

### Streaming Response
```python
def stream_chat(messages):
    stream = client.chat.completions.create(
        model="gpt-4",
        messages=messages,
        stream=True
    )
    for chunk in stream:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="")
```

### Embeddings
```python
def get_embeddings(texts, model="text-embedding-ada-002"):
    response = client.embeddings.create(
        model=model,
        input=texts
    )
    return [item.embedding for item in response.data]

# Usage
texts = ["Document 1", "Document 2", "Query text"]
embeddings = get_embeddings(texts)
```

### Function Calling
```python
def get_weather(location):
    # Mock weather function
    return f"Weather in {location}: Sunny, 25°C"

functions = [
    {
        "name": "get_weather",
        "description": "Get current weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City name"
                }
            },
            "required": ["location"]
        }
    }
]

response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "What's the weather in Lahore?"}],
    functions=functions,
    function_call="auto"
)

message = response.choices[0].message
if message.function_call:
    function_name = message.function_call.name
    args = json.loads(message.function_call.arguments)
    result = get_weather(args["location"])
    print(result)
```

---

## RAG Implementation

### Complete RAG Pipeline
```python
import os
from openai import OpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class SimpleRAG:
    def __init__(self, openai_api_key):
        self.client = OpenAI(api_key=openai_api_key)
        self.documents = []
        self.embeddings = []
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
    
    def load_documents(self, file_path):
        """Load and chunk documents"""
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        chunks = self.text_splitter.split_documents(docs)
        self.documents = [chunk.page_content for chunk in chunks]
        return self.documents
    
    def create_embeddings(self):
        """Generate embeddings for all chunks"""
        self.embeddings = get_embeddings(self.documents)
        return self.embeddings
    
    def retrieve(self, query, top_k=3):
        """Retrieve top-k relevant chunks"""
        query_embedding = get_embeddings([query])[0]
        
        # Calculate similarities
        similarities = cosine_similarity(
            [query_embedding], 
            self.embeddings
        )[0]
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Return relevant chunks
        return [self.documents[i] for i in top_indices]
    
    def generate(self, query, top_k=3):
        """Generate answer using RAG"""
        # Retrieve relevant context
        context_chunks = self.retrieve(query, top_k)
        context = "\n\n".join(context_chunks)
        
        # Create prompt
        prompt = f"""Context:
{context}

Question: {query}

Answer the question based on the context above. If the answer is not in the context, say "I don't know"."""
        
        # Generate response
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        
        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=messages,
            temperature=0.7
        )
        
        return response.choices[0].message.content

# Usage
rag = SimpleRAG(openai_api_key="your-key")
rag.load_documents("document.pdf")
rag.create_embeddings()
answer = rag.generate("What is the main topic?")
print(answer)
```

### Advanced RAG with Re-ranking
```python
from sentence_transformers import CrossEncoder

class AdvancedRAG(SimpleRAG):
    def __init__(self, openai_api_key):
        super().__init__(openai_api_key)
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    def retrieve_with_rerank(self, query, top_k=10, final_k=3):
        """Retrieve and re-rank for better results"""
        # Initial retrieval
        query_embedding = get_embeddings([query])[0]
        similarities = cosine_similarity([query_embedding], self.embeddings)[0]
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Re-rank
        pairs = [[query, self.documents[i]] for i in top_indices]
        scores = self.reranker.predict(pairs)
        
        # Get top final_k after re-ranking
        reranked_indices = top_indices[np.argsort(scores)[-final_k:][::-1]]
        
        return [self.documents[i] for i in reranked_indices]
```

---

## LangChain Examples

### Basic LangChain RAG
```python
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma

# Load documents
loader = TextLoader("document.txt")
documents = loader.load()

# Split documents
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
texts = text_splitter.split_documents(documents)

# Create embeddings and vector store
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(texts, embeddings)

# Create QA chain
llm = OpenAI(temperature=0)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever()
)

# Query
query = "What is the main topic?"
result = qa_chain.run(query)
print(result)
```

### LangChain with Pinecone
```python
from langchain.vectorstores import Pinecone
from langchain.embeddings import OpenAIEmbeddings
import pinecone

# Initialize Pinecone
pinecone.init(api_key="your-key", environment="us-east-1")
index_name = "langchain-demo"

# Create vector store
embeddings = OpenAIEmbeddings()
vectorstore = Pinecone.from_documents(
    texts,
    embeddings,
    index_name=index_name
)

# Query
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
docs = retriever.get_relevant_documents("your query")
```

### LangChain Agents
```python
from langchain.agents import initialize_agent, Tool
from langchain.agents import AgentType
from langchain.llms import OpenAI

def search_tool(query):
    """Mock search function"""
    return f"Results for: {query}"

def calculator_tool(expression):
    """Mock calculator"""
    return eval(expression)

tools = [
    Tool(
        name="Search",
        func=search_tool,
        description="Search the web for information. Input should be a search query."
    ),
    Tool(
        name="Calculator",
        func=calculator_tool,
        description="Perform calculations. Input should be a mathematical expression."
    )
]

llm = OpenAI(temperature=0)
agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

result = agent.run("What is 25 * 4? Then search for information about Python.")
```

### LangChain Memory
```python
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

memory = ConversationBufferMemory()
llm = OpenAI(temperature=0)
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True
)

conversation.predict(input="Hi, I'm John")
conversation.predict(input="What's my name?")
```

---

## Hugging Face Examples

### Using Pre-trained Models
```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Load model and tokenizer
model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Generate text
prompt = "The future of AI is"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_length=100, num_return_sequences=1)
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(generated_text)
```

### Sentence Embeddings
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

# Encode sentences
sentences = [
    "The cat sits on the mat",
    "A feline is on the rug",
    "I love programming"
]
embeddings = model.encode(sentences)

# Calculate similarity
from sklearn.metrics.pairwise import cosine_similarity
similarity = cosine_similarity([embeddings[0]], [embeddings[1]])
print(f"Similarity: {similarity[0][0]}")
```

### Fine-tuning a Model
```python
from transformers import Trainer, TrainingArguments, AutoModelForSequenceClassification
from transformers import AutoTokenizer
from datasets import load_dataset

# Load model and tokenizer
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# Prepare dataset
dataset = load_dataset("imdb")
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)
tokenized_datasets = dataset.map(tokenize_function, batched=True)

# Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir="./logs",
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
)

# Train
trainer.train()
```

### Using Hugging Face Pipeline
```python
from transformers import pipeline

# Text generation
generator = pipeline("text-generation", model="gpt2")
result = generator("The future of AI is", max_length=50)
print(result)

# Sentiment analysis
classifier = pipeline("sentiment-analysis")
result = classifier("I love this product!")
print(result)

# Question answering
qa_pipeline = pipeline("question-answering")
context = "Python is a programming language."
question = "What is Python?"
result = qa_pipeline(question=question, context=context)
print(result)
```

---

## Vector Database Examples

### Pinecone
```python
import pinecone
from openai import OpenAI

# Initialize
pinecone.init(api_key="your-key", environment="us-east-1")
openai_client = OpenAI(api_key="your-openai-key")

# Create index
index_name = "rag-index"
if index_name not in pinecone.list_indexes():
    pinecone.create_index(
        index_name,
        dimension=1536,  # OpenAI ada-002 dimension
        metric="cosine"
    )

index = pinecone.Index(index_name)

# Upsert vectors
def upsert_documents(documents):
    embeddings = []
    for doc in documents:
        embedding = openai_client.embeddings.create(
            model="text-embedding-ada-002",
            input=doc
        ).data[0].embedding
        embeddings.append(embedding)
    
    vectors = [
        (f"doc_{i}", embeddings[i], {"text": documents[i]})
        for i in range(len(documents))
    ]
    index.upsert(vectors=vectors)

# Query
def query_pinecone(query, top_k=5):
    query_embedding = openai_client.embeddings.create(
        model="text-embedding-ada-002",
        input=query
    ).data[0].embedding
    
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )
    return results
```

### Chroma
```python
import chromadb
from chromadb.config import Settings

# Initialize client
client = chromadb.Client(Settings(
    chroma_db_impl="duckdb+parquet",
    persist_directory="./chroma_db"
))

# Create collection
collection = client.create_collection(name="documents")

# Add documents
documents = ["Document 1 text", "Document 2 text"]
ids = ["doc1", "doc2"]
collection.add(
    documents=documents,
    ids=ids
)

# Query
results = collection.query(
    query_texts=["What is the main topic?"],
    n_results=2
)
print(results)
```

### Weaviate
```python
import weaviate
from weaviate.classes.config import Configure, Property, DataType

# Connect
client = weaviate.connect_to_local()

# Create collection
client.collections.create(
    name="Document",
    properties=[
        Property(name="text", data_type=DataType.TEXT),
        Property(name="source", data_type=DataType.TEXT)
    ],
    vectorizer_config=Configure.Vectorizer.text2vec_openai(),
    generative_config=Configure.Generative.openai()
)

# Add documents
documents = client.collections.get("Document")
documents.data.insert({
    "text": "Document content here",
    "source": "document.pdf"
})

# Query
response = documents.query.near_text(
    query="What is RAG?",
    limit=5
)
```

---

## Neo4j Examples

### Basic Neo4j Operations
```python
from neo4j import GraphDatabase

class Neo4jRAG:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
    
    def close(self):
        self.driver.close()
    
    def create_entity(self, name, entity_type):
        with self.driver.session() as session:
            session.run(
                "MERGE (e:Entity {name: $name, type: $type})",
                name=name, type=entity_type
            )
    
    def create_relationship(self, entity1, entity2, relation):
        with self.driver.session() as session:
            session.run(
                "MATCH (e1:Entity {name: $e1}) "
                "MATCH (e2:Entity {name: $e2}) "
                "MERGE (e1)-[r:" + relation + "]->(e2)",
                e1=entity1, e2=entity2
            )
    
    def get_related_entities(self, entity, max_hops=2):
        with self.driver.session() as session:
            result = session.run(
                "MATCH (e:Entity {name: $entity})-[*1.." + str(max_hops) + "]-(related:Entity) "
                "RETURN DISTINCT related.name as name, related.type as type",
                entity=entity
            )
            return [record for record in result]
    
    def find_path(self, entity1, entity2):
        with self.driver.session() as session:
            result = session.run(
                "MATCH path = shortestPath((e1:Entity {name: $e1})-[*]-(e2:Entity {name: $e2})) "
                "RETURN path",
                e1=entity1, e2=entity2
            )
            return result.single()

# Usage
neo4j_rag = Neo4jRAG("bolt://localhost:7687", "neo4j", "password")
neo4j_rag.create_entity("Python", "Language")
neo4j_rag.create_entity("AI", "Field")
neo4j_rag.create_relationship("Python", "AI", "USED_IN")
related = neo4j_rag.get_related_entities("Python")
```

### Neo4j + RAG Integration
```python
def enhanced_rag_with_kg(query, vector_store, neo4j_client):
    # Extract entities from query
    entities = extract_entities(query)  # Using NER
    
    # Get related entities from knowledge graph
    related_entities = []
    for entity in entities:
        related = neo4j_client.get_related_entities(entity)
        related_entities.extend([r["name"] for r in related])
    
    # Expand query with related entities
    expanded_query = query + " " + " ".join(related_entities)
    
    # Retrieve documents
    docs = vector_store.retrieve(expanded_query)
    
    # Generate answer
    answer = generate_answer(query, docs)
    return answer
```

---

## FastAPI RAG Service

### Complete FastAPI Application
```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

app = FastAPI(title="RAG API", version="1.0.0")

class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 3

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    confidence: Optional[float] = None

class RAGService:
    def __init__(self):
        # Initialize your RAG components
        self.vector_store = None  # Initialize vector store
        self.llm = None  # Initialize LLM
    
    def query(self, query: str, top_k: int = 3) -> QueryResponse:
        # Retrieve relevant documents
        docs = self.retrieve(query, top_k)
        
        # Generate answer
        answer = self.generate(query, docs)
        
        # Extract sources
        sources = [doc.metadata.get("source", "unknown") for doc in docs]
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            confidence=0.95
        )
    
    def retrieve(self, query: str, top_k: int):
        # Implementation
        pass
    
    def generate(self, query: str, docs: List):
        # Implementation
        pass

rag_service = RAGService()

@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    try:
        result = rag_service.query(request.query, request.top_k)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### FastAPI with Streaming
```python
from fastapi.responses import StreamingResponse
from openai import OpenAI

@app.post("/query/stream")
async def query_rag_stream(request: QueryRequest):
    async def generate():
        # Retrieve context
        docs = rag_service.retrieve(request.query, request.top_k)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Stream response
        client = OpenAI()
        stream = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"Context: {context}\n\nQuestion: {request.query}"}
            ],
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    
    return StreamingResponse(generate(), media_type="text/plain")
```

---

## Docker Deployment

### Dockerfile
```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose port
EXPOSE 8000

# Run application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Docker Compose
```yaml
version: '3.8'

services:
  rag-api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - PINECONE_API_KEY=${PINECONE_API_KEY}
    volumes:
      - ./data:/app/data
  
  neo4j:
    image: neo4j:5.0
    ports:
      - "7474:7474"
      - "7687:7687"
    environment:
      - NEO4J_AUTH=neo4j/password
    volumes:
      - neo4j_data:/data

volumes:
  neo4j_data:
```

### Requirements.txt
```txt
fastapi==0.104.1
uvicorn==0.24.0
openai==1.3.0
langchain==0.1.0
langchain-openai==0.0.2
pinecone-client==2.2.4
sentence-transformers==2.2.2
neo4j==5.14.0
pydantic==2.5.0
python-dotenv==1.0.0
```

---

## Testing Examples

### Unit Tests
```python
import pytest
from rag_service import RAGService

def test_retrieval():
    rag = RAGService()
    docs = rag.retrieve("test query", top_k=3)
    assert len(docs) <= 3
    assert all(hasattr(doc, 'page_content') for doc in docs)

def test_generation():
    rag = RAGService()
    answer = rag.generate("test query", [])
    assert isinstance(answer, str)
    assert len(answer) > 0

@pytest.mark.asyncio
async def test_api_endpoint():
    from fastapi.testclient import TestClient
    from main import app
    
    client = TestClient(app)
    response = client.post("/query", json={"query": "test"})
    assert response.status_code == 200
    assert "answer" in response.json()
```

---

## Performance Optimization

### Caching
```python
from functools import lru_cache
import hashlib

@lru_cache(maxsize=1000)
def cached_embedding(text):
    return get_embeddings([text])[0]

def get_cached_embedding(text):
    # Use hash for cache key
    text_hash = hashlib.md5(text.encode()).hexdigest()
    return cached_embedding(text)
```

### Batch Processing
```python
def batch_embed(texts, batch_size=100):
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch_embeddings = get_embeddings(batch)
        embeddings.extend(batch_embeddings)
    return embeddings
```

### Async Processing
```python
import asyncio
from openai import AsyncOpenAI

async def async_embed(texts):
    client = AsyncOpenAI()
    tasks = [client.embeddings.create(model="text-embedding-ada-002", input=text) 
             for text in texts]
    results = await asyncio.gather(*tasks)
    return [r.data[0].embedding for r in results]
```

---

These code examples cover the key concepts you'll need for the interview. Practice implementing them and understanding how they work together!
