# Quick Reference Cheat Sheet - Generative AI & RAG Interview

## Key Concepts (30-second answers)

### RAG (Retrieval-Augmented Generation)
- **What**: Combines retrieval (finding relevant docs) + generation (LLM creates answer)
- **Why**: Reduces hallucinations, uses up-to-date info, domain-specific knowledge
- **Pipeline**: Load → Chunk → Embed → Store → Retrieve → Augment → Generate

### LLMs
- **Architecture**: Transformer-based (attention mechanism)
- **Training**: Self-supervised learning (next token prediction)
- **Fine-tuning**: LoRA, QLoRA for efficient adaptation
- **Key Models**: GPT-4, Claude, Llama, Mistral

### Vector Databases
- **Purpose**: Fast similarity search for embeddings
- **Popular**: Pinecone, Weaviate, Chroma, Qdrant, Milvus
- **Use Case**: Store document embeddings for RAG retrieval

### LangChain
- **Purpose**: Framework for building LLM applications
- **Components**: LLMs, Chains, Agents, Memory, Vector Stores
- **Use Case**: Simplify RAG pipeline implementation

### Prompt Engineering
- **Best Practices**: Be specific, use few-shot examples, chain-of-thought
- **Techniques**: Role-playing, structured output, iterative refinement
- **Temperature**: Lower (0-0.3) for factual, higher (0.7-1) for creative

---

## Common Interview Questions (Quick Answers)

### Q: Explain RAG in simple terms
**A**: RAG finds relevant information from documents and gives it to an LLM as context to generate accurate answers. Like giving a student reference books before an exam.

### Q: How do you improve RAG performance?
**A**: 
1. Better chunking (semantic, overlapping)
2. Enhanced retrieval (hybrid search, re-ranking)
3. Better prompts (clear instructions, citations)
4. Post-processing (validation, confidence scoring)

### Q: What's the difference between fine-tuning and RAG?
**A**: 
- **Fine-tuning**: Retrain model weights on new data (expensive, slow updates)
- **RAG**: Use model as-is, retrieve context (cheaper, real-time updates)

### Q: How do you handle hallucinations?
**A**: 
1. Use RAG to ground in documents
2. Ask for citations in prompts
3. Validate responses against sources
4. Lower temperature for factual tasks
5. Self-consistency (multiple samples)

### Q: Compare vector search vs keyword search
**A**: 
- **Vector**: Semantic similarity, understands meaning, handles synonyms
- **Keyword**: Exact matches, fast, good for structured data
- **Hybrid**: Best of both worlds

### Q: What is a knowledge graph?
**A**: Graph structure representing entities (nodes) and relationships (edges). Enhances RAG by providing structured context and enabling multi-hop reasoning.

### Q: When to use FastAPI vs Flask vs Django?
**A**: 
- **FastAPI**: Modern APIs, async, auto-docs, high performance
- **Flask**: Simple APIs, prototypes, flexible
- **Django**: Full web apps, admin panel, ORM

### Q: How do you deploy an LLM application?
**A**: 
1. Containerize with Docker
2. Build API (FastAPI/Flask)
3. Deploy to cloud (AWS/GCP/Azure)
4. Use Kubernetes for orchestration
5. Monitor (latency, errors, costs)
6. Implement caching and rate limiting

---

## Technical Stack Quick Reference

### Python Libraries
```python
# OpenAI
from openai import OpenAI
client = OpenAI(api_key="key")

# LangChain
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA

# Hugging Face
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

# Vector DBs
import pinecone
import chromadb

# Neo4j
from neo4j import GraphDatabase

# FastAPI
from fastapi import FastAPI
```

### Key Parameters
- **Temperature**: 0 (deterministic) to 2 (creative)
- **Top-k**: Number of top tokens to consider
- **Top-p**: Nucleus sampling threshold
- **Max tokens**: Maximum response length

---

## Architecture Patterns

### Simple RAG
```
Query → Embed → Vector Search → Retrieve Docs → Format Prompt → LLM → Answer
```

### Advanced RAG
```
Query → Query Expansion → Embed → Vector Search → Re-rank → Retrieve Docs 
→ Knowledge Graph Enrichment → Format Prompt → LLM → Validate → Answer
```

### Multi-Agent RAG
```
Query → Router Agent → Specialized Agents (Search, Calculator, etc.) 
→ Aggregator → Final Answer
```

---

## Common Pitfalls & Solutions

### Problem: Poor retrieval quality
**Solution**: 
- Improve chunking strategy
- Use hybrid search (vector + keyword)
- Implement re-ranking
- Tune top-k parameter

### Problem: Context window limits
**Solution**: 
- Better chunking (smaller, focused chunks)
- Summarize retrieved docs
- Use sliding window
- Prioritize most relevant chunks

### Problem: High latency
**Solution**: 
- Cache embeddings
- Use async processing
- Batch requests
- Optimize vector search (indexing)

### Problem: High costs
**Solution**: 
- Cache common queries
- Use smaller models when possible
- Optimize prompt length
- Implement rate limiting

---

## Key Metrics to Track

- **Retrieval Metrics**: Precision@K, Recall@K, MRR
- **Generation Metrics**: BLEU, ROUGE, BERTScore
- **System Metrics**: Latency, Throughput, Error Rate
- **Cost Metrics**: Tokens used, API calls, Storage

---

## Learning Resources Quick Links

### Documentation
- OpenAI: platform.openai.com/docs
- LangChain: python.langchain.com
- Hugging Face: huggingface.co/docs/transformers
- Pinecone: docs.pinecone.io
- Neo4j: neo4j.com/docs

### Courses
- DeepLearning.AI LangChain Course
- Hugging Face NLP Course
- Fast.ai Practical Deep Learning

### Communities
- LangChain Discord
- Hugging Face Forums
- r/LocalLLaMA (Reddit)

---

## Before Interview Checklist

- [ ] Understand RAG pipeline end-to-end
- [ ] Know OpenAI API endpoints and parameters
- [ ] Familiar with LangChain components
- [ ] Understand vector databases and similarity search
- [ ] Know prompt engineering best practices
- [ ] Can explain knowledge graphs and Neo4j
- [ ] Understand API development (FastAPI)
- [ ] Know deployment strategies (Docker, cloud)
- [ ] Can discuss performance optimization
- [ ] Ready to code examples on the spot

---

## Sample Project Ideas (Mention in Interview)

1. **Domain-Specific RAG**: Build RAG for medical/legal/finance documents
2. **Multi-Modal RAG**: Combine text, images, and structured data
3. **Conversational RAG**: Chatbot with memory and context
4. **Knowledge Graph RAG**: Integrate Neo4j for enhanced retrieval
5. **Production RAG API**: Scalable FastAPI service with monitoring

---

## Key Talking Points

1. **Experience**: Mention specific projects, challenges faced, solutions implemented
2. **Technical Depth**: Show understanding of underlying concepts, not just tools
3. **Problem-Solving**: Discuss how you approach optimization and debugging
4. **Scalability**: Talk about handling production workloads, monitoring, costs
5. **Best Practices**: Mention testing, version control, documentation, security

---

**Good luck! You've got this! 🚀**
