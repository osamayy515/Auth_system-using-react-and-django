# Quick Reference Cheat Sheet - Senior Python AI/ML Developer

## 🚀 Last-Minute Review (30 Minutes Before Interview)

### 1. Python Core Concepts

**Key Points:**
- **PEP 8**: Style guide (snake_case for functions, PascalCase for classes)
- **Type Hints**: `def predict(features: List[float]) -> np.ndarray:`
- **GIL**: Use multiprocessing for CPU-bound, threading for I/O-bound
- **Decorators**: `@staticmethod`, `@classmethod`, `@property`
- **Async**: `async def`, `await`, `asyncio.gather()` for concurrency

**One-Liner Answers:**
- Q: "How do you handle CPU-intensive tasks?"
- A: "Use multiprocessing.Pool for parallel processing since Python's GIL prevents true threading for CPU-bound tasks."

---

### 2. ML Fundamentals

**Overfitting Solutions:**
- Regularization (L1/L2)
- Cross-validation
- More training data
- Dropout (neural networks)
- Early stopping
- Feature selection
- Ensemble methods

**Imbalanced Data:**
- SMOTE (oversampling)
- Random undersampling
- Class weights in models
- Adjust decision threshold
- Use F1/PR-AUC instead of accuracy

**Model Evaluation:**
```python
# Don't just use accuracy!
from sklearn.metrics import classification_report, roc_auc_score, f1_score
```

---

### 3. Framework Comparison

| Use Case | Framework | Why |
|----------|-----------|-----|
| Tabular data | Scikit-learn | Simple, fast, proven |
| Production DL | TensorFlow | TF Serving, TFLite, mature |
| Research DL | PyTorch | Pythonic, flexible, debugging |
| Modern API | FastAPI | Async, auto-docs, validation |
| Full web app | Django | Batteries included, ORM, admin |
| Microservice | Flask | Lightweight, flexible |

---

### 4. Cloud Deployment

**AWS SageMaker:**
```python
# Key steps:
1. Package model (tar.gz)
2. Upload to S3
3. Create SageMaker model
4. Deploy to endpoint
5. Enable auto-scaling
```

**AWS Lambda (Serverless):**
- Max 15 min timeout, 10GB memory
- Use /tmp for model storage (512MB)
- Warm starts: cache model in global scope
- Good for: Infrequent, lightweight inference

**GCP Vertex AI:**
- Similar to SageMaker but GCP-native
- Cloud Run for containerized deployments
- Better integration with TensorFlow

---

### 5. MLOps Pipeline

**Components:**
```
Data → Feature Store → Training → Model Registry → 
Deployment → Monitoring → Retraining
```

**Tools:**
- **Versioning**: DVC (data), MLflow (models), Git (code)
- **Tracking**: MLflow, Weights & Biases
- **Deployment**: TF Serving, TorchServe, BentoML
- **Monitoring**: Prometheus, Grafana, CloudWatch
- **Orchestration**: Airflow, Kubeflow

**Model Drift Detection:**
```python
# Statistical test
from scipy import stats
statistic, p_value = stats.ks_2samp(reference_data, current_data)
if p_value < 0.05:  # Drift detected!
```

---

### 6. API Best Practices

**RESTful Design:**
```
POST   /api/v1/predictions      # Create
GET    /api/v1/predictions/{id}  # Read
GET    /api/v1/models            # List
```

**Must-Haves:**
- Versioning (`/api/v1/`)
- Authentication (API keys, JWT)
- Rate limiting (100 req/hour)
- Error handling (consistent format)
- Documentation (OpenAPI/Swagger)
- Logging (request/response)
- Monitoring (latency, errors)

**FastAPI Auto-Documentation:**
```python
@app.post("/predict", response_model=PredictionOutput)
async def predict(input: PredictionInput):
    """Make prediction - automatically documented!"""
```

---

### 7. Docker & Kubernetes

**Dockerfile Essentials:**
```dockerfile
FROM python:3.9-slim          # Slim for smaller size
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
HEALTHCHECK CMD curl http://localhost:8000/health
CMD ["uvicorn", "main:app", "--host", "0.0.0.0"]
```

**Kubernetes Key Resources:**
- **Deployment**: Manages pods
- **Service**: Load balancer
- **HPA**: Auto-scaling (based on CPU/memory)
- **PVC**: Persistent storage
- **ConfigMap/Secret**: Configuration

---

### 8. System Design Patterns

**Scalability Patterns:**

1. **Caching**: Redis for frequently-requested predictions
2. **Request Batching**: Combine requests for efficiency
3. **Circuit Breaker**: Fail fast when service is down
4. **Load Balancing**: Distribute traffic across instances
5. **Async Processing**: Queue for long-running tasks

**Architecture for 1M predictions/day:**
```
CDN → API Gateway → Load Balancer → 
API Servers (N instances) → Model Serving → 
Redis Cache + S3 Model Storage
```

---

### 9. React Integration

**Key Hooks:**
```typescript
// Custom hook for ML predictions
const { predict, loading, error, result } = useMLPrediction();

// Usage
const handleSubmit = async () => {
  await predict({ features: [1, 2, 3] });
};
```

**API Service:**
```typescript
class MLApiService {
  async predict(data: PredictionRequest): Promise<PredictionResponse> {
    const response = await this.client.post('/predict', data);
    return response.data;
  }
}
```

---

### 10. Behavioral Questions (STAR Method)

**Template:**
- **S**ituation: "In my previous role at [company]..."
- **T**ask: "I was responsible for..."
- **A**ction: "I implemented X by doing Y and Z..."
- **R**esult: "This improved [metric] by [percentage]"

**Common Questions:**
1. **Debugging production issue**: 
   - Immediate: Rollback, stabilize
   - Investigation: Logs, metrics, data drift
   - Fix: Root cause, prevention measures
   - Result: Restored performance, added monitoring

2. **Technical decision**:
   - Gather requirements
   - Research alternatives (with comparison table)
   - POC/prototype
   - Team discussion (RFC document)
   - Document decision (ADR)

3. **Mentoring**:
   - Junior devs: Code reviews, pair programming, learning path
   - BDOs: Translate tech to business value, demos, ROI calculations

---

## 🎯 Key Talking Points

### Your Experience (Customize These)

1. **Parallel Projects**:
   "I've successfully managed 3+ ML projects simultaneously by using Agile methodology, clear prioritization, and effective delegation."

2. **AWS/GCP Experience**:
   "Deployed models on SageMaker with auto-scaling, achieving 99.9% uptime and <100ms p95 latency."

3. **MLOps**:
   "Implemented end-to-end MLOps pipeline with MLflow for tracking, automated retraining when accuracy drops >5%, and Prometheus monitoring."

4. **Mentoring**:
   "Mentored 5 junior developers through code reviews and technical workshops, helping them ship production-ready ML features."

5. **Full-Stack**:
   "Built React dashboards for model predictions with TypeScript for type safety, integrated with FastAPI backend."

---

## 💡 Quick Problem-Solving Framework

### For Coding Questions:
1. **Clarify**: Ask about constraints, edge cases
2. **Plan**: Outline approach before coding
3. **Code**: Write clean, commented code
4. **Test**: Walk through test cases
5. **Optimize**: Discuss time/space complexity

### For System Design:
1. **Requirements**: Functional + Non-functional
2. **High-Level**: Draw boxes and arrows
3. **Components**: Deep dive into each
4. **Data Flow**: How does data move?
5. **Trade-offs**: Discuss alternatives

### For ML Questions:
1. **Understand Data**: Size, features, distribution
2. **Baseline**: Start simple (logistic regression)
3. **Iterate**: Feature engineering, model selection
4. **Evaluate**: Appropriate metrics for problem
5. **Deploy**: Consider production constraints

---

## ⚡ Common Pitfalls to Avoid

1. ❌ Jumping to complex solutions (start simple!)
2. ❌ Ignoring edge cases and error handling
3. ❌ Not asking clarifying questions
4. ❌ Forgetting about scalability
5. ❌ Using accuracy for imbalanced datasets
6. ❌ Not considering production constraints
7. ❌ Overengineering (YAGNI principle)
8. ❌ Not testing code

---

## 🔥 Power Phrases

- "In production, I've handled [scale] predictions with [latency] response time"
- "I implemented [solution] which improved [metric] by [X%]"
- "For this use case, I'd consider the trade-offs between [A] and [B]"
- "Let me start with a baseline approach and then optimize"
- "I'd monitor [these metrics] to detect issues early"
- "For production, we'd need to consider [scalability/reliability/maintainability]"

---

## 📊 Quick Numbers to Remember

- **Model Performance**: 90%+ accuracy is good (depends on baseline)
- **API Latency**: <100ms excellent, <500ms good, >1s needs work
- **Uptime**: 99.9% = 8.76 hours downtime/year
- **Throughput**: Can your system handle 10x current load?
- **Model Size**: <100MB for mobile, <1GB for server
- **Training Time**: Daily retraining OK, real-time is hard

---

## 🎤 Your Questions for Interviewer

Pick 3-5 based on the conversation:

**Technical:**
- "What's your current ML infrastructure stack?"
- "How do you handle model versioning and deployment?"
- "What are your biggest scaling challenges?"

**Team:**
- "What's the team composition?"
- "How do you handle knowledge sharing?"
- "What's the typical sprint length?"

**Role:**
- "What projects would I work on initially?"
- "How is success measured for this role?"
- "What's the biggest challenge for this position?"

**Work Environment:**
- "How do you support work-life balance during night shifts (6 PM - 2 AM)?"
- "What's the career growth path?"
- "How do you support continuous learning?"

---

## ✅ Pre-Interview Checklist (Last 10 Minutes)

- [ ] Reviewed job description key requirements
- [ ] Prepared 3 STAR stories
- [ ] Listed 5 questions to ask interviewer
- [ ] Tested video/audio (if remote)
- [ ] Have pen and paper ready
- [ ] Glass of water nearby
- [ ] Closed distracting tabs/apps
- [ ] Phone on silent
- [ ] Confident and relaxed 😊

---

## 🎯 Most Important Takeaway

**Be yourself. Be honest. Show enthusiasm.**

It's okay to say:
- "I haven't used that specific tool, but I've worked with similar ones..."
- "I don't know the answer, but here's how I'd figure it out..."
- "That's an interesting problem, let me think through it..."

They're evaluating:
1. Problem-solving ability ✅
2. Communication skills ✅
3. Learning attitude ✅
4. Technical depth ✅
5. Cultural fit ✅

---

**You've got this! 🚀**

Remember: Preparation reduces anxiety. You've prepared well.
Now go show them what you know!

---

*Print this page or keep it open for a final review before your interview.*
