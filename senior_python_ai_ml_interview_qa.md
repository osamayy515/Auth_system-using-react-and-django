# Senior Python (AI/ML) Developer - Interview Questions & Answers

## Table of Contents
1. [Python Development](#python-development)
2. [AI/ML Project Leadership](#aiml-project-leadership)
3. [Backend Development](#backend-development)
4. [Cloud Platforms & Deployment](#cloud-platforms--deployment)
5. [MLOps & Model Lifecycle Management](#mlops--model-lifecycle-management)
6. [AI/ML APIs & Services](#aiml-apis--services)
7. [Frontend Collaboration](#frontend-collaboration)
8. [CI/CD & DevOps](#cicd--devops)
9. [System Design & Architecture](#system-design--architecture)
10. [Code Quality & Best Practices](#code-quality--best-practices)
11. [Testing & Debugging](#testing--debugging)
12. [Performance Optimization](#performance-optimization)

---

## Python Development

### Q1: Explain Python's GIL (Global Interpreter Lock) and its implications for AI/ML workloads. How would you work around its limitations?

**Answer:**
The Global Interpreter Lock (GIL) is a mutex that protects access to Python objects, preventing multiple native threads from executing Python bytecodes simultaneously. This means that even in multi-threaded Python programs, only one thread can execute Python code at a time.

**Implications for AI/ML:**
- CPU-bound ML tasks don't benefit from Python threading
- NumPy, SciPy, and ML libraries often release the GIL during C-level operations
- GPU computations (CUDA) bypass the GIL entirely
- I/O-bound operations (data loading, API calls) can still benefit from threading

**Workarounds:**
1. **Multiprocessing**: Use `multiprocessing` module for CPU-bound tasks
   ```python
   from multiprocessing import Pool
   def train_model(data_chunk):
       # Model training logic
       pass
   
   with Pool(processes=4) as pool:
       results = pool.map(train_model, data_chunks)
   ```

2. **Async/Await**: For I/O-bound operations
   ```python
   import asyncio
   async def fetch_data(url):
       async with aiohttp.ClientSession() as session:
           async with session.get(url) as response:
               return await response.json()
   ```

3. **Native Extensions**: Use Cython or C extensions that release the GIL
4. **Distributed Computing**: Use frameworks like Dask, Ray, or Spark
5. **GPU Acceleration**: Leverage CUDA/ROCm for parallel computations

### Q2: Describe Python's memory management and how you'd optimize memory usage in large-scale ML pipelines.

**Answer:**
Python uses automatic memory management with reference counting and a cyclic garbage collector.

**Memory Management:**
- Reference counting: Objects are deallocated when reference count reaches zero
- Generational garbage collection: Handles circular references
- Memory pools: Small objects are allocated from pools to reduce fragmentation

**Optimization Strategies:**

1. **Generators for Large Datasets**:
   ```python
   def data_generator(file_path, batch_size=1000):
       with open(file_path) as f:
           batch = []
           for line in f:
               batch.append(process_line(line))
               if len(batch) >= batch_size:
                   yield batch
                   batch = []
           if batch:
               yield batch
   ```

2. **Memory-Mapped Files**:
   ```python
   import numpy as np
   data = np.memmap('large_array.dat', dtype='float32', mode='r', shape=(1000000, 1000))
   ```

3. **Explicit Memory Management**:
   ```python
   import gc
   del large_object
   gc.collect()
   ```

4. **Data Type Optimization**:
   ```python
   # Use appropriate dtypes
   df['column'] = df['column'].astype('int32')  # Instead of int64
   df['column'] = df['column'].astype('float32')  # Instead of float64
   ```

5. **Chunked Processing**: Process data in batches rather than loading everything into memory

### Q3: Explain Python decorators and provide examples of how you'd use them in ML/AI applications.

**Answer:**
Decorators are functions that modify or extend the behavior of other functions without permanently modifying them.

**Common Use Cases in ML/AI:**

1. **Timing and Profiling**:
   ```python
   import time
   from functools import wraps
   
   def timing_decorator(func):
       @wraps(func)
       def wrapper(*args, **kwargs):
           start = time.time()
           result = func(*args, **kwargs)
           end = time.time()
           print(f"{func.__name__} took {end - start:.2f} seconds")
           return result
       return wrapper
   
   @timing_decorator
   def train_model(data):
       # Training logic
       pass
   ```

2. **Model Caching**:
   ```python
   import pickle
   import hashlib
   from functools import lru_cache
   
   def model_cache(func):
       cache = {}
       @wraps(func)
       def wrapper(*args, **kwargs):
           key = hashlib.md5(str(args).encode()).hexdigest()
           if key not in cache:
               cache[key] = func(*args, **kwargs)
           return cache[key]
       return wrapper
   ```

3. **Input Validation**:
   ```python
   def validate_input(expected_shape):
       def decorator(func):
           @wraps(func)
           def wrapper(data, *args, **kwargs):
               if data.shape != expected_shape:
                   raise ValueError(f"Expected shape {expected_shape}, got {data.shape}")
               return func(data, *args, **kwargs)
           return wrapper
       return decorator
   
   @validate_input((1000, 784))
   def preprocess_data(data):
       # Preprocessing logic
       pass
   ```

4. **Retry Logic**:
   ```python
   import time
   from functools import wraps
   
   def retry(max_attempts=3, delay=1):
       def decorator(func):
           @wraps(func)
           def wrapper(*args, **kwargs):
               for attempt in range(max_attempts):
                   try:
                       return func(*args, **kwargs)
                   except Exception as e:
                       if attempt == max_attempts - 1:
                           raise
                       time.sleep(delay)
           return wrapper
       return decorator
   ```

### Q4: How would you implement a custom context manager for managing ML model resources?

**Answer:**
Context managers ensure proper resource cleanup using the `with` statement.

```python
from contextlib import contextmanager
import torch

class ModelContextManager:
    def __init__(self, model_path, device='cpu'):
        self.model_path = model_path
        self.device = device
        self.model = None
    
    def __enter__(self):
        self.model = torch.load(self.model_path, map_location=self.device)
        self.model.eval()
        return self.model
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        del self.model
        torch.cuda.empty_cache() if self.device == 'cuda' else None
        return False

# Usage
with ModelContextManager('model.pth', device='cuda') as model:
    predictions = model(input_data)

# Alternative using contextmanager decorator
@contextmanager
def gpu_model(model_path):
    model = torch.load(model_path, map_location='cuda')
    model.eval()
    try:
        yield model
    finally:
        del model
        torch.cuda.empty_cache()
```

---

## AI/ML Project Leadership

### Q5: Walk me through your approach to leading an end-to-end AI/ML project from conception to production.

**Answer:**
My approach follows a structured methodology:

**1. Problem Definition & Requirements Gathering**
- Understand business objectives and success metrics
- Define technical requirements and constraints
- Assess data availability and quality
- Identify stakeholders and their needs

**2. Data Exploration & Preparation**
- Exploratory Data Analysis (EDA)
- Data quality assessment and cleaning
- Feature engineering and selection
- Train/validation/test split strategy

**3. Model Development**
- Baseline model establishment
- Algorithm selection based on problem type
- Hyperparameter tuning (GridSearch, RandomSearch, Bayesian Optimization)
- Cross-validation and model evaluation
- Model interpretability analysis

**4. Model Validation & Testing**
- Holdout test set evaluation
- Performance metrics aligned with business goals
- Bias and fairness assessment
- Edge case testing

**5. Production Deployment**
- Model serialization and versioning
- API development (REST/gRPC)
- Containerization (Docker)
- CI/CD pipeline setup
- Infrastructure provisioning (Kubernetes, cloud services)

**6. Monitoring & Maintenance**
- Model performance monitoring
- Data drift detection
- Automated retraining pipelines
- A/B testing framework
- Alerting and incident response

**7. Documentation & Knowledge Transfer**
- Technical documentation
- Model cards and data sheets
- Runbooks for operations
- Team training and knowledge sharing

### Q6: How do you prioritize features and technical debt in ML projects?

**Answer:**
I use a framework balancing business value, technical risk, and resource constraints:

**Prioritization Matrix:**
1. **Business Impact**: Revenue, user experience, cost savings
2. **Technical Risk**: Complexity, dependencies, uncertainty
3. **Urgency**: Deadlines, dependencies, competitive pressure
4. **Effort**: Time and resources required

**Technical Debt Management:**
- **High Priority**: Issues affecting model performance, data quality, or system reliability
- **Medium Priority**: Code refactoring, test coverage improvements, documentation gaps
- **Low Priority**: Code style, minor optimizations, nice-to-have features

**Approach:**
- Allocate 20-30% of sprint capacity to technical debt
- Address debt that blocks new features first
- Refactor incrementally alongside feature development
- Document known technical debt and create tickets
- Regular architecture reviews to identify systemic issues

### Q7: Describe a challenging ML project you led. What were the key challenges and how did you overcome them?

**Answer:**
**Project**: Real-time fraud detection system for financial transactions

**Challenges & Solutions:**

1. **Class Imbalance (99.5% legitimate, 0.5% fraud)**
   - Solution: Used SMOTE for oversampling, class weights in loss function, and ensemble methods
   - Result: Improved recall from 60% to 92% while maintaining precision

2. **Latency Requirements (<100ms prediction time)**
   - Solution: Model quantization, feature caching, and optimized inference pipeline
   - Result: Achieved 45ms average latency

3. **Concept Drift**
   - Solution: Implemented automated retraining pipeline with drift detection
   - Result: Model performance maintained within 2% F1-score over 6 months

4. **Data Privacy & Compliance**
   - Solution: Federated learning approach, differential privacy, and secure multi-party computation
   - Result: Compliant with GDPR and PCI-DSS requirements

5. **Stakeholder Alignment**
   - Solution: Regular demos, clear metrics dashboard, and business impact reports
   - Result: Increased stakeholder confidence and faster decision-making

---

## Backend Development

### Q8: Compare Django, Flask, and FastAPI for ML/AI API development. When would you choose each?

**Answer:**

**Django:**
- **Best for**: Full-stack applications, admin interfaces, complex authentication
- **Pros**: Built-in ORM, admin panel, authentication, comprehensive ecosystem
- **Cons**: Heavier, more opinionated, slower for simple APIs
- **Use case**: When you need a complete web application with ML features

**Flask:**
- **Best for**: Lightweight APIs, microservices, rapid prototyping
- **Pros**: Minimal, flexible, easy to learn, extensive extensions
- **Cons**: More manual setup, fewer built-in features
- **Use case**: Simple ML APIs, microservices architecture

**FastAPI:**
- **Best for**: High-performance ML APIs, async operations, automatic API documentation
- **Pros**: Fast (comparable to Node.js), automatic OpenAPI docs, async support, type hints, data validation
- **Cons**: Newer ecosystem, less mature than Django/Flask
- **Use case**: Production ML APIs requiring high throughput and async capabilities

**Example FastAPI ML Service:**
```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib

app = FastAPI()
model = joblib.load('model.pkl')

class PredictionRequest(BaseModel):
    features: list[float]
    
class PredictionResponse(BaseModel):
    prediction: float
    probability: float

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    try:
        features = np.array(request.features).reshape(1, -1)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0].max()
        return PredictionResponse(
            prediction=float(prediction),
            probability=float(probability)
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
```

### Q9: How would you design a RESTful API for a ML model serving system?

**Answer:**

**API Design Principles:**
1. **Resource-Based URLs**: `/api/v1/models/{model_id}/predict`
2. **HTTP Methods**: POST for predictions, GET for model info, PUT for updates
3. **Versioning**: URL-based (`/api/v1/`) or header-based
4. **Stateless**: Each request contains all necessary information
5. **Error Handling**: Consistent error responses with appropriate HTTP status codes

**Implementation:**

```python
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import Optional
import time

app = FastAPI(title="ML Model Serving API", version="1.0.0")

class PredictionRequest(BaseModel):
    model_id: str = Field(..., description="Model identifier")
    features: list[float] = Field(..., description="Input features")
    return_probabilities: bool = Field(False, description="Return class probabilities")

class PredictionResponse(BaseModel):
    model_id: str
    prediction: float
    probabilities: Optional[dict] = None
    inference_time_ms: float
    timestamp: str

class ModelInfo(BaseModel):
    model_id: str
    version: str
    input_shape: list[int]
    output_shape: list[int]
    created_at: str

@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    start_time = time.time()
    
    # Load model (in production, use model registry)
    model = load_model(request.model_id)
    
    # Validate input
    if len(request.features) != model.input_dim:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {model.input_dim} features, got {len(request.features)}"
        )
    
    # Make prediction
    prediction = model.predict(request.features)
    probabilities = None
    if request.return_probabilities:
        probabilities = model.predict_proba(request.features)
    
    inference_time = (time.time() - start_time) * 1000
    
    return PredictionResponse(
        model_id=request.model_id,
        prediction=float(prediction),
        probabilities=probabilities,
        inference_time_ms=inference_time,
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S")
    )

@app.get("/api/v1/models/{model_id}", response_model=ModelInfo)
async def get_model_info(model_id: str):
    model = load_model(model_id)
    return ModelInfo(
        model_id=model_id,
        version=model.version,
        input_shape=model.input_shape,
        output_shape=model.output_shape,
        created_at=model.created_at
    )
```

**Best Practices:**
- Rate limiting
- Authentication/Authorization (API keys, OAuth)
- Request validation
- Response caching for identical requests
- Logging and monitoring
- Health checks endpoint
- Batch prediction endpoint for efficiency

### Q10: How would you implement authentication and authorization for ML APIs?

**Answer:**

**1. API Key Authentication:**
```python
from fastapi import Security, HTTPException, Depends
from fastapi.security import APIKeyHeader
import hashlib

api_key_header = APIKeyHeader(name="X-API-Key")

def verify_api_key(api_key: str = Security(api_key_header)):
    # In production, check against database/cache
    valid_keys = {"user123": "read", "admin456": "admin"}
    
    if api_key not in valid_keys:
        raise HTTPException(status_code=403, detail="Invalid API key")
    
    return {"api_key": api_key, "role": valid_keys[api_key]}

@app.post("/api/v1/predict")
async def predict(
    request: PredictionRequest,
    auth: dict = Depends(verify_api_key)
):
    # Check permissions
    if auth["role"] not in ["read", "admin"]:
        raise HTTPException(status_code=403, detail="Insufficient permissions")
    
    # Process prediction
    return make_prediction(request)
```

**2. JWT Token Authentication:**
```python
from jose import JWTError, jwt
from datetime import datetime, timedelta

SECRET_KEY = "your-secret-key"
ALGORITHM = "HS256"

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def verify_token(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")
```

**3. Role-Based Access Control (RBAC):**
```python
from enum import Enum

class Role(str, Enum):
    USER = "user"
    ADMIN = "admin"
    DATA_SCIENTIST = "data_scientist"

def require_role(required_role: Role):
    def role_checker(current_user: dict = Depends(get_current_user)):
        if current_user["role"] != required_role.value:
            raise HTTPException(status_code=403, detail="Insufficient permissions")
        return current_user
    return role_checker

@app.post("/api/v1/models/{model_id}/retrain")
async def retrain_model(
    model_id: str,
    user: dict = Depends(require_role(Role.ADMIN))
):
    # Retrain model logic
    pass
```

---

## Cloud Platforms & Deployment

### Q11: Compare AWS SageMaker, GCP Vertex AI, and Azure ML for model deployment. What are the key considerations?

**Answer:**

**AWS SageMaker:**
- **Strengths**: Comprehensive MLOps, built-in algorithms, AutoML, endpoint management
- **Best for**: AWS-native organizations, complex ML pipelines
- **Key Features**: 
  - SageMaker Endpoints (real-time/batch)
  - SageMaker Pipelines
  - Model Registry
  - Feature Store
  - Experiments and Model Monitor

**GCP Vertex AI:**
- **Strengths**: Unified platform, AutoML, explainability, integration with GCP services
- **Best for**: GCP-native organizations, need for explainability
- **Key Features**:
  - Vertex AI Prediction (online/batch)
  - Vertex AI Pipelines
  - Model Registry
  - Feature Store
  - Explainable AI

**Azure ML:**
- **Strengths**: Enterprise integration, Azure DevOps integration, strong security
- **Best for**: Microsoft ecosystem, enterprise compliance needs
- **Key Features**:
  - Azure ML Endpoints
  - MLflow integration
  - Model Registry
  - Automated ML

**Key Considerations:**
1. **Existing Cloud Infrastructure**: Choose platform aligned with current stack
2. **Cost**: Compare pricing models (pay-per-use vs. reserved capacity)
3. **Features**: Evaluate specific ML capabilities needed
4. **Integration**: Consider CI/CD, monitoring, and data pipeline integration
5. **Vendor Lock-in**: Assess portability requirements
6. **Team Expertise**: Consider team's familiarity with platform

### Q12: How would you deploy a ML model on AWS SageMaker?

**Answer:**

**1. Model Preparation:**
```python
import joblib
import sagemaker
from sagemaker.sklearn import SKLearnModel

# Save model
joblib.dump(model, 'model.joblib')

# Create SageMaker model
sklearn_model = SKLearnModel(
    model_data='s3://bucket/model.joblib',
    role=sagemaker.get_execution_role(),
    entry_point='inference.py',
    framework_version='0.24-1',
    py_version='py3'
)
```

**2. Inference Script (`inference.py`):**
```python
import joblib
import os

def model_fn(model_dir):
    model = joblib.load(os.path.join(model_dir, 'model.joblib'))
    return model

def input_fn(request_body, request_content_type):
    import json
    import numpy as np
    
    if request_content_type == 'application/json':
        data = json.loads(request_body)
        return np.array(data['features'])
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data, model):
    return model.predict(input_data)

def output_fn(prediction, content_type):
    import json
    return json.dumps({'prediction': prediction.tolist()})
```

**3. Deploy Endpoint:**
```python
predictor = sklearn_model.deploy(
    initial_instance_count=1,
    instance_type='ml.m5.large',
    endpoint_name='my-model-endpoint'
)

# Make prediction
response = predictor.predict({'features': [1.0, 2.0, 3.0]})
```

**4. Production Best Practices:**
- Use SageMaker Model Registry for versioning
- Implement A/B testing with production variants
- Set up CloudWatch monitoring and alarms
- Configure auto-scaling based on traffic
- Use multi-model endpoints for cost efficiency
- Implement canary deployments for gradual rollouts

### Q13: How would you deploy ML models on GCP using Cloud Run or GKE?

**Answer:**

**Option 1: Cloud Run (Serverless)**

**Dockerfile:**
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model.pkl .
COPY app.py .

CMD ["python", "app.py"]
```

**FastAPI App (`app.py`):**
```python
from fastapi import FastAPI
import joblib
import os

app = FastAPI()
model = joblib.load('model.pkl')

@app.post("/predict")
async def predict(features: list[float]):
    prediction = model.predict([features])[0]
    return {"prediction": float(prediction)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
```

**Deploy:**
```bash
gcloud builds submit --tag gcr.io/PROJECT_ID/model-service
gcloud run deploy model-service \
  --image gcr.io/PROJECT_ID/model-service \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

**Option 2: GKE (Kubernetes)**

**Deployment YAML:**
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ml-model-service
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ml-model-service
  template:
    metadata:
      labels:
        app: ml-model-service
    spec:
      containers:
      - name: model-service
        image: gcr.io/PROJECT_ID/model-service:latest
        ports:
        - containerPort: 8080
        resources:
          requests:
            memory: "512Mi"
            cpu: "500m"
          limits:
            memory: "1Gi"
            cpu: "1000m"
        env:
        - name: MODEL_PATH
          value: "/models/model.pkl"
---
apiVersion: v1
kind: Service
metadata:
  name: ml-model-service
spec:
  selector:
    app: ml-model-service
  ports:
  - port: 80
    targetPort: 8080
  type: LoadBalancer
```

**Deploy:**
```bash
kubectl apply -f deployment.yaml
```

**Considerations:**
- **Cloud Run**: Better for serverless, auto-scaling, pay-per-use
- **GKE**: Better for complex workloads, custom configurations, existing K8s infrastructure

---

## MLOps & Model Lifecycle Management

### Q14: Describe your approach to model versioning and model registry.

**Answer:**

**Model Versioning Strategy:**
1. **Semantic Versioning**: `major.minor.patch` (e.g., `v1.2.3`)
   - Major: Breaking changes, incompatible data formats
   - Minor: New features, improved performance
   - Patch: Bug fixes, minor improvements

2. **Metadata Tracking:**
   - Model architecture/hyperparameters
   - Training data version and statistics
   - Performance metrics (accuracy, F1, etc.)
   - Training environment (Python version, library versions)
   - Training duration and cost
   - Model artifacts (weights, configs)

**Implementation with MLflow:**
```python
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier

mlflow.set_tracking_uri("http://mlflow-server:5000")
mlflow.set_experiment("fraud_detection")

with mlflow.start_run():
    # Log parameters
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 10)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, max_depth=10)
    model.fit(X_train, y_train)
    
    # Log metrics
    accuracy = model.score(X_test, y_test)
    mlflow.log_metric("accuracy", accuracy)
    
    # Log model
    mlflow.sklearn.log_model(
        model, 
        "model",
        registered_model_name="FraudDetectionModel"
    )
    
    # Transition to production
    client = mlflow.tracking.MlflowClient()
    client.transition_model_version_stage(
        name="FraudDetectionModel",
        version=1,
        stage="Production"
    )
```

**Model Registry Best Practices:**
- Centralized registry (MLflow, SageMaker Model Registry, Vertex AI)
- Stage management (Staging → Production)
- Approval workflows for production deployments
- Lineage tracking (data → model → deployment)
- Automated testing before promotion
- Rollback capabilities

### Q15: How would you implement model monitoring in production?

**Answer:**

**Key Metrics to Monitor:**

1. **Performance Metrics:**
   - Prediction accuracy/error rates
   - Latency (p50, p95, p99)
   - Throughput (requests/second)
   - Error rates

2. **Data Quality:**
   - Data drift detection (statistical tests)
   - Feature distribution changes
   - Missing values
   - Outliers

3. **Model Drift:**
   - Prediction distribution shifts
   - Concept drift (label distribution changes)
   - Performance degradation over time

**Implementation:**

```python
import numpy as np
from scipy import stats
from prometheus_client import Counter, Histogram, Gauge
import logging

# Metrics
prediction_latency = Histogram('prediction_latency_seconds', 'Prediction latency')
prediction_errors = Counter('prediction_errors_total', 'Total prediction errors')
model_accuracy = Gauge('model_accuracy', 'Current model accuracy')

class ModelMonitor:
    def __init__(self, reference_data, reference_predictions):
        self.reference_data = reference_data
        self.reference_predictions = reference_predictions
        self.prediction_history = []
        
    def detect_data_drift(self, new_data, threshold=0.05):
        """Detect statistical drift using Kolmogorov-Smirnov test"""
        drift_detected = {}
        for feature in new_data.columns:
            ks_stat, p_value = stats.ks_2samp(
                self.reference_data[feature],
                new_data[feature]
            )
            if p_value < threshold:
                drift_detected[feature] = {
                    'ks_statistic': ks_stat,
                    'p_value': p_value
                }
        return drift_detected
    
    def detect_concept_drift(self, new_predictions, threshold=0.05):
        """Detect concept drift using prediction distribution"""
        ks_stat, p_value = stats.ks_2samp(
            self.reference_predictions,
            new_predictions
        )
        return p_value < threshold
    
    def monitor_prediction(self, prediction, latency, error=None):
        """Monitor individual prediction"""
        prediction_latency.observe(latency)
        self.prediction_history.append({
            'prediction': prediction,
            'latency': latency,
            'timestamp': time.time()
        })
        
        if error:
            prediction_errors.inc()
            logging.error(f"Prediction error: {error}")
        
        # Check for anomalies
        if len(self.prediction_history) > 1000:
            recent_predictions = [p['prediction'] for p in self.prediction_history[-1000:]]
            if self.detect_concept_drift(recent_predictions):
                logging.warning("Concept drift detected!")
                # Trigger alert
```

**Alerting Strategy:**
- Set thresholds for key metrics
- Use CloudWatch/Prometheus for metrics collection
- Integrate with PagerDuty/Slack for alerts
- Automated retraining triggers when drift detected

### Q16: Describe your approach to building automated retraining pipelines.

**Answer:**

**Pipeline Components:**

1. **Data Collection & Validation**
2. **Model Retraining**
3. **Model Evaluation**
4. **Model Comparison**
5. **Deployment Decision**
6. **Model Deployment**

**Implementation with Airflow:**

```python
from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta

default_args = {
    'owner': 'ml-team',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'retries': 1,
    'retry_delay': timedelta(minutes=5)
}

dag = DAG(
    'model_retraining_pipeline',
    default_args=default_args,
    description='Automated model retraining pipeline',
    schedule_interval=timedelta(days=7),  # Weekly retraining
    catchup=False
)

def collect_new_data(**context):
    """Collect new training data"""
    # Fetch data from data warehouse
    # Validate data quality
    # Store in training data store
    pass

def train_model(**context):
    """Train new model version"""
    # Load training data
    # Train model with hyperparameter tuning
    # Save model artifacts
    pass

def evaluate_model(**context):
    """Evaluate model performance"""
    # Load test data
    # Evaluate metrics
    # Compare with production model
    # Return evaluation results
    pass

def deploy_model(**context):
    """Deploy model if it outperforms current production"""
    # Check if new model is better
    # Deploy to staging
    # Run smoke tests
    # Deploy to production (canary or full)
    pass

collect_task = PythonOperator(
    task_id='collect_data',
    python_callable=collect_new_data,
    dag=dag
)

train_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag
)

evaluate_task = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model,
    dag=dag
)

deploy_task = PythonOperator(
    task_id='deploy_model',
    python_callable=deploy_model,
    dag=dag
)

collect_task >> train_task >> evaluate_task >> deploy_task
```

**Best Practices:**
- Scheduled retraining (time-based) and trigger-based (drift detection)
- A/B testing before full deployment
- Rollback capabilities
- Comprehensive logging and monitoring
- Cost optimization (spot instances, efficient resource usage)

---

## AI/ML APIs & Services

### Q17: How would you integrate Large Language Models (LLMs) into a production application?

**Answer:**

**Integration Patterns:**

1. **Direct API Integration (OpenAI, Anthropic):**
```python
import openai
from typing import List, Dict

class LLMService:
    def __init__(self, api_key: str, model: str = "gpt-4"):
        openai.api_key = api_key
        self.model = model
    
    def generate(self, prompt: str, max_tokens: int = 1000) -> str:
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            # Implement retry logic, fallback, error handling
            raise
    
    def batch_generate(self, prompts: List[str]) -> List[str]:
        # Implement batching for efficiency
        pass
```

2. **Self-Hosted LLM (using Hugging Face Transformers):**
```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class SelfHostedLLM:
    def __init__(self, model_name: str, device: str = "cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        self.device = device
    
    def generate(self, prompt: str, max_length: int = 100) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_return_sequences=1
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
```

**Production Considerations:**
- **Caching**: Cache common prompts/responses
- **Rate Limiting**: Implement rate limits to control costs
- **Error Handling**: Retry logic, fallback models, graceful degradation
- **Cost Optimization**: Prompt engineering, token limits, model selection
- **Security**: Input sanitization, output filtering, PII detection
- **Monitoring**: Latency, token usage, error rates, costs

### Q18: How would you build a RAG (Retrieval-Augmented Generation) system?

**Answer:**

**RAG Architecture:**

1. **Document Processing & Embedding:**
```python
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma

class RAGSystem:
    def __init__(self, documents_path: str):
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore = None
        self.load_documents(documents_path)
    
    def load_documents(self, path: str):
        # Load documents
        loader = PyPDFLoader(path)
        documents = loader.load()
        
        # Split into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(documents)
        
        # Create vector store
        self.vectorstore = Chroma.from_documents(
            chunks,
            self.embeddings
        )
    
    def retrieve_context(self, query: str, k: int = 5):
        """Retrieve relevant document chunks"""
        docs = self.vectorstore.similarity_search(query, k=k)
        return "\n\n".join([doc.page_content for doc in docs])
    
    def generate_answer(self, query: str):
        """Generate answer using retrieved context"""
        context = self.retrieve_context(query)
        
        prompt = f"""Based on the following context, answer the question.
        
        Context:
        {context}
        
        Question: {query}
        
        Answer:"""
        
        # Use LLM to generate answer
        answer = llm_service.generate(prompt)
        return answer
```

**Optimization Strategies:**
- **Hybrid Search**: Combine semantic and keyword search
- **Re-ranking**: Use cross-encoder to re-rank retrieved documents
- **Chunking Strategy**: Optimize chunk size and overlap
- **Metadata Filtering**: Filter by document type, date, etc.
- **Caching**: Cache embeddings and common queries

---

## Frontend Collaboration

### Q19: How would you collaborate with frontend developers when building ML-powered features?

**Answer:**

**Collaboration Approach:**

1. **API-First Design:**
   - Define API contracts early (OpenAPI/Swagger)
   - Share API documentation and examples
   - Use mock responses during frontend development

2. **Clear Communication:**
   - Regular sync meetings
   - Shared documentation (Confluence, Notion)
   - Demo sessions for new features

3. **Type Safety:**
   - Use TypeScript interfaces matching backend models
   - Share type definitions between teams
   - Validate API responses match contracts

**Example API Contract:**
```typescript
// Shared types
interface PredictionRequest {
  features: number[];
  model_id: string;
}

interface PredictionResponse {
  prediction: number;
  confidence: number;
  inference_time_ms: number;
}

// Frontend API client
class MLAPIClient {
  async predict(request: PredictionRequest): Promise<PredictionResponse> {
    const response = await fetch('/api/v1/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request)
    });
    return response.json();
  }
}
```

4. **Error Handling:**
   - Consistent error response format
   - Meaningful error messages
   - Proper HTTP status codes

5. **Performance Considerations:**
   - Streaming responses for long-running predictions
   - WebSocket for real-time updates
   - Optimistic UI updates where appropriate

### Q20: How would you handle real-time ML predictions in a React frontend?

**Answer:**

**Approach 1: Polling**
```javascript
import { useEffect, useState } from 'react';

function useMLPrediction(features) {
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  
  useEffect(() => {
    if (!features) return;
    
    setLoading(true);
    const interval = setInterval(async () => {
      try {
        const response = await fetch('/api/v1/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ features })
        });
        const data = await response.json();
        setPrediction(data);
        setLoading(false);
      } catch (error) {
        console.error('Prediction error:', error);
      }
    }, 1000); // Poll every second
    
    return () => clearInterval(interval);
  }, [features]);
  
  return { prediction, loading };
}
```

**Approach 2: WebSocket**
```javascript
import { useEffect, useState, useRef } from 'react';

function useRealtimeMLPrediction(features) {
  const [prediction, setPrediction] = useState(null);
  const ws = useRef(null);
  
  useEffect(() => {
    ws.current = new WebSocket('ws://localhost:8000/ws/predict');
    
    ws.current.onmessage = (event) => {
      const data = JSON.parse(event.data);
      setPrediction(data);
    };
    
    ws.current.onopen = () => {
      ws.current.send(JSON.stringify({ features }));
    };
    
    return () => {
      ws.current?.close();
    };
  }, [features]);
  
  return prediction;
}
```

**Approach 3: Server-Sent Events (SSE)**
```javascript
function useSSEMLPrediction(features) {
  const [prediction, setPrediction] = useState(null);
  
  useEffect(() => {
    const eventSource = new EventSource(
      `/api/v1/predict/stream?features=${JSON.stringify(features)}`
    );
    
    eventSource.onmessage = (event) => {
      const data = JSON.parse(event.data);
      setPrediction(data);
    };
    
    return () => eventSource.close();
  }, [features]);
  
  return prediction;
}
```

---

## CI/CD & DevOps

### Q21: How would you set up a CI/CD pipeline for ML models?

**Answer:**

**Pipeline Stages:**

1. **Code Quality & Testing**
2. **Model Training & Validation**
3. **Model Packaging**
4. **Integration Testing**
5. **Deployment**

**GitHub Actions Example:**

```yaml
name: ML Model CI/CD

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: '3.9'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install pytest pytest-cov
      
      - name: Run tests
        run: pytest tests/ --cov=src --cov-report=xml
      
      - name: Upload coverage
        uses: codecov/codecov-action@v2

  train-and-validate:
    runs-on: ubuntu-latest
    needs: test
    steps:
      - uses: actions/checkout@v2
      
      - name: Train model
        run: python scripts/train.py
      
      - name: Validate model
        run: python scripts/validate.py
        env:
          MIN_ACCURACY: 0.85
      
      - name: Save model artifacts
        uses: actions/upload-artifact@v2
        with:
          name: model-artifacts
          path: models/

  build-and-push:
    runs-on: ubuntu-latest
    needs: train-and-validate
    steps:
      - name: Build Docker image
        run: docker build -t ml-model:${{ github.sha }} .
      
      - name: Push to registry
        run: |
          echo "${{ secrets.DOCKER_PASSWORD }}" | docker login -u "${{ secrets.DOCKER_USERNAME }}" --password-stdin
          docker push ml-model:${{ github.sha }}

  deploy-staging:
    runs-on: ubuntu-latest
    needs: build-and-push
    if: github.ref == 'refs/heads/develop'
    steps:
      - name: Deploy to staging
        run: |
          kubectl set image deployment/ml-model ml-model=ml-model:${{ github.sha }} -n staging

  deploy-production:
    runs-on: ubuntu-latest
    needs: build-and-push
    if: github.ref == 'refs/heads/main'
    steps:
      - name: Deploy to production
        run: |
          kubectl set image deployment/ml-model ml-model=ml-model:${{ github.sha }} -n production
```

**Best Practices:**
- Automated testing at multiple levels (unit, integration, model validation)
- Model performance gates (minimum accuracy thresholds)
- Canary deployments for production
- Rollback capabilities
- Environment parity (dev → staging → prod)

### Q22: How would you containerize a ML model for deployment?

**Answer:**

**Dockerfile:**
```dockerfile
# Multi-stage build for optimization
FROM python:3.9-slim as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# Final stage
FROM python:3.9-slim

WORKDIR /app

# Copy Python dependencies from builder
COPY --from=builder /root/.local /root/.local

# Copy application code
COPY app.py .
COPY models/ ./models/
COPY config/ ./config/

# Make sure scripts are executable
ENV PATH=/root/.local/bin:$PATH

# Expose port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8080/health || exit 1

# Run application
CMD ["python", "app.py"]
```

**Optimization Strategies:**
- Multi-stage builds to reduce image size
- Use `.dockerignore` to exclude unnecessary files
- Layer caching (copy requirements.txt before code)
- Use specific base images (not `latest`)
- Minimize layers
- Use distroless images for production

**Docker Compose for Local Development:**
```yaml
version: '3.8'

services:
  ml-api:
    build: .
    ports:
      - "8080:8080"
    environment:
      - MODEL_PATH=/models/model.pkl
      - LOG_LEVEL=INFO
    volumes:
      - ./models:/models
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 30s
      timeout: 10s
      retries: 3
```

---

## System Design & Architecture

### Q23: Design a scalable ML model serving system that can handle 10,000 requests per second.

**Answer:**

**Architecture Components:**

1. **Load Balancer** (AWS ALB / GCP Load Balancer)
   - Distributes traffic across multiple API servers
   - Health checks and auto-scaling triggers

2. **API Servers** (Horizontal Scaling)
   - Stateless FastAPI/Flask services
   - Auto-scaling based on CPU/memory/request rate
   - Deployed on Kubernetes or managed services

3. **Model Cache Layer** (Redis)
   - Cache model objects in memory
   - Cache predictions for identical inputs
   - TTL-based invalidation

4. **Model Registry** (S3 / GCS)
   - Versioned model storage
   - Lazy loading of models

5. **Message Queue** (Kafka / RabbitMQ)
   - For batch predictions
   - Async processing for heavy workloads

6. **Monitoring & Logging**
   - Prometheus + Grafana for metrics
   - ELK stack for logging
   - Distributed tracing (Jaeger)

**Scalability Strategies:**

```python
# Model Manager with caching
from functools import lru_cache
import redis
import pickle

class ModelManager:
    def __init__(self):
        self.redis_client = redis.Redis(host='redis', port=6379)
        self.models = {}
    
    @lru_cache(maxsize=10)
    def load_model(self, model_id: str):
        """Load model with LRU cache"""
        if model_id in self.models:
            return self.models[model_id]
        
        # Load from S3/model registry
        model = load_from_registry(model_id)
        self.models[model_id] = model
        return model
    
    def predict_with_cache(self, model_id: str, features: tuple):
        """Predict with result caching"""
        cache_key = f"{model_id}:{hash(features)}"
        
        # Check cache
        cached = self.redis_client.get(cache_key)
        if cached:
            return pickle.loads(cached)
        
        # Make prediction
        model = self.load_model(model_id)
        prediction = model.predict(list(features))
        
        # Cache result (5 minute TTL)
        self.redis_client.setex(
            cache_key,
            300,
            pickle.dumps(prediction)
        )
        
        return prediction
```

**Performance Optimizations:**
- **Model Quantization**: Reduce model size and inference time
- **Batch Processing**: Process multiple requests together
- **GPU Acceleration**: Use GPUs for compute-intensive models
- **Connection Pooling**: Reuse database/API connections
- **Async Processing**: Use async/await for I/O operations

**Capacity Planning:**
- Each API server: ~500 req/s
- Need ~20 API servers for 10K req/s
- Add 30% buffer for peak traffic = ~26 servers
- Use auto-scaling to adjust dynamically

### Q24: How would you design a system for A/B testing ML models in production?

**Answer:**

**System Components:**

1. **Traffic Splitting Logic**
2. **Model Registry**
3. **Metrics Collection**
4. **Statistical Analysis**
5. **Decision Engine**

**Implementation:**

```python
import random
from typing import Dict, List
from dataclasses import dataclass
from datetime import datetime, timedelta

@dataclass
class Experiment:
    name: str
    model_a_id: str
    model_b_id: str
    split_ratio: float  # 0.5 = 50/50 split
    start_date: datetime
    end_date: datetime
    min_sample_size: int
    significance_level: float = 0.05

class ABTestingService:
    def __init__(self):
        self.experiments: Dict[str, Experiment] = {}
        self.metrics: Dict[str, List[Dict]] = {}
    
    def create_experiment(self, experiment: Experiment):
        """Register a new A/B test"""
        self.experiments[experiment.name] = experiment
        self.metrics[experiment.name] = []
    
    def assign_variant(self, experiment_name: str, user_id: str) -> str:
        """Assign user to variant A or B"""
        experiment = self.experiments[experiment_name]
        
        # Consistent assignment based on user_id hash
        hash_value = hash(f"{experiment_name}:{user_id}")
        variant = "A" if (hash_value % 100) < (experiment.split_ratio * 100) else "B"
        
        return variant
    
    def get_model_id(self, experiment_name: str, variant: str) -> str:
        """Get model ID for variant"""
        experiment = self.experiments[experiment_name]
        return experiment.model_a_id if variant == "A" else experiment.model_b_id
    
    def record_metric(self, experiment_name: str, variant: str, 
                     metric_name: str, value: float, metadata: Dict = None):
        """Record metric for analysis"""
        self.metrics[experiment_name].append({
            "variant": variant,
            "metric": metric_name,
            "value": value,
            "timestamp": datetime.now(),
            "metadata": metadata or {}
        })
    
    def analyze_results(self, experiment_name: str) -> Dict:
        """Perform statistical analysis"""
        experiment = self.experiments[experiment_name]
        metrics_data = self.metrics[experiment_name]
        
        # Group by variant
        variant_a_metrics = [m for m in metrics_data if m["variant"] == "A"]
        variant_b_metrics = [m for m in metrics_data if m["variant"] == "B"]
        
        # Check sample size
        if len(variant_a_metrics) < experiment.min_sample_size:
            return {"status": "insufficient_data"}
        
        # Perform statistical test (t-test, chi-square, etc.)
        from scipy import stats
        
        a_values = [m["value"] for m in variant_a_metrics]
        b_values = [m["value"] for m in variant_b_metrics]
        
        t_stat, p_value = stats.ttest_ind(a_values, b_values)
        
        result = {
            "status": "complete",
            "variant_a_mean": np.mean(a_values),
            "variant_b_mean": np.mean(b_values),
            "p_value": p_value,
            "significant": p_value < experiment.significance_level,
            "winner": "B" if np.mean(b_values) > np.mean(a_values) else "A"
        }
        
        return result
```

**Best Practices:**
- Consistent user assignment (hash-based)
- Statistical significance testing
- Minimum sample sizes
- Multiple metrics (accuracy, latency, business metrics)
- Gradual rollout (10% → 50% → 100%)
- Automatic rollback on performance degradation

---

## Code Quality & Best Practices

### Q25: How do you ensure code quality and maintainability in ML projects?

**Answer:**

**1. Code Organization:**
```
project/
├── src/
│   ├── data/
│   │   ├── loaders.py
│   │   └── preprocessors.py
│   ├── models/
│   │   ├── architectures.py
│   │   └── trainers.py
│   ├── evaluation/
│   │   └── metrics.py
│   └── api/
│       └── endpoints.py
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
├── notebooks/
│   └── exploration/
├── scripts/
│   ├── train.py
│   └── evaluate.py
├── configs/
│   └── model_config.yaml
└── requirements.txt
```

**2. Type Hints:**
```python
from typing import List, Dict, Optional, Tuple
import numpy as np

def preprocess_data(
    raw_data: List[Dict[str, float]],
    normalization: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess raw data for model training."""
    pass
```

**3. Documentation:**
```python
def train_model(
    X: np.ndarray,
    y: np.ndarray,
    hyperparameters: Dict[str, Any]
) -> sklearn.base.BaseEstimator:
    """
    Train a machine learning model.
    
    Args:
        X: Training features of shape (n_samples, n_features)
        y: Training labels of shape (n_samples,)
        hyperparameters: Dictionary of hyperparameters
        
    Returns:
        Trained model instance
        
    Raises:
        ValueError: If input shapes don't match
        
    Example:
        >>> X = np.array([[1, 2], [3, 4]])
        >>> y = np.array([0, 1])
        >>> model = train_model(X, y, {'n_estimators': 100})
    """
    pass
```

**4. Configuration Management:**
```python
# config.yaml
model:
  type: "random_forest"
  hyperparameters:
    n_estimators: 100
    max_depth: 10

data:
  train_path: "data/train.csv"
  test_path: "data/test.csv"

# config.py
from dataclasses import dataclass
from typing import Dict, Any
import yaml

@dataclass
class ModelConfig:
    type: str
    hyperparameters: Dict[str, Any]

@dataclass
class Config:
    model: ModelConfig
    data: Dict[str, str]
    
    @classmethod
    def from_yaml(cls, path: str) -> 'Config':
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(
            model=ModelConfig(**data['model']),
            data=data['data']
        )
```

**5. Error Handling:**
```python
class ModelTrainingError(Exception):
    """Base exception for model training errors"""
    pass

class InsufficientDataError(ModelTrainingError):
    """Raised when training data is insufficient"""
    pass

def train_model(X, y):
    if len(X) < 100:
        raise InsufficientDataError(f"Need at least 100 samples, got {len(X)}")
    
    try:
        # Training logic
        pass
    except Exception as e:
        raise ModelTrainingError(f"Training failed: {str(e)}") from e
```

**6. Testing:**
- Unit tests for individual functions
- Integration tests for pipelines
- Model validation tests (performance thresholds)
- Property-based testing for data transformations

**7. Code Reviews:**
- Clear PR descriptions
- Automated checks (linting, tests)
- Focus on logic, performance, and maintainability
- Knowledge sharing through reviews

---

## Testing & Debugging

### Q26: How would you test ML models and pipelines?

**Answer:**

**1. Unit Tests:**
```python
import pytest
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def test_preprocessing():
    """Test data preprocessing function"""
    raw_data = [[1, 2, 3], [4, 5, 6]]
    processed = preprocess_data(raw_data)
    
    assert processed.shape == (2, 3)
    assert np.allclose(processed.mean(axis=0), 0, atol=1e-6)  # Normalized

def test_model_training():
    """Test model training"""
    X = np.random.rand(100, 10)
    y = np.random.randint(0, 2, 100)
    
    model = train_model(X, y)
    
    assert model is not None
    assert hasattr(model, 'predict')
    
    predictions = model.predict(X)
    assert len(predictions) == len(y)
```

**2. Integration Tests:**
```python
def test_training_pipeline():
    """Test end-to-end training pipeline"""
    # Load test data
    data = load_data("tests/fixtures/sample_data.csv")
    
    # Run pipeline
    model = training_pipeline(data)
    
    # Validate outputs
    assert model is not None
    assert os.path.exists("models/trained_model.pkl")
    
    # Test predictions
    test_input = np.random.rand(1, 10)
    prediction = model.predict(test_input)
    assert prediction is not None
```

**3. Model Validation Tests:**
```python
def test_model_performance():
    """Test model meets performance requirements"""
    model = load_model("models/production_model.pkl")
    X_test, y_test = load_test_data()
    
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    assert accuracy >= 0.85, f"Accuracy {accuracy} below threshold 0.85"
    
    # Test on different data splits
    for split in range(5):
        X_split, y_split = get_data_split(split)
        acc = accuracy_score(y_split, model.predict(X_split))
        assert acc >= 0.80, f"Performance degraded on split {split}"
```

**4. Property-Based Testing:**
```python
from hypothesis import given, strategies as st

@given(
    st.lists(st.lists(st.floats(min_value=0, max_value=100), min_size=1, max_size=100), 
             min_size=1, max_size=1000)
)
def test_preprocessing_properties(data):
    """Test preprocessing maintains certain properties"""
    processed = preprocess_data(data)
    
    # Property 1: Same number of samples
    assert len(processed) == len(data)
    
    # Property 2: No NaN values
    assert not np.isnan(processed).any()
    
    # Property 3: No infinite values
    assert np.isfinite(processed).all()
```

**5. Data Validation Tests:**
```python
def test_data_quality():
    """Test data meets quality requirements"""
    data = load_data("data/train.csv")
    
    # Check for missing values
    assert data.isnull().sum().sum() == 0, "Data contains missing values"
    
    # Check for duplicates
    assert data.duplicated().sum() == 0, "Data contains duplicates"
    
    # Check data types
    assert all(data[col].dtype in [np.int64, np.float64] 
               for col in data.select_dtypes(include=[np.number]).columns)
    
    # Check value ranges
    for col in numeric_columns:
        assert data[col].min() >= 0, f"Negative values in {col}"
        assert data[col].max() <= 1000, f"Values too large in {col}"
```

### Q27: How would you debug a ML model that's performing poorly in production?

**Answer:**

**Debugging Process:**

1. **Reproduce the Issue:**
```python
# Collect production data samples
production_samples = collect_production_samples(n=1000)

# Reproduce predictions
production_predictions = model.predict(production_samples['features'])
production_labels = production_samples['labels']

# Calculate metrics
accuracy = accuracy_score(production_labels, production_predictions)
print(f"Production accuracy: {accuracy}")
```

2. **Compare with Training Performance:**
```python
# Load training data
train_predictions = model.predict(X_train)
train_accuracy = accuracy_score(y_train, train_predictions)

print(f"Training accuracy: {train_accuracy}")
print(f"Production accuracy: {accuracy}")
print(f"Gap: {train_accuracy - accuracy}")

# Identify performance gaps
if accuracy < train_accuracy - 0.1:
    print("Significant performance degradation detected!")
```

3. **Data Drift Analysis:**
```python
from scipy import stats

def analyze_data_drift(train_data, production_data):
    """Analyze statistical differences"""
    drift_report = {}
    
    for feature in train_data.columns:
        ks_stat, p_value = stats.ks_2samp(
            train_data[feature],
            production_data[feature]
        )
        
        if p_value < 0.05:
            drift_report[feature] = {
                'ks_statistic': ks_stat,
                'p_value': p_value,
                'train_mean': train_data[feature].mean(),
                'prod_mean': production_data[feature].mean()
            }
    
    return drift_report
```

4. **Error Analysis:**
```python
def analyze_errors(y_true, y_pred, X):
    """Analyze prediction errors"""
    errors = y_true != y_pred
    
    # Error rate by feature values
    error_analysis = {}
    for feature in X.columns:
        error_analysis[feature] = X[errors][feature].describe()
    
    # Confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Identify problematic samples
    problematic_indices = np.where(errors)[0]
    
    return {
        'error_rate': errors.mean(),
        'error_analysis': error_analysis,
        'confusion_matrix': cm,
        'problematic_samples': X.iloc[problematic_indices]
    }
```

5. **Model Interpretability:**
```python
import shap

# Explain predictions
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(production_samples['features'])

# Visualize feature importance
shap.summary_plot(shap_values, production_samples['features'])

# Identify features causing errors
error_shap = shap_values[production_samples['labels'] != production_predictions]
```

6. **Root Cause Analysis:**
- **Data Quality Issues**: Missing values, outliers, incorrect labels
- **Data Drift**: Distribution changes between train and production
- **Concept Drift**: Relationship between features and target changed
- **Model Issues**: Overfitting, underfitting, incorrect hyperparameters
- **Infrastructure Issues**: Model version mismatch, preprocessing differences

7. **Solutions:**
- Retrain with production data
- Update preprocessing pipeline
- Adjust model hyperparameters
- Implement data validation
- Set up monitoring and alerting

---

## Performance Optimization

### Q28: How would you optimize ML model inference performance?

**Answer:**

**Optimization Techniques:**

1. **Model Quantization:**
```python
import tensorflow as tf

# Post-training quantization
converter = tf.lite.TFLiteConverter.from_saved_model('saved_model')
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Quantized model is smaller and faster
```

2. **Model Pruning:**
```python
import tensorflow_model_optimization as tfmot

# Prune model
pruning_params = {
    'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
        initial_sparsity=0.50,
        final_sparsity=0.90,
        begin_step=0,
        end_step=1000
    )
}

model = tfmot.sparsity.keras.prune_low_magnitude(
    model,
    **pruning_params
)
```

3. **Batch Processing:**
```python
def batch_predict(model, data, batch_size=32):
    """Process predictions in batches"""
    predictions = []
    for i in range(0, len(data), batch_size):
        batch = data[i:i+batch_size]
        batch_preds = model.predict(batch)
        predictions.extend(batch_preds)
    return np.array(predictions)
```

4. **Caching:**
```python
from functools import lru_cache
import hashlib

@lru_cache(maxsize=10000)
def cached_predict(model_id: str, features_hash: str):
    """Cache predictions for identical inputs"""
    features = load_features_from_hash(features_hash)
    return model.predict(features)

def predict_with_cache(model_id, features):
    features_hash = hashlib.md5(features.tobytes()).hexdigest()
    return cached_predict(model_id, features_hash)
```

5. **GPU Acceleration:**
```python
import torch

# Move model to GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Batch processing on GPU
def gpu_predict(model, data):
    data_tensor = torch.tensor(data).to(device)
    with torch.no_grad():
        predictions = model(data_tensor)
    return predictions.cpu().numpy()
```

6. **Model Serving Optimization:**
- Use TensorFlow Serving, TorchServe, or Triton Inference Server
- Implement request batching
- Use async processing
- Optimize serialization/deserialization

7. **Profiling:**
```python
import cProfile
import pstats

def profile_inference():
    profiler = cProfile.Profile()
    profiler.enable()
    
    # Run inference
    predictions = model.predict(test_data)
    
    profiler.disable()
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(10)  # Top 10 functions
```

---

## Conclusion

This comprehensive guide covers the essential topics for a Senior Python (AI/ML) Developer role. Each question is designed to assess:

- **Technical Depth**: Understanding of core concepts and best practices
- **Practical Experience**: Ability to apply knowledge to real-world scenarios
- **System Thinking**: Understanding of architecture and scalability
- **Problem Solving**: Approach to debugging and optimization
- **Leadership**: Ability to lead projects and make technical decisions

**Key Takeaways:**
- Strong Python fundamentals are essential
- Understanding of ML lifecycle and MLOps is crucial
- Cloud platform expertise (AWS/GCP) is highly valued
- System design and scalability knowledge is important
- Code quality and best practices demonstrate seniority
- Ability to collaborate and communicate effectively

Good luck with your interview preparation!
