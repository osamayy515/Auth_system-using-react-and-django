# Senior Python Engineer Interview Preparation Guide

## Table of Contents
1. [Python Expertise](#python-expertise)
2. [Data Structures & Algorithms](#data-structures--algorithms)
3. [System Design](#system-design)
4. [Machine Learning & Data Science](#machine-learning--data-science)
5. [Distributed Systems](#distributed-systems)
6. [Cloud & DevOps](#cloud--devops)
7. [Performance Optimization](#performance-optimization)
8. [Practice Platforms](#practice-platforms)

---

## Python Expertise

### Core Python Questions & Answers

#### 1. **Explain the GIL (Global Interpreter Lock) and how to work around it**
**Answer:**
- The GIL is a mutex that protects access to Python objects, preventing multiple threads from executing Python bytecode simultaneously
- Workarounds:
  - Use `multiprocessing` instead of `threading` for CPU-bound tasks
  - Use asyncio for I/O-bound tasks
  - Use C extensions that release the GIL
  - Use alternative Python implementations (Jython, IronPython)

**Resources:**
- [Real Python - GIL](https://realpython.com/python-gil/)
- [Python Wiki - GIL](https://wiki.python.org/moin/GlobalInterpreterLock)

#### 2. **How does AsyncIO work? Explain event loops and coroutines**
**Answer:**
```python
import asyncio

# Coroutine example
async def fetch_data(url):
    await asyncio.sleep(1)  # Simulates I/O operation
    return f"Data from {url}"

# Event loop manages execution
async def main():
    tasks = [fetch_data(f"url{i}") for i in range(5)]
    results = await asyncio.gather(*tasks)
    return results

# Event loop runs until complete
asyncio.run(main())
```
- Event loop: Orchestrates async tasks
- Coroutines: Functions defined with `async def`
- `await`: Yields control back to event loop
- Best for I/O-bound operations

**Resources:**
- [Real Python - AsyncIO](https://realpython.com/async-io-python/)
- [AsyncIO Documentation](https://docs.python.org/3/library/asyncio.html)
- [Understanding AsyncIO](https://www.roguelynn.com/words/asyncio-we-did-it-wrong/)

#### 3. **Explain Python memory management and garbage collection**
**Answer:**
- Reference counting: Primary mechanism
- Generational garbage collection: Handles circular references
- Memory pools: Small objects optimization
```python
import sys
import gc

# Reference counting
a = []
sys.getrefcount(a)  # Returns reference count

# Manual garbage collection
gc.collect()  # Force collection
gc.get_threshold()  # Get GC thresholds
```

**Resources:**
- [Python Memory Management](https://realpython.com/python-memory-management/)
- [GC Module Documentation](https://docs.python.org/3/library/gc.html)

#### 4. **Decorators, Context Managers, and Metaclasses**
**Answer:**
```python
# Decorator with functools
from functools import wraps
import time

def timing_decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} took {time.time() - start:.2f}s")
        return result
    return wrapper

# Context manager
from contextlib import contextmanager

@contextmanager
def managed_resource():
    resource = acquire_resource()
    try:
        yield resource
    finally:
        release_resource(resource)

# Metaclass
class SingletonMeta(type):
    _instances = {}
    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]
```

**Resources:**
- [Real Python - Decorators](https://realpython.com/primer-on-python-decorators/)
- [Context Managers](https://realpython.com/python-with-statement/)
- [Metaclasses](https://realpython.com/python-metaclasses/)

### Pandas & NumPy Advanced Questions

#### 5. **Optimize Pandas operations for large datasets**
**Answer:**
```python
import pandas as pd
import numpy as np

# Use categorical for repeated strings
df['category'] = df['category'].astype('category')

# Chunking for large files
chunk_iter = pd.read_csv('large_file.csv', chunksize=10000)
result = pd.concat([process_chunk(chunk) for chunk in chunk_iter])

# Vectorization over iteration
# Bad
df['new_col'] = df.apply(lambda x: x['a'] + x['b'], axis=1)
# Good
df['new_col'] = df['a'] + df['b']

# Use query() for filtering
df.query('age > 25 and salary < 100000')

# Efficient memory usage
df = pd.read_csv('file.csv', dtype={'col1': 'int32'})
```

**Resources:**
- [Pandas Performance Guide](https://pandas.pydata.org/docs/user_guide/enhancingperf.html)
- [Efficient Pandas](https://realpython.com/fast-flexible-pandas/)
- [NumPy Performance Tips](https://numpy.org/doc/stable/user/performance.html)

#### 6. **NumPy broadcasting and vectorization**
**Answer:**
```python
import numpy as np

# Broadcasting
a = np.array([[1, 2, 3]])  # (1, 3)
b = np.array([[1], [2], [3]])  # (3, 1)
c = a + b  # Results in (3, 3) array

# Vectorization vs loops
# Slow
result = []
for i in range(len(arr)):
    result.append(arr[i] ** 2)

# Fast
result = np.square(arr)

# Advanced indexing
arr = np.array([1, 2, 3, 4, 5])
mask = arr > 2
filtered = arr[mask]
```

**Resources:**
- [NumPy Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [From Python to NumPy](https://www.labri.fr/perso/nrougier/from-python-to-numpy/)

### FastAPI & Modern Python

#### 7. **FastAPI dependency injection and async patterns**
**Answer:**
```python
from fastapi import FastAPI, Depends, HTTPException
from typing import Optional
import asyncio

app = FastAPI()

# Dependency injection
async def get_db():
    db = Database()
    try:
        yield db
    finally:
        await db.close()

@app.get("/items/{item_id}")
async def read_item(
    item_id: int,
    db: Database = Depends(get_db),
    q: Optional[str] = None
):
    item = await db.get_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    return item

# Background tasks
from fastapi import BackgroundTasks

def write_log(message: str):
    with open("log.txt", "a") as f:
        f.write(message)

@app.post("/send-notification/")
async def send_notification(
    email: str,
    background_tasks: BackgroundTasks
):
    background_tasks.add_task(write_log, f"Notification sent to {email}")
    return {"message": "Notification sent"}
```

**Resources:**
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [FastAPI Best Practices](https://github.com/zhanymkanov/fastapi-best-practices)
- [Full Stack FastAPI](https://github.com/tiangolo/full-stack-fastapi-postgresql)

---

## Data Structures & Algorithms

### Core Data Structures

#### 8. **Implement a LRU Cache**
**Answer:**
```python
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity: int):
        self.cache = OrderedDict()
        self.capacity = capacity
    
    def get(self, key: int) -> int:
        if key not in self.cache:
            return -1
        self.cache.move_to_end(key)
        return self.cache[key]
    
    def put(self, key: int, value: int) -> None:
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
```

#### 9. **Implement a Trie (Prefix Tree)**
**Answer:**
```python
class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end = False

class Trie:
    def __init__(self):
        self.root = TrieNode()
    
    def insert(self, word: str) -> None:
        node = self.root
        for char in word:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        node.is_end = True
    
    def search(self, word: str) -> bool:
        node = self.root
        for char in word:
            if char not in node.children:
                return False
            node = node.children[char]
        return node.is_end
    
    def starts_with(self, prefix: str) -> bool:
        node = self.root
        for char in prefix:
            if char not in node.children:
                return False
            node = node.children[char]
        return True
```

### Algorithm Patterns

#### 10. **Sliding Window Pattern**
**Answer:**
```python
def max_sum_subarray(arr, k):
    """Maximum sum subarray of size k"""
    n = len(arr)
    if n < k:
        return None
    
    # Compute sum of first window
    window_sum = sum(arr[:k])
    max_sum = window_sum
    
    # Slide the window
    for i in range(n - k):
        window_sum = window_sum - arr[i] + arr[i + k]
        max_sum = max(max_sum, window_sum)
    
    return max_sum

def longest_substring_k_distinct(s, k):
    """Longest substring with at most k distinct characters"""
    from collections import defaultdict
    
    char_count = defaultdict(int)
    left = 0
    max_length = 0
    
    for right in range(len(s)):
        char_count[s[right]] += 1
        
        while len(char_count) > k:
            char_count[s[left]] -= 1
            if char_count[s[left]] == 0:
                del char_count[s[left]]
            left += 1
        
        max_length = max(max_length, right - left + 1)
    
    return max_length
```

#### 11. **Two Pointers Pattern**
**Answer:**
```python
def three_sum(nums):
    """Find all triplets that sum to zero"""
    nums.sort()
    result = []
    
    for i in range(len(nums) - 2):
        if i > 0 and nums[i] == nums[i-1]:
            continue
        
        left, right = i + 1, len(nums) - 1
        
        while left < right:
            total = nums[i] + nums[left] + nums[right]
            
            if total == 0:
                result.append([nums[i], nums[left], nums[right]])
                while left < right and nums[left] == nums[left + 1]:
                    left += 1
                while left < right and nums[right] == nums[right - 1]:
                    right -= 1
                left += 1
                right -= 1
            elif total < 0:
                left += 1
            else:
                right -= 1
    
    return result
```

#### 12. **Dynamic Programming Patterns**
**Answer:**
```python
# 1. Fibonacci with memoization
def fib_memo(n, memo={}):
    if n in memo:
        return memo[n]
    if n <= 1:
        return n
    memo[n] = fib_memo(n-1, memo) + fib_memo(n-2, memo)
    return memo[n]

# 2. Longest Increasing Subsequence
def length_of_LIS(nums):
    if not nums:
        return 0
    
    dp = [1] * len(nums)
    
    for i in range(1, len(nums)):
        for j in range(i):
            if nums[i] > nums[j]:
                dp[i] = max(dp[i], dp[j] + 1)
    
    return max(dp)

# 3. Knapsack Problem
def knapsack(weights, values, capacity):
    n = len(weights)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    
    for i in range(1, n + 1):
        for w in range(1, capacity + 1):
            if weights[i-1] <= w:
                dp[i][w] = max(
                    values[i-1] + dp[i-1][w - weights[i-1]],
                    dp[i-1][w]
                )
            else:
                dp[i][w] = dp[i-1][w]
    
    return dp[n][capacity]
```

**Resources:**
- [LeetCode Patterns](https://seanprashad.com/leetcode-patterns/)
- [14 Patterns to Ace Any Coding Interview](https://hackernoon.com/14-patterns-to-ace-any-coding-interview-question-c5bb3357f6ed)
- [Grokking the Coding Interview](https://www.educative.io/courses/grokking-the-coding-interview)
- [NeetCode](https://neetcode.io/) - Curated LeetCode problems

---

## System Design

### Key Concepts & Questions

#### 13. **Design a URL Shortener (like bit.ly)**
**Answer:**

**Requirements:**
- Functional: Generate short URLs, redirect to original URLs
- Non-functional: High availability, low latency, scalable

**Design:**
```
Components:
1. API Gateway
2. Application Servers
3. Database (URL mapping)
4. Cache (Redis)
5. Analytics Service

URL Generation:
- Base62 encoding of auto-increment ID
- Or use MD5 hash + collision handling

Database Schema:
{
  "short_url": "abc123",
  "long_url": "https://example.com/very/long/url",
  "user_id": "user123",
  "created_at": "2025-01-01",
  "expires_at": "2026-01-01",
  "clicks": 1000
}

Scaling:
- Database sharding by short_url hash
- Cache popular URLs
- CDN for geographical distribution
- Rate limiting per user
```

**Resources:**
- [System Design Primer](https://github.com/donnemartin/system-design-primer)
- [Grokking System Design](https://www.educative.io/courses/grokking-the-system-design-interview)

#### 14. **Design a Rate Limiter**
**Answer:**
```python
import time
from collections import deque

# Token Bucket Algorithm
class TokenBucket:
    def __init__(self, capacity, refill_rate):
        self.capacity = capacity
        self.tokens = capacity
        self.refill_rate = refill_rate
        self.last_refill = time.time()
    
    def consume(self, tokens=1):
        self._refill()
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False
    
    def _refill(self):
        now = time.time()
        elapsed = now - self.last_refill
        tokens_to_add = elapsed * self.refill_rate
        self.tokens = min(self.capacity, self.tokens + tokens_to_add)
        self.last_refill = now

# Sliding Window Log
class SlidingWindowLog:
    def __init__(self, limit, window_size):
        self.limit = limit
        self.window_size = window_size
        self.requests = deque()
    
    def allow_request(self):
        now = time.time()
        # Remove old requests
        while self.requests and self.requests[0] < now - self.window_size:
            self.requests.popleft()
        
        if len(self.requests) < self.limit:
            self.requests.append(now)
            return True
        return False

# Redis-based distributed rate limiter
import redis

class DistributedRateLimiter:
    def __init__(self, redis_client, key_prefix, limit, window):
        self.redis = redis_client
        self.key_prefix = key_prefix
        self.limit = limit
        self.window = window
    
    def is_allowed(self, user_id):
        key = f"{self.key_prefix}:{user_id}"
        now = time.time()
        
        # Remove old entries
        self.redis.zremrangebyscore(key, 0, now - self.window)
        
        # Count requests in window
        count = self.redis.zcard(key)
        
        if count < self.limit:
            self.redis.zadd(key, {str(now): now})
            self.redis.expire(key, self.window)
            return True
        return False
```

#### 15. **Design a Distributed Cache**
**Answer:**

**Key Components:**
1. **Consistent Hashing**: Distribute data across nodes
2. **Replication**: Data redundancy
3. **Eviction Policies**: LRU, LFU, FIFO
4. **Cache Invalidation**: Write-through, write-back, write-around

```python
import hashlib
from bisect import bisect_right

class ConsistentHash:
    def __init__(self, nodes=None, virtual_nodes=150):
        self.virtual_nodes = virtual_nodes
        self.ring = {}
        self.sorted_keys = []
        
        if nodes:
            for node in nodes:
                self.add_node(node)
    
    def _hash(self, key):
        return int(hashlib.md5(key.encode()).hexdigest(), 16)
    
    def add_node(self, node):
        for i in range(self.virtual_nodes):
            virtual_key = f"{node}:{i}"
            hash_key = self._hash(virtual_key)
            self.ring[hash_key] = node
            self.sorted_keys.append(hash_key)
        self.sorted_keys.sort()
    
    def remove_node(self, node):
        for i in range(self.virtual_nodes):
            virtual_key = f"{node}:{i}"
            hash_key = self._hash(virtual_key)
            del self.ring[hash_key]
            self.sorted_keys.remove(hash_key)
    
    def get_node(self, key):
        if not self.ring:
            return None
        
        hash_key = self._hash(key)
        idx = bisect_right(self.sorted_keys, hash_key)
        
        if idx == len(self.sorted_keys):
            idx = 0
        
        return self.ring[self.sorted_keys[idx]]
```

**Resources:**
- [System Design Interview Vol 1 & 2](https://www.amazon.com/System-Design-Interview-insiders-Second/dp/B08CMF2CQF)
- [Designing Data-Intensive Applications](https://www.oreilly.com/library/view/designing-data-intensive-applications/9781491903063/)
- [ByteByteGo YouTube Channel](https://www.youtube.com/@ByteByteGo)

#### 16. **CAP Theorem and Database Selection**
**Answer:**

**CAP Theorem**: Can only guarantee 2 of 3:
- **Consistency**: All nodes see the same data
- **Availability**: Every request gets a response
- **Partition Tolerance**: System works despite network failures

**Database Selection:**
```
CP Systems (Consistency + Partition Tolerance):
- MongoDB, HBase, Redis
- Use case: Financial transactions, inventory

AP Systems (Availability + Partition Tolerance):
- Cassandra, DynamoDB, CouchDB
- Use case: Social media feeds, recommendations

CA Systems (Consistency + Availability):
- PostgreSQL, MySQL (single node)
- Use case: Traditional applications
```

**Resources:**
- [CAP Theorem Explained](https://www.ibm.com/topics/cap-theorem)
- [Database Selection Guide](https://www.mongodb.com/databases/types)

---

## Machine Learning & Data Science

### ML Fundamentals

#### 17. **Explain Bias-Variance Tradeoff**
**Answer:**
- **Bias**: Error from overly simplistic assumptions
  - High bias → underfitting
  - Example: Linear model for non-linear data
  
- **Variance**: Error from sensitivity to training data fluctuations
  - High variance → overfitting
  - Example: Deep decision tree memorizing noise

- **Tradeoff**: 
  - Total Error = Bias² + Variance + Irreducible Error
  - Goal: Balance both for optimal generalization

```python
from sklearn.model_selection import learning_curve
import numpy as np

def plot_learning_curve(estimator, X, y):
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=5, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10)
    )
    
    # High bias: Both train and test scores are low
    # High variance: Large gap between train and test scores
    return train_scores, test_scores
```

#### 18. **Feature Engineering and Selection**
**Answer:**
```python
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier

# 1. Handling missing values
df['age'].fillna(df['age'].median(), inplace=True)

# 2. Encoding categorical variables
encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')
encoded = encoder.fit_transform(df[['category']])

# 3. Feature scaling
scaler = StandardScaler()
df[['age', 'income']] = scaler.fit_transform(df[['age', 'income']])

# 4. Creating interaction features
df['age_income_interaction'] = df['age'] * df['income']

# 5. Polynomial features
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2, include_bias=False)
poly_features = poly.fit_transform(X)

# 6. Feature selection - Filter method
selector = SelectKBest(f_classif, k=10)
X_selected = selector.fit_transform(X, y)

# 7. Feature selection - Wrapper method (RFE)
rfe = RFE(RandomForestClassifier(), n_features_to_select=10)
X_rfe = rfe.fit_transform(X, y)

# 8. Feature importance from tree-based models
rf = RandomForestClassifier()
rf.fit(X, y)
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)
```

#### 19. **Cross-Validation Strategies**
**Answer:**
```python
from sklearn.model_selection import (
    KFold, StratifiedKFold, TimeSeriesSplit,
    cross_val_score, GridSearchCV
)

# 1. K-Fold Cross-Validation
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=kfold, scoring='accuracy')

# 2. Stratified K-Fold (for imbalanced classes)
stratified_kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=stratified_kfold)

# 3. Time Series Split (for temporal data)
tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

# 4. Grid Search with CV
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5, 10]
}
grid_search = GridSearchCV(
    RandomForestClassifier(),
    param_grid,
    cv=5,
    scoring='f1_weighted',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)
```

#### 20. **Handling Imbalanced Datasets**
**Answer:**
```python
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN
from sklearn.utils.class_weight import compute_class_weight

# 1. Class weights
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
model = RandomForestClassifier(class_weight='balanced')

# 2. SMOTE (Synthetic Minority Over-sampling)
smote = SMOTE(sampling_strategy='minority', random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

# 3. Under-sampling
undersample = RandomUnderSampler(sampling_strategy='majority')
X_under, y_under = undersample.fit_resample(X_train, y_train)

# 4. Combined approach
smoteenn = SMOTEENN(random_state=42)
X_combined, y_combined = smoteenn.fit_resample(X_train, y_train)

# 5. Custom threshold tuning
from sklearn.metrics import precision_recall_curve

y_proba = model.predict_proba(X_test)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
# Choose threshold based on business requirements
```

### ML Algorithms

#### 21. **Implement Gradient Descent from Scratch**
**Answer:**
```python
import numpy as np

class LinearRegressionGD:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for i in range(self.n_iterations):
            # Forward pass
            y_pred = np.dot(X, self.weights) + self.bias
            
            # Compute cost (MSE)
            cost = (1 / (2 * n_samples)) * np.sum((y_pred - y) ** 2)
            self.cost_history.append(cost)
            
            # Backward pass (gradients)
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)
            
            # Update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
    
    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

# Stochastic Gradient Descent
class SGDClassifier:
    def __init__(self, learning_rate=0.01, n_iterations=1000, batch_size=32):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.batch_size = batch_size
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for epoch in range(self.n_iterations):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            # Mini-batch gradient descent
            for i in range(0, n_samples, self.batch_size):
                X_batch = X_shuffled[i:i+self.batch_size]
                y_batch = y_shuffled[i:i+self.batch_size]
                
                # Compute gradients on batch
                y_pred = self._sigmoid(np.dot(X_batch, self.weights) + self.bias)
                dw = np.dot(X_batch.T, (y_pred - y_batch)) / len(X_batch)
                db = np.sum(y_pred - y_batch) / len(X_batch)
                
                # Update
                self.weights -= self.lr * dw
                self.bias -= self.lr * db
    
    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    def predict(self, X):
        linear = np.dot(X, self.weights) + self.bias
        return (self._sigmoid(linear) >= 0.5).astype(int)
```

#### 22. **Model Evaluation Metrics**
**Answer:**
```python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)
import matplotlib.pyplot as plt
import seaborn as sns

# Classification Metrics
def evaluate_classification(y_true, y_pred, y_proba=None):
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, average='weighted'))
    print("Recall:", recall_score(y_true, y_pred, average='weighted'))
    print("F1-Score:", f1_score(y_true, y_pred, average='weighted'))
    
    if y_proba is not None:
        print("ROC-AUC:", roc_auc_score(y_true, y_proba, multi_class='ovr'))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d')
    plt.show()
    
    # Detailed report
    print(classification_report(y_true, y_pred))

# Regression Metrics
def evaluate_regression(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R²: {r2:.4f}")
    
    # Adjusted R²
    n = len(y_true)
    p = X.shape[1]  # number of features
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    print(f"Adjusted R²: {adj_r2:.4f}")
```

**Resources:**
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Hands-On Machine Learning](https://www.oreilly.com/library/view/hands-on-machine-learning/9781492032632/)
- [StatQuest YouTube Channel](https://www.youtube.com/@statquest)
- [Kaggle Learn](https://www.kaggle.com/learn)
- [Fast.ai Courses](https://www.fast.ai/)

---

## Distributed Systems

### Key Concepts

#### 23. **Message Queues and Event-Driven Architecture**
**Answer:**
```python
# RabbitMQ example
import pika

class MessageQueue:
    def __init__(self, host='localhost'):
        self.connection = pika.BlockingConnection(
            pika.ConnectionParameters(host=host)
        )
        self.channel = self.connection.channel()
    
    def publish(self, queue_name, message):
        self.channel.queue_declare(queue=queue_name, durable=True)
        self.channel.basic_publish(
            exchange='',
            routing_key=queue_name,
            body=message,
            properties=pika.BasicProperties(
                delivery_mode=2,  # Persistent
            )
        )
    
    def consume(self, queue_name, callback):
        self.channel.queue_declare(queue=queue_name, durable=True)
        self.channel.basic_qos(prefetch_count=1)
        self.channel.basic_consume(
            queue=queue_name,
            on_message_callback=callback
        )
        self.channel.start_consuming()

# Kafka example
from kafka import KafkaProducer, KafkaConsumer
import json

class KafkaEventBus:
    def __init__(self, bootstrap_servers=['localhost:9092']):
        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
    
    def publish_event(self, topic, event):
        self.producer.send(topic, event)
        self.producer.flush()
    
    def subscribe(self, topic, group_id):
        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=['localhost:9092'],
            group_id=group_id,
            value_deserializer=lambda m: json.loads(m.decode('utf-8'))
        )
        
        for message in consumer:
            yield message.value
```

#### 24. **Distributed Locking**
**Answer:**
```python
import redis
import time
import uuid

class DistributedLock:
    def __init__(self, redis_client, lock_name, timeout=10):
        self.redis = redis_client
        self.lock_name = f"lock:{lock_name}"
        self.timeout = timeout
        self.identifier = str(uuid.uuid4())
    
    def acquire(self):
        end_time = time.time() + self.timeout
        
        while time.time() < end_time:
            if self.redis.set(
                self.lock_name,
                self.identifier,
                nx=True,
                ex=self.timeout
            ):
                return True
            time.sleep(0.001)
        
        return False
    
    def release(self):
        pipe = self.redis.pipeline(True)
        while True:
            try:
                pipe.watch(self.lock_name)
                if pipe.get(self.lock_name) == self.identifier.encode():
                    pipe.multi()
                    pipe.delete(self.lock_name)
                    pipe.execute()
                    return True
                pipe.unwatch()
                break
            except redis.WatchError:
                pass
        return False
    
    def __enter__(self):
        if not self.acquire():
            raise Exception("Could not acquire lock")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

# Usage
redis_client = redis.Redis(host='localhost', port=6379, db=0)
with DistributedLock(redis_client, 'my_resource'):
    # Critical section
    pass
```

#### 25. **Circuit Breaker Pattern**
**Answer:**
```python
import time
from enum import Enum
from functools import wraps

class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

class CircuitBreaker:
    def __init__(self, failure_threshold=5, timeout=60, expected_exception=Exception):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.expected_exception = expected_exception
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED
    
    def call(self, func, *args, **kwargs):
        if self.state == CircuitState.OPEN:
            if time.time() - self.last_failure_time >= self.timeout:
                self.state = CircuitState.HALF_OPEN
            else:
                raise Exception("Circuit breaker is OPEN")
        
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except self.expected_exception as e:
            self._on_failure()
            raise e
    
    def _on_success(self):
        self.failure_count = 0
        self.state = CircuitState.CLOSED
    
    def _on_failure(self):
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN

# Decorator version
def circuit_breaker(failure_threshold=5, timeout=60):
    breaker = CircuitBreaker(failure_threshold, timeout)
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            return breaker.call(func, *args, **kwargs)
        return wrapper
    return decorator

@circuit_breaker(failure_threshold=3, timeout=30)
def call_external_service():
    # Make API call
    pass
```

**Resources:**
- [Designing Data-Intensive Applications](https://dataintensive.net/)
- [Distributed Systems for Fun and Profit](http://book.mixu.net/distsys/)
- [Martin Fowler - Microservices](https://martinfowler.com/microservices/)

---

## Cloud & DevOps

### AWS Questions

#### 26. **Design a scalable application on AWS**
**Answer:**

**Architecture Components:**
```
1. Frontend:
   - S3 + CloudFront (static content)
   - Route53 (DNS)

2. Application Layer:
   - ELB/ALB (load balancing)
   - ECS/EKS (container orchestration)
   - Auto Scaling Groups
   - Lambda (serverless functions)

3. Data Layer:
   - RDS (relational data)
   - DynamoDB (NoSQL)
   - ElastiCache (caching)
   - S3 (object storage)

4. Monitoring & Logging:
   - CloudWatch
   - X-Ray
   - CloudTrail

5. Security:
   - IAM roles and policies
   - VPC, Security Groups
   - WAF, Shield
   - KMS (encryption)
```

**Infrastructure as Code (Terraform):**
```hcl
# Example: Auto-scaling EC2 instances behind ALB
resource "aws_launch_template" "app" {
  name_prefix   = "app-"
  image_id      = var.ami_id
  instance_type = "t3.medium"
  
  user_data = base64encode(<<-EOF
    #!/bin/bash
    # Setup script
  EOF
  )
}

resource "aws_autoscaling_group" "app" {
  desired_capacity    = 2
  max_size           = 10
  min_size           = 1
  target_group_arns  = [aws_lb_target_group.app.arn]
  
  launch_template {
    id      = aws_launch_template.app.id
    version = "$Latest"
  }
}

resource "aws_lb" "app" {
  name               = "app-lb"
  internal           = false
  load_balancer_type = "application"
  security_groups    = [aws_security_group.lb.id]
  subnets            = var.public_subnet_ids
}
```

#### 27. **Python AWS SDK (Boto3) Examples**
**Answer:**
```python
import boto3
from botocore.exceptions import ClientError

# S3 Operations
class S3Manager:
    def __init__(self):
        self.s3_client = boto3.client('s3')
        self.s3_resource = boto3.resource('s3')
    
    def upload_file(self, file_path, bucket, key):
        try:
            self.s3_client.upload_file(file_path, bucket, key)
            print(f"Uploaded {file_path} to {bucket}/{key}")
        except ClientError as e:
            print(f"Error: {e}")
    
    def download_file(self, bucket, key, file_path):
        self.s3_client.download_file(bucket, key, file_path)
    
    def list_objects(self, bucket, prefix=''):
        response = self.s3_client.list_objects_v2(
            Bucket=bucket,
            Prefix=prefix
        )
        return [obj['Key'] for obj in response.get('Contents', [])]
    
    def generate_presigned_url(self, bucket, key, expiration=3600):
        return self.s3_client.generate_presigned_url(
            'get_object',
            Params={'Bucket': bucket, 'Key': key},
            ExpiresIn=expiration
        )

# DynamoDB Operations
class DynamoDBManager:
    def __init__(self, table_name):
        self.dynamodb = boto3.resource('dynamodb')
        self.table = self.dynamodb.Table(table_name)
    
    def put_item(self, item):
        self.table.put_item(Item=item)
    
    def get_item(self, key):
        response = self.table.get_item(Key=key)
        return response.get('Item')
    
    def query(self, key_condition_expression, **kwargs):
        response = self.table.query(
            KeyConditionExpression=key_condition_expression,
            **kwargs
        )
        return response['Items']
    
    def scan(self, filter_expression=None):
        if filter_expression:
            response = self.table.scan(FilterExpression=filter_expression)
        else:
            response = self.table.scan()
        return response['Items']

# Lambda Handler
def lambda_handler(event, context):
    """
    AWS Lambda function handler
    """
    import json
    
    # Process event
    body = json.loads(event.get('body', '{}'))
    
    # Your business logic
    result = process_request(body)
    
    return {
        'statusCode': 200,
        'headers': {
            'Content-Type': 'application/json',
            'Access-Control-Allow-Origin': '*'
        },
        'body': json.dumps(result)
    }

# SQS Operations
class SQSManager:
    def __init__(self, queue_url):
        self.sqs = boto3.client('sqs')
        self.queue_url = queue_url
    
    def send_message(self, message_body, **kwargs):
        response = self.sqs.send_message(
            QueueUrl=self.queue_url,
            MessageBody=message_body,
            **kwargs
        )
        return response['MessageId']
    
    def receive_messages(self, max_number=10, wait_time=20):
        response = self.sqs.receive_message(
            QueueUrl=self.queue_url,
            MaxNumberOfMessages=max_number,
            WaitTimeSeconds=wait_time
        )
        return response.get('Messages', [])
    
    def delete_message(self, receipt_handle):
        self.sqs.delete_message(
            QueueUrl=self.queue_url,
            ReceiptHandle=receipt_handle
        )
```

### Docker & Kubernetes

#### 28. **Containerization with Docker**
**Answer:**
```dockerfile
# Multi-stage Dockerfile for Python app
FROM python:3.11-slim as builder

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# Final stage
FROM python:3.11-slim

WORKDIR /app

# Copy dependencies from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Copy application code
COPY . .

# Non-root user
RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```yaml
# docker-compose.yml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - DATABASE_URL=postgresql://user:pass@db:5432/mydb
      - REDIS_URL=redis://redis:6379
    depends_on:
      - db
      - redis
    volumes:
      - ./:/app
    restart: unless-stopped
  
  db:
    image: postgres:15
    environment:
      POSTGRES_USER: user
      POSTGRES_PASSWORD: pass
      POSTGRES_DB: mydb
    volumes:
      - postgres_data:/var/lib/postgresql/data
  
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
  
  worker:
    build: .
    command: celery -A tasks worker --loglevel=info
    depends_on:
      - redis
      - db

volumes:
  postgres_data:
```

#### 29. **Kubernetes Deployment**
**Answer:**
```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: python-app
  labels:
    app: python-app
spec:
  replicas: 3
  selector:
    matchLabels:
      app: python-app
  template:
    metadata:
      labels:
        app: python-app
    spec:
      containers:
      - name: app
        image: myapp:latest
        ports:
        - containerPort: 8000
        env:
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef:
              name: app-secrets
              key: database-url
        resources:
          requests:
            memory: "256Mi"
            cpu: "250m"
          limits:
            memory: "512Mi"
            cpu: "500m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: python-app-service
spec:
  selector:
    app: python-app
  ports:
  - port: 80
    targetPort: 8000
  type: LoadBalancer
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: python-app-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: python-app
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

### CI/CD Pipeline

#### 30. **GitHub Actions / GitLab CI**
**Answer:**
```yaml
# .github/workflows/ci-cd.yml
name: CI/CD Pipeline

on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    
    services:
      postgres:
        image: postgres:15
        env:
          POSTGRES_PASSWORD: postgres
        options: >-
          --health-cmd pg_isready
          --health-interval 10s
          --health-timeout 5s
          --health-retries 5
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.11'
        cache: 'pip'
    
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
        pip install pytest pytest-cov flake8 black mypy
    
    - name: Lint with flake8
      run: flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
    
    - name: Format check with black
      run: black --check .
    
    - name: Type check with mypy
      run: mypy .
    
    - name: Run tests
      run: |
        pytest --cov=. --cov-report=xml --cov-report=term
    
    - name: Upload coverage
      uses: codecov/codecov-action@v3
  
  build-and-push:
    needs: test
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Docker Buildx
      uses: docker/setup-buildx-action@v2
    
    - name: Login to DockerHub
      uses: docker/login-action@v2
      with:
        username: ${{ secrets.DOCKERHUB_USERNAME }}
        password: ${{ secrets.DOCKERHUB_TOKEN }}
    
    - name: Build and push
      uses: docker/build-push-action@v4
      with:
        context: .
        push: true
        tags: myapp:latest,myapp:${{ github.sha }}
        cache-from: type=gha
        cache-to: type=gha,mode=max
  
  deploy:
    needs: build-and-push
    runs-on: ubuntu-latest
    
    steps:
    - name: Deploy to Kubernetes
      uses: azure/k8s-deploy@v4
      with:
        manifests: |
          k8s/deployment.yaml
          k8s/service.yaml
        images: myapp:${{ github.sha }}
```

**Resources:**
- [AWS Documentation](https://docs.aws.amazon.com/)
- [Boto3 Documentation](https://boto3.amazonaws.com/v1/documentation/api/latest/index.html)
- [Docker Documentation](https://docs.docker.com/)
- [Kubernetes Documentation](https://kubernetes.io/docs/)
- [GitHub Actions](https://docs.github.com/en/actions)

---

## Performance Optimization

### Python Performance

#### 31. **Profiling and Optimization Techniques**
**Answer:**
```python
import cProfile
import pstats
import time
from functools import wraps
from memory_profiler import profile
import line_profiler

# 1. Timing decorator
def timing_decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"{func.__name__} took {end - start:.6f} seconds")
        return result
    return wrapper

# 2. cProfile usage
def profile_function(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        profiler = cProfile.Profile()
        profiler.enable()
        result = func(*args, **kwargs)
        profiler.disable()
        
        stats = pstats.Stats(profiler)
        stats.sort_stats('cumulative')
        stats.print_stats(20)
        return result
    return wrapper

# 3. Memory profiling
@profile
def memory_intensive_function():
    large_list = [i for i in range(1000000)]
    return sum(large_list)

# 4. Line profiler (use @profile decorator and run with kernprof)
def line_by_line_profile():
    data = []
    for i in range(10000):
        data.append(i ** 2)
    return sum(data)

# 5. Optimization techniques
# Bad: List appending in loop
def slow_concat():
    result = ""
    for i in range(10000):
        result += str(i)
    return result

# Good: Join
def fast_concat():
    return "".join(str(i) for i in range(10000))

# Bad: Growing list
def slow_list():
    result = []
    for i in range(10000):
        result.append(i)
    return result

# Good: List comprehension
def fast_list():
    return [i for i in range(10000)]

# Bad: Multiple passes
def slow_filter():
    data = list(range(10000))
    result = []
    for item in data:
        if item % 2 == 0:
            result.append(item * 2)
    return result

# Good: Single pass with generator
def fast_filter():
    return [item * 2 for item in range(10000) if item % 2 == 0]
```

#### 32. **Caching Strategies**
**Answer:**
```python
from functools import lru_cache, cache
import time
import redis
import pickle

# 1. Function-level caching with LRU
@lru_cache(maxsize=128)
def expensive_computation(n):
    time.sleep(1)  # Simulate expensive operation
    return n ** 2

# 2. Unbounded cache (Python 3.9+)
@cache
def fibonacci(n):
    if n < 2:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

# 3. Custom cache with TTL
class TTLCache:
    def __init__(self, ttl=60):
        self.cache = {}
        self.ttl = ttl
    
    def get(self, key):
        if key in self.cache:
            value, timestamp = self.cache[key]
            if time.time() - timestamp < self.ttl:
                return value
            else:
                del self.cache[key]
        return None
    
    def set(self, key, value):
        self.cache[key] = (value, time.time())
    
    def decorator(self, func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            key = str((args, kwargs))
            result = self.get(key)
            if result is None:
                result = func(*args, **kwargs)
                self.set(key, result)
            return result
        return wrapper

# 4. Redis caching
class RedisCache:
    def __init__(self, redis_client, ttl=3600):
        self.redis = redis_client
        self.ttl = ttl
    
    def get(self, key):
        value = self.redis.get(key)
        if value:
            return pickle.loads(value)
        return None
    
    def set(self, key, value):
        self.redis.setex(
            key,
            self.ttl,
            pickle.dumps(value)
        )
    
    def cache_decorator(self, func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            key = f"{func.__name__}:{str((args, kwargs))}"
            result = self.get(key)
            if result is None:
                result = func(*args, **kwargs)
                self.set(key, result)
            return result
        return wrapper

# 5. Memoization with disk cache
import shelve

def disk_cache(func):
    @wraps(func)
    def wrapper(*args):
        with shelve.open('cache.db') as db:
            key = f"{func.__name__}_{args}"
            if key in db:
                return db[key]
            result = func(*args)
            db[key] = result
            return result
    return wrapper
```

#### 33. **Database Query Optimization**
**Answer:**
```python
from sqlalchemy import create_engine, select, func
from sqlalchemy.orm import Session, joinedload, selectinload
import asyncio
import asyncpg

# 1. N+1 Query Problem - Bad
def get_users_with_posts_slow(session):
    users = session.query(User).all()
    for user in users:
        posts = user.posts  # N queries!
    return users

# Good: Eager loading
def get_users_with_posts_fast(session):
    users = session.query(User).options(
        joinedload(User.posts)
    ).all()
    return users

# 2. Pagination
def paginate_query(session, model, page=1, per_page=20):
    query = session.query(model)
    total = query.count()
    items = query.offset((page - 1) * per_page).limit(per_page).all()
    return {
        'items': items,
        'total': total,
        'page': page,
        'per_page': per_page,
        'pages': (total + per_page - 1) // per_page
    }

# 3. Bulk operations
def bulk_insert(session, model, data):
    session.bulk_insert_mappings(model, data)
    session.commit()

# 4. Use indexes
"""
CREATE INDEX idx_users_email ON users(email);
CREATE INDEX idx_posts_user_id ON posts(user_id);
CREATE INDEX idx_posts_created_at ON posts(created_at DESC);
"""

# 5. Async database operations
async def fetch_users_async(pool):
    async with pool.acquire() as conn:
        rows = await conn.fetch('SELECT * FROM users WHERE active = $1', True)
        return rows

async def bulk_insert_async(pool, data):
    async with pool.acquire() as conn:
        await conn.executemany(
            'INSERT INTO users (name, email) VALUES ($1, $2)',
            data
        )

# 6. Query result caching
from functools import lru_cache

@lru_cache(maxsize=100)
def get_user_by_id(user_id):
    # This will cache results
    return session.query(User).get(user_id)

# 7. Connection pooling
engine = create_engine(
    'postgresql://user:pass@localhost/db',
    pool_size=20,
    max_overflow=0,
    pool_pre_ping=True
)
```

**Resources:**
- [Python Performance Tips](https://wiki.python.org/moin/PythonSpeed/PerformanceTips)
- [High Performance Python](https://www.oreilly.com/library/view/high-performance-python/9781492055013/)
- [SQLAlchemy Performance](https://docs.sqlalchemy.org/en/14/faq/performance.html)

---

## Practice Platforms

### Coding Practice
1. **LeetCode** - https://leetcode.com/
   - Focus on: Top 150 Interview Questions, Blind 75
   - Target: Medium and Hard problems
   - Aim for: ~300-500 problems solved

2. **Codeforces** - https://codeforces.com/
   - Competitive programming practice
   - Target rating: 1400+ (Specialist/Expert)

3. **HackerRank** - https://www.hackerrank.com/
   - Python specific track
   - Data Structures and Algorithms

4. **Kaggle** - https://www.kaggle.com/
   - Competitions and datasets
   - ML/DS practice

### System Design
1. **Pramp** - https://www.pramp.com/
   - Free mock interviews
   - System design practice

2. **Educative.io** - https://www.educative.io/
   - Grokking the System Design Interview
   - Grokking the Coding Interview

3. **ByteByteGo** - https://bytebytego.com/
   - System design newsletter and courses

### Learning Resources

#### Books
1. **Cracking the Coding Interview** - Gayle Laakmann McDowell
2. **Designing Data-Intensive Applications** - Martin Kleppmann
3. **Python Cookbook** - David Beazley & Brian K. Jones
4. **Fluent Python** - Luciano Ramalho
5. **Hands-On Machine Learning** - Aurélien Géron

#### Online Courses
1. **MIT 6.006** - Introduction to Algorithms (YouTube)
2. **Stanford CS231n** - Deep Learning for Computer Vision
3. **Fast.ai** - Practical Deep Learning
4. **Real Python** - https://realpython.com/
5. **ArjanCodes** - https://www.youtube.com/@ArjanCodes

#### YouTube Channels
1. **NeetCode** - Algorithm solutions and explanations
2. **Tech Dummies Narendra L** - System design
3. **Gaurav Sen** - System design
4. **StatQuest** - ML concepts
5. **Corey Schafer** - Python tutorials

---

## Interview Preparation Timeline

### Week 1-2: Python Fundamentals
- [ ] Review core Python concepts
- [ ] Practice 20 easy LeetCode problems
- [ ] Study Pandas and NumPy operations

### Week 3-4: Data Structures & Algorithms
- [ ] Implement common data structures from scratch
- [ ] Practice 30 medium LeetCode problems
- [ ] Focus on arrays, strings, hashmaps, trees

### Week 5-6: Advanced Algorithms
- [ ] Dynamic programming patterns
- [ ] Graph algorithms
- [ ] Practice 20 hard LeetCode problems

### Week 7-8: System Design
- [ ] Study common system design patterns
- [ ] Practice 5-10 system design problems
- [ ] Review distributed systems concepts

### Week 9-10: ML/DS & Domain Specific
- [ ] Review ML algorithms and concepts
- [ ] Practice Kaggle competitions
- [ ] Study FastAPI and AsyncIO

### Week 11-12: Mock Interviews & Review
- [ ] Take mock interviews on Pramp
- [ ] Review weak areas
- [ ] Practice behavioral questions

---

## Behavioral Questions

### Common Questions & STAR Method Answers

1. **Tell me about a time you optimized a slow system**
   - **Situation**: Production API response time > 5s
   - **Task**: Reduce to < 500ms
   - **Action**: 
     - Profiled code with cProfile
     - Added database indexes
     - Implemented Redis caching
     - Optimized N+1 queries
   - **Result**: Reduced to 200ms (96% improvement)

2. **Describe a challenging bug you fixed**
   - Use STAR method with technical details
   - Show debugging methodology
   - Explain lessons learned

3. **Tell me about a time you disagreed with a team member**
   - Focus on collaboration
   - Show respect for different opinions
   - Emphasize data-driven decision making

---

## Additional Tips

1. **Code Quality**
   - Write clean, readable code
   - Use meaningful variable names
   - Add comments for complex logic
   - Consider edge cases

2. **Communication**
   - Think out loud during coding
   - Ask clarifying questions
   - Explain your approach before coding

3. **Problem-Solving**
   - Start with brute force
   - Optimize iteratively
   - Analyze time/space complexity

4. **Time Management**
   - Practice with timer
   - Allocate time for testing
   - Don't get stuck on one approach

Good luck with your interview preparation!
