# Python Developer Interview Preparation Guide

## Table of Contents
1. [Python Core & Advanced Concepts](#python-core--advanced-concepts)
2. [Data Structures & Algorithms](#data-structures--algorithms)
3. [System Design](#system-design)
4. [Performance Optimization](#performance-optimization)
5. [FastAPI & AsyncIO](#fastapi--asyncio)
6. [Pandas & NumPy](#pandas--numpy)
7. [Machine Learning & Data Science](#machine-learning--data-science)
8. [Distributed Systems](#distributed-systems)
9. [Cloud & DevOps](#cloud--devops)
10. [Clean Architecture](#clean-architecture)

---

## Python Core & Advanced Concepts

### Q1: Explain Python's GIL (Global Interpreter Lock) and its implications

**Answer:**
The Global Interpreter Lock (GIL) is a mutex that protects access to Python objects, preventing multiple native threads from executing Python bytecodes at once. This means:
- **Single-threaded performance**: GIL doesn't affect single-threaded programs
- **CPU-bound tasks**: Multi-threading doesn't help CPU-bound tasks due to GIL
- **I/O-bound tasks**: Multi-threading works well for I/O-bound tasks because threads release GIL during I/O operations
- **Workarounds**: Use multiprocessing for CPU-bound parallelism, or async/await for I/O-bound concurrency

**Resources:**
- [Python GIL Explained](https://realpython.com/python-gil/)
- [Understanding the Python GIL](https://www.youtube.com/watch?v=Obt-vMVdM8s)

---

### Q2: What are Python decorators? Write a decorator for timing function execution.

**Answer:**
Decorators are functions that modify or extend the behavior of other functions without permanently modifying them.

```python
import functools
import time

def timing_decorator(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"{func.__name__} took {end_time - start_time:.4f} seconds")
        return result
    return wrapper

@timing_decorator
def my_function():
    time.sleep(1)
    return "Done"
```

**Resources:**
- [Python Decorators Guide](https://realpython.com/primer-on-python-decorators/)
- [Decorator Pattern](https://refactoring.guru/design-patterns/decorator)

---

### Q3: Explain the difference between `__str__` and `__repr__` in Python

**Answer:**
- `__str__`: Returns a human-readable string representation (for end users)
- `__repr__`: Returns an unambiguous string representation (for developers/debugging), ideally should be valid Python code that recreates the object

```python
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y
    
    def __str__(self):
        return f"Point({self.x}, {self.y})"
    
    def __repr__(self):
        return f"Point(x={self.x}, y={self.y})"
```

**Resources:**
- [Python Data Model](https://docs.python.org/3/reference/datamodel.html)
- [__str__ vs __repr__](https://www.geeksforgeeks.org/str-vs-repr-in-python/)

---

### Q4: What are context managers? Implement a custom context manager.

**Answer:**
Context managers allow you to allocate and release resources precisely when needed, using the `with` statement.

```python
# Using class
class FileManager:
    def __init__(self, filename, mode):
        self.filename = filename
        self.mode = mode
        self.file = None
    
    def __enter__(self):
        self.file = open(self.filename, self.mode)
        return self.file
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            self.file.close()

# Using contextlib
from contextlib import contextmanager

@contextmanager
def file_manager(filename, mode):
    file = open(filename, mode)
    try:
        yield file
    finally:
        file.close()
```

**Resources:**
- [Context Managers](https://docs.python.org/3/library/contextlib.html)
- [Understanding Context Managers](https://realpython.com/python-with-statement/)

---

## Data Structures & Algorithms

### Q5: Implement a LRU (Least Recently Used) Cache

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
        # Move to end (most recently used)
        self.cache.move_to_end(key)
        return self.cache[key]
    
    def put(self, key: int, value: int) -> None:
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.capacity:
            # Remove first item (least recently used)
            self.cache.popitem(last=False)
```

**Resources:**
- [LeetCode LRU Cache](https://leetcode.com/problems/lru-cache/)
- [LRU Cache Implementation](https://www.geeksforgeeks.org/lru-cache-implementation/)

---

### Q6: Explain time and space complexity of common algorithms

**Answer:**
- **Binary Search**: O(log n) time, O(1) space (iterative) or O(log n) space (recursive)
- **Merge Sort**: O(n log n) time, O(n) space
- **Quick Sort**: O(n log n) average, O(n²) worst case, O(log n) space
- **BFS/DFS**: O(V + E) time, O(V) space (V=vertices, E=edges)
- **Hash Table operations**: O(1) average, O(n) worst case

**Resources:**
- [Big-O Cheat Sheet](https://www.bigocheatsheet.com/)
- [Time Complexity Explained](https://www.freecodecamp.org/news/time-complexity-of-algorithms/)

---

### Q7: Find the longest increasing subsequence

**Answer:**
```python
def length_of_lis(nums):
    if not nums:
        return 0
    
    dp = [1] * len(nums)
    
    for i in range(1, len(nums)):
        for j in range(i):
            if nums[j] < nums[i]:
                dp[i] = max(dp[i], dp[j] + 1)
    
    return max(dp)

# Optimized O(n log n) solution using binary search
import bisect

def length_of_lis_optimized(nums):
    tails = []
    for num in nums:
        pos = bisect.bisect_left(tails, num)
        if pos == len(tails):
            tails.append(num)
        else:
            tails[pos] = num
    return len(tails)
```

**Resources:**
- [LeetCode Longest Increasing Subsequence](https://leetcode.com/problems/longest-increasing-subsequence/)
- [Dynamic Programming Guide](https://www.educative.io/courses/grokking-dynamic-programming-patterns-for-coding-interviews)

---

## System Design

### Q8: Design a URL shortener (like bit.ly)

**Answer:**
**Requirements:**
- Shorten long URLs
- Redirect short URLs to original URLs
- Handle high traffic (100M+ requests/day)
- Short URLs should be unique and short (6-8 characters)

**Design:**
1. **Encoding**: Use base62 encoding (a-z, A-Z, 0-9) to convert auto-incrementing ID to short string
2. **Database**: 
   - Short URL → Long URL mapping
   - Long URL → Short URL (for deduplication)
   - Index on short URL for fast lookups
3. **Caching**: Use Redis to cache frequently accessed URLs
4. **Load Balancing**: Distribute requests across multiple servers
5. **Database Sharding**: Partition by hash of short URL

**Resources:**
- [System Design Primer - URL Shortener](https://github.com/donnemartin/system-design-primer#design-a-url-shortener)
- [Designing TinyURL](https://www.educative.io/courses/grokking-the-system-design-interview/m2yDVZnQ8lG)

---

### Q9: Design a distributed rate limiter

**Answer:**
**Requirements:**
- Limit requests per user/IP
- Distributed across multiple servers
- Handle millions of requests per second

**Approaches:**

1. **Token Bucket Algorithm**:
   - Each user has a bucket with tokens
   - Tokens refill at fixed rate
   - Request consumes a token

2. **Sliding Window Log**:
   - Store timestamps of requests in Redis
   - Count requests in current window
   - Remove old timestamps

3. **Redis-based Solution**:
```python
import redis
import time

class RateLimiter:
    def __init__(self, redis_client, max_requests=100, window=60):
        self.redis = redis_client
        self.max_requests = max_requests
        self.window = window
    
    def is_allowed(self, user_id):
        key = f"rate_limit:{user_id}"
        current = self.redis.incr(key)
        
        if current == 1:
            self.redis.expire(key, self.window)
        
        return current <= self.max_requests
```

**Resources:**
- [Rate Limiting Strategies](https://www.figma.com/blog/an-alternative-approach-to-rate-limiting/)
- [Distributed Rate Limiting](https://konghq.com/blog/how-to-design-a-scalable-rate-limiting-algorithm)

---

### Q10: Design a distributed cache system

**Answer:**
**Key Components:**
1. **Consistent Hashing**: Distribute keys across cache servers
2. **Replication**: Multiple replicas for high availability
3. **Eviction Policy**: LRU, LFU, or TTL-based
4. **Cache Invalidation**: Write-through, write-back, or write-around

**Architecture:**
- Client → Load Balancer → Cache Servers (Redis/Memcached)
- Consistent hashing ring for key distribution
- Replication factor of 3 for fault tolerance

**Resources:**
- [System Design Primer - Caching](https://github.com/donnemartin/system-design-primer#cache)
- [Consistent Hashing Explained](https://www.toptal.com/big-data/consistent-hashing)

---

## Performance Optimization

### Q11: How would you optimize a slow Python function?

**Answer:**
1. **Profile First**: Use `cProfile` or `line_profiler` to identify bottlenecks
2. **Optimize Algorithms**: Improve time/space complexity
3. **Use Built-in Functions**: Leverage C-optimized built-ins
4. **Vectorization**: Use NumPy/Pandas for array operations
5. **Caching**: Memoization for repeated computations
6. **Cython/Numba**: Compile hot paths to C
7. **Parallel Processing**: Multiprocessing for CPU-bound tasks
8. **Async I/O**: AsyncIO for I/O-bound operations

**Example:**
```python
# Slow
def sum_squares(n):
    total = 0
    for i in range(n):
        total += i * i
    return total

# Fast (vectorized)
import numpy as np
def sum_squares_fast(n):
    arr = np.arange(n)
    return np.sum(arr ** 2)
```

**Resources:**
- [Python Performance Tips](https://wiki.python.org/moin/PythonSpeed/PerformanceTips)
- [Profiling Python Code](https://docs.python.org/3/library/profile.html)

---

### Q12: Explain database query optimization techniques

**Answer:**
1. **Indexing**: Create indexes on frequently queried columns
2. **Query Analysis**: Use EXPLAIN to understand query plans
3. **Avoid N+1 Queries**: Use JOINs or select_related/prefetch_related
4. **Pagination**: Limit result sets
5. **Connection Pooling**: Reuse database connections
6. **Denormalization**: Trade storage for query speed
7. **Caching**: Cache frequently accessed data

**Resources:**
- [Database Indexing Explained](https://use-the-index-luke.com/)
- [Query Optimization Guide](https://www.postgresql.org/docs/current/performance-tips.html)

---

## FastAPI & AsyncIO

### Q13: Explain async/await in Python and when to use it

**Answer:**
`async/await` enables asynchronous programming for I/O-bound operations:
- **async def**: Defines an asynchronous function (coroutine)
- **await**: Pauses execution until the awaited coroutine completes
- **Event Loop**: Manages execution of async tasks

**When to use:**
- I/O-bound operations (API calls, database queries, file operations)
- Handling many concurrent connections
- Not suitable for CPU-bound tasks (use multiprocessing instead)

**Example:**
```python
import asyncio
import aiohttp

async def fetch_url(session, url):
    async with session.get(url) as response:
        return await response.text()

async def fetch_multiple_urls(urls):
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_url(session, url) for url in urls]
        return await asyncio.gather(*tasks)
```

**Resources:**
- [AsyncIO Documentation](https://docs.python.org/3/library/asyncio.html)
- [Real Python AsyncIO Tutorial](https://realpython.com/async-io-python/)

---

### Q14: Design a FastAPI endpoint with proper error handling and validation

**Answer:**
```python
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, validator
from typing import Optional
from enum import Enum

app = FastAPI()

class Status(str, Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"

class UserCreate(BaseModel):
    email: str
    age: int
    status: Status
    
    @validator('email')
    def validate_email(cls, v):
        if '@' not in v:
            raise ValueError('Invalid email format')
        return v
    
    @validator('age')
    def validate_age(cls, v):
        if v < 0 or v > 150:
            raise ValueError('Age must be between 0 and 150')
        return v

@app.post("/users/", status_code=201)
async def create_user(user: UserCreate):
    try:
        # Business logic here
        return {"id": 1, **user.dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="Internal server error")
```

**Resources:**
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [FastAPI Tutorial](https://fastapi.tiangolo.com/tutorial/)

---

## Pandas & NumPy

### Q15: Optimize a slow Pandas operation

**Answer:**
```python
import pandas as pd
import numpy as np

# Slow: Iterating with apply
def slow_operation(df):
    return df.apply(lambda row: row['col1'] * row['col2'], axis=1)

# Fast: Vectorized operations
def fast_operation(df):
    return df['col1'] * df['col2']

# For complex operations, use NumPy
def optimized_operation(df):
    return np.multiply(df['col1'].values, df['col2'].values)

# Use categoricals for string columns
df['category'] = df['category'].astype('category')

# Use appropriate dtypes
df['int_col'] = df['int_col'].astype('int32')  # Instead of int64
```

**Resources:**
- [Pandas Performance Guide](https://pandas.pydata.org/docs/user_guide/enhancingperf.html)
- [NumPy User Guide](https://numpy.org/doc/stable/user/index.html)

---

### Q16: Handle missing data in Pandas efficiently

**Answer:**
```python
import pandas as pd
import numpy as np

# Check for missing values
df.isna().sum()

# Drop rows/columns
df.dropna(axis=0, subset=['column_name'])
df.dropna(axis=1, thresh=0.5)  # Drop columns with >50% missing

# Fill missing values
df.fillna(0)  # Fill with constant
df.fillna(method='ffill')  # Forward fill
df.fillna(df.mean())  # Fill with mean
df.interpolate()  # Interpolate

# Advanced: Use groupby for conditional filling
df['value'] = df.groupby('category')['value'].transform(lambda x: x.fillna(x.mean()))
```

**Resources:**
- [Pandas Missing Data](https://pandas.pydata.org/docs/user_guide/missing_data.html)
- [Data Cleaning Guide](https://realpython.com/python-data-cleaning-numpy-pandas/)

---

## Machine Learning & Data Science

### Q17: Explain overfitting and how to prevent it

**Answer:**
**Overfitting**: Model performs well on training data but poorly on test data.

**Prevention Techniques:**
1. **Cross-validation**: K-fold cross-validation
2. **Regularization**: L1 (Lasso) or L2 (Ridge) regularization
3. **Early Stopping**: Stop training when validation loss stops improving
4. **Dropout**: Randomly disable neurons during training (neural networks)
5. **Ensemble Methods**: Combine multiple models
6. **More Data**: Increase training dataset size
7. **Feature Selection**: Remove irrelevant features

**Resources:**
- [Overfitting Explained](https://www.ibm.com/cloud/learn/overfitting)
- [Machine Learning Course](https://www.coursera.org/learn/machine-learning)

---

### Q18: Explain bias-variance tradeoff

**Answer:**
- **Bias**: Error from oversimplifying assumptions (underfitting)
- **Variance**: Error from sensitivity to small fluctuations (overfitting)
- **Tradeoff**: As model complexity increases, bias decreases but variance increases

**Resources:**
- [Bias-Variance Tradeoff](https://en.wikipedia.org/wiki/Bias%E2%80%93variance_tradeoff)
- [Understanding the Tradeoff](https://towardsdatascience.com/understanding-the-bias-variance-tradeoff-165e6942b229)

---

## Distributed Systems

### Q19: Explain CAP theorem

**Answer:**
CAP theorem states that a distributed system can guarantee at most two of three properties:
- **Consistency**: All nodes see the same data simultaneously
- **Availability**: System remains operational
- **Partition Tolerance**: System continues despite network partitions

**Tradeoffs:**
- **CP**: Strong consistency, partition tolerant (e.g., MongoDB, HBase)
- **AP**: High availability, partition tolerant (e.g., Cassandra, DynamoDB)
- **CA**: Not possible in distributed systems (only in single-node systems)

**Resources:**
- [CAP Theorem Explained](https://www.ibm.com/cloud/learn/cap-theorem)
- [Distributed Systems Concepts](https://www.allthingsdistributed.com/2008/12/eventually_consistent.html)

---

### Q20: Explain microservices vs monolithic architecture

**Answer:**
**Monolithic:**
- Single deployable unit
- Easier to develop and test initially
- Harder to scale individual components
- Technology stack locked

**Microservices:**
- Multiple independent services
- Each service can scale independently
- Technology diversity
- More complex deployment and monitoring
- Network latency between services

**Resources:**
- [Microservices Patterns](https://microservices.io/patterns/index.html)
- [Martin Fowler on Microservices](https://martinfowler.com/articles/microservices.html)

---

## Cloud & DevOps

### Q21: Explain CI/CD pipeline

**Answer:**
**CI (Continuous Integration):**
- Developers merge code frequently
- Automated builds and tests
- Early bug detection

**CD (Continuous Deployment/Delivery):**
- Automated deployment to production
- Delivery: Manual approval step
- Deployment: Fully automated

**Pipeline Stages:**
1. Source Control (Git)
2. Build (compile, package)
3. Test (unit, integration, e2e)
4. Deploy (staging → production)

**Tools:** GitHub Actions, GitLab CI, Jenkins, CircleCI, AWS CodePipeline

**Resources:**
- [CI/CD Guide](https://www.atlassian.com/continuous-delivery/principles/continuous-integration-vs-delivery-vs-deployment)
- [GitHub Actions Documentation](https://docs.github.com/en/actions)

---

### Q22: Explain Docker containers vs virtual machines

**Answer:**
**Virtual Machines:**
- Full OS on top of host OS
- Higher resource overhead
- Slower startup time
- Complete isolation

**Docker Containers:**
- Share host OS kernel
- Lower resource overhead
- Faster startup
- Process-level isolation
- More efficient resource usage

**Resources:**
- [Docker Documentation](https://docs.docker.com/)
- [Containers vs VMs](https://www.docker.com/resources/what-container)

---

## Clean Architecture

### Q23: Explain SOLID principles

**Answer:**
1. **S**ingle Responsibility: One class, one reason to change
2. **O**pen/Closed: Open for extension, closed for modification
3. **L**iskov Substitution: Subtypes must be substitutable for base types
4. **I**nterface Segregation: Many specific interfaces > one general interface
5. **D**ependency Inversion: Depend on abstractions, not concretions

**Resources:**
- [SOLID Principles](https://realpython.com/solid-principles-python/)
- [Clean Code Book](https://www.amazon.com/Clean-Code-Handbook-Software-Craftsmanship/dp/0132350882)

---

### Q24: Design a clean architecture for a REST API

**Answer:**
```
┌─────────────────┐
│   API Layer     │  (FastAPI routes)
├─────────────────┤
│  Service Layer  │  (Business logic)
├─────────────────┤
│ Repository Layer│  (Data access)
├─────────────────┤
│   Database      │  (PostgreSQL/MongoDB)
└─────────────────┘
```

**Example Structure:**
```
project/
├── api/
│   ├── routes/
│   └── dependencies.py
├── services/
│   └── user_service.py
├── repositories/
│   └── user_repository.py
├── models/
│   └── user.py
└── schemas/
    └── user_schema.py
```

**Resources:**
- [Clean Architecture](https://blog.cleancoder.com/uncle-bob/2012/08/13/the-clean-architecture.html)
- [Python Project Structure](https://docs.python-guide.org/writing/structure/)

---

## Additional Learning Resources

### Coding Practice Platforms
- **LeetCode**: https://leetcode.com/ (Algorithm problems)
- **Codeforces**: https://codeforces.com/ (Competitive programming)
- **HackerRank**: https://www.hackerrank.com/ (Coding challenges)
- **Kaggle**: https://www.kaggle.com/ (Data science competitions)
- **TopCoder**: https://www.topcoder.com/ (Algorithm competitions)

### Python Resources
- **Real Python**: https://realpython.com/
- **Python Documentation**: https://docs.python.org/3/
- **Effective Python**: https://effectivepython.com/
- **Fluent Python**: https://www.oreilly.com/library/view/fluent-python/9781491946237/

### System Design
- **System Design Primer**: https://github.com/donnemartin/system-design-primer
- **Grokking System Design**: https://www.educative.io/courses/grokking-the-system-design-interview
- **High Scalability**: http://highscalability.com/

### FastAPI & AsyncIO
- **FastAPI Docs**: https://fastapi.tiangolo.com/
- **AsyncIO Tutorial**: https://realpython.com/async-io-python/
- **Python Concurrency**: https://realpython.com/python-concurrency/

### Data Science & ML
- **Kaggle Learn**: https://www.kaggle.com/learn
- **Fast.ai**: https://www.fast.ai/
- **Scikit-learn Tutorial**: https://scikit-learn.org/stable/tutorial/

### Cloud Platforms
- **AWS Training**: https://aws.amazon.com/training/
- **Google Cloud Training**: https://cloud.google.com/training
- **Azure Learning**: https://docs.microsoft.com/en-us/learn/azure/

### Books
- **Designing Data-Intensive Applications** by Martin Kleppmann
- **Clean Code** by Robert C. Martin
- **The Algorithm Design Manual** by Steven Skiena
- **Introduction to Algorithms** by CLRS

---

## Interview Tips

1. **Clarify Requirements**: Ask questions about scale, constraints, and edge cases
2. **Think Aloud**: Explain your thought process
3. **Start Simple**: Begin with a basic solution, then optimize
4. **Consider Tradeoffs**: Discuss time vs space, consistency vs availability
5. **Write Clean Code**: Use meaningful variable names, add comments
6. **Test Your Solution**: Walk through examples, consider edge cases
7. **Ask Questions**: Show curiosity about the role and team

---

Good luck with your interview! 🚀
