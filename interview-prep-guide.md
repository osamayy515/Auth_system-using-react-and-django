# Interview Preparation Guide: Senior Python Engineer

This guide covers interview questions, answers, and learning resources for a Senior Python/Software Engineering role.

---

## Table of Contents
1. [Python Core & Advanced](#1-python-core--advanced)
2. [Data Structures & Algorithms](#2-data-structures--algorithms)
3. [Python Libraries (Pandas, NumPy, AsyncIO, FastAPI)](#3-python-libraries)
4. [System Design](#4-system-design)
5. [ML/DS Fundamentals](#5-mlds-fundamentals)
6. [Distributed Systems & APIs](#6-distributed-systems--apis)
7. [Cloud & CI/CD](#7-cloud--cicd)
8. [Coding Platform Practice](#8-coding-platform-practice)

---

## 1. Python Core & Advanced

### Interview Questions & Answers

**Q1: What is the difference between `__new__` and `__init__` in Python?**

```python
class Singleton:
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        # __new__ creates the instance (called before __init__)
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, value):
        # __init__ initializes the instance (called after __new__)
        self.value = value
```

**Answer:** 
- `__new__` is responsible for **creating** a new instance. It's a static method that returns a new object.
- `__init__` is responsible for **initializing** the instance after it's created.
- Use `__new__` for immutable types (str, int, tuple) or implementing patterns like Singleton.

---

**Q2: Explain Python's GIL (Global Interpreter Lock) and how to work around it.**

**Answer:**
- GIL is a mutex that protects access to Python objects, preventing multiple threads from executing Python bytecode simultaneously.
- It exists because CPython's memory management is not thread-safe.

**Workarounds:**
```python
# 1. Use multiprocessing for CPU-bound tasks
from multiprocessing import Pool

def cpu_intensive(n):
    return sum(i * i for i in range(n))

with Pool(4) as p:
    results = p.map(cpu_intensive, [10**6] * 4)

# 2. Use asyncio for I/O-bound tasks
import asyncio

async def fetch_data(url):
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            return await response.text()

# 3. Use threading for I/O-bound tasks (GIL released during I/O)
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=4) as executor:
    results = executor.map(fetch_url, urls)
```

---

**Q3: What are Python decorators and how do you write one with arguments?**

```python
import functools
import time

def retry(max_attempts=3, delay=1):
    """Decorator with arguments for retrying failed function calls."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            attempts = 0
            while attempts < max_attempts:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    attempts += 1
                    if attempts == max_attempts:
                        raise
                    time.sleep(delay)
        return wrapper
    return decorator

@retry(max_attempts=5, delay=2)
def unstable_api_call():
    # API call that might fail
    pass
```

---

**Q4: Explain Python's memory management and garbage collection.**

**Answer:**
- **Reference Counting:** Primary mechanism. Each object has a count of references. When count reaches 0, memory is freed.
- **Generational GC:** Handles circular references. Objects are divided into 3 generations (0, 1, 2).
- **Memory Pools:** Python uses a private heap for small objects (< 512 bytes).

```python
import gc
import sys

# Check reference count
x = [1, 2, 3]
print(sys.getrefcount(x))  # Returns count + 1 (for the argument)

# Force garbage collection
gc.collect()

# Disable GC for performance-critical sections
gc.disable()
# ... critical code ...
gc.enable()
```

---

**Q5: What are metaclasses and when would you use them?**

```python
class ValidatedMeta(type):
    """Metaclass that validates class attributes."""
    
    def __new__(mcs, name, bases, namespace):
        # Ensure all methods have docstrings
        for key, value in namespace.items():
            if callable(value) and not key.startswith('_'):
                if not value.__doc__:
                    raise TypeError(f"Method {key} must have a docstring")
        return super().__new__(mcs, name, bases, namespace)

class APIEndpoint(metaclass=ValidatedMeta):
    def get_users(self):
        """Fetches all users."""  # Required docstring
        pass
```

**Use cases:** ORMs (Django models), API frameworks, validation, automatic registration.

---

**Q6: Explain context managers and the `contextlib` module.**

```python
from contextlib import contextmanager, asynccontextmanager

# Class-based context manager
class DatabaseConnection:
    def __enter__(self):
        self.conn = create_connection()
        return self.conn
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.conn.close()
        return False  # Don't suppress exceptions

# Generator-based context manager
@contextmanager
def timer(label):
    start = time.perf_counter()
    try:
        yield
    finally:
        print(f"{label}: {time.perf_counter() - start:.4f}s")

# Async context manager
@asynccontextmanager
async def async_db_session():
    session = await create_async_session()
    try:
        yield session
    finally:
        await session.close()
```

---

### Learning Resources - Python Core

| Resource | Link | Type |
|----------|------|------|
| Python Official Docs | https://docs.python.org/3/ | Documentation |
| Fluent Python (Book) | https://www.oreilly.com/library/view/fluent-python-2nd/9781492056348/ | Book |
| Real Python | https://realpython.com/ | Tutorials |
| Python Design Patterns | https://refactoring.guru/design-patterns/python | Patterns |
| CPython Internals | https://realpython.com/cpython-source-code-guide/ | Deep Dive |
| Python Memory Management | https://realpython.com/python-memory-management/ | Article |

---

## 2. Data Structures & Algorithms

### Interview Questions & Answers

**Q1: Implement an LRU Cache**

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
            # Remove least recently used (first item)
            self.cache.popitem(last=False)

# Time Complexity: O(1) for both operations
# Space Complexity: O(capacity)
```

---

**Q2: Find the Kth largest element in an array**

```python
import heapq

def find_kth_largest(nums: list[int], k: int) -> int:
    # Method 1: Min heap of size k - O(n log k)
    return heapq.nlargest(k, nums)[-1]

def find_kth_largest_quickselect(nums: list[int], k: int) -> int:
    # Method 2: Quickselect - O(n) average, O(n²) worst
    k = len(nums) - k  # Convert to kth smallest
    
    def quickselect(left, right):
        pivot = nums[right]
        p = left
        for i in range(left, right):
            if nums[i] <= pivot:
                nums[p], nums[i] = nums[i], nums[p]
                p += 1
        nums[p], nums[right] = nums[right], nums[p]
        
        if p == k:
            return nums[p]
        elif p < k:
            return quickselect(p + 1, right)
        else:
            return quickselect(left, p - 1)
    
    return quickselect(0, len(nums) - 1)
```

---

**Q3: Detect a cycle in a linked list and find the start of the cycle**

```python
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def detect_cycle(head: ListNode) -> ListNode:
    """Floyd's Cycle Detection Algorithm"""
    if not head or not head.next:
        return None
    
    # Phase 1: Detect cycle using slow/fast pointers
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow == fast:
            break
    else:
        return None  # No cycle
    
    # Phase 2: Find cycle start
    slow = head
    while slow != fast:
        slow = slow.next
        fast = fast.next
    
    return slow  # Start of cycle

# Time: O(n), Space: O(1)
```

---

**Q4: Implement a Trie (Prefix Tree)**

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
        node = self._find_node(word)
        return node is not None and node.is_end
    
    def starts_with(self, prefix: str) -> bool:
        return self._find_node(prefix) is not None
    
    def _find_node(self, prefix: str) -> TrieNode:
        node = self.root
        for char in prefix:
            if char not in node.children:
                return None
            node = node.children[char]
        return node
```

---

**Q5: Merge K sorted lists**

```python
import heapq
from typing import List, Optional

def merge_k_lists(lists: List[Optional[ListNode]]) -> Optional[ListNode]:
    # Min heap approach - O(N log k) where N is total nodes
    heap = []
    
    # Add first node from each list
    for i, lst in enumerate(lists):
        if lst:
            heapq.heappush(heap, (lst.val, i, lst))
    
    dummy = ListNode(0)
    current = dummy
    
    while heap:
        val, i, node = heapq.heappop(heap)
        current.next = node
        current = current.next
        
        if node.next:
            heapq.heappush(heap, (node.next.val, i, node.next))
    
    return dummy.next
```

---

**Q6: Dynamic Programming - Longest Increasing Subsequence**

```python
def length_of_lis(nums: list[int]) -> int:
    # O(n log n) solution using binary search
    from bisect import bisect_left
    
    sub = []  # Stores smallest tail for each length
    for num in nums:
        pos = bisect_left(sub, num)
        if pos == len(sub):
            sub.append(num)
        else:
            sub[pos] = num
    return len(sub)

def length_of_lis_dp(nums: list[int]) -> int:
    # O(n²) DP solution
    if not nums:
        return 0
    
    dp = [1] * len(nums)
    for i in range(1, len(nums)):
        for j in range(i):
            if nums[j] < nums[i]:
                dp[i] = max(dp[i], dp[j] + 1)
    return max(dp)
```

---

**Q7: Graph - Topological Sort**

```python
from collections import defaultdict, deque

def topological_sort(num_courses: int, prerequisites: list[list[int]]) -> list[int]:
    """Kahn's Algorithm (BFS) - O(V + E)"""
    graph = defaultdict(list)
    in_degree = [0] * num_courses
    
    for course, prereq in prerequisites:
        graph[prereq].append(course)
        in_degree[course] += 1
    
    # Start with nodes having no dependencies
    queue = deque([i for i in range(num_courses) if in_degree[i] == 0])
    result = []
    
    while queue:
        node = queue.popleft()
        result.append(node)
        
        for neighbor in graph[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)
    
    return result if len(result) == num_courses else []  # Empty if cycle exists
```

---

### Learning Resources - DSA

| Resource | Link | Type |
|----------|------|------|
| LeetCode | https://leetcode.com/ | Practice |
| NeetCode 150 | https://neetcode.io/practice | Curated List |
| AlgoExpert | https://www.algoexpert.io/ | Course + Practice |
| Grokking Algorithms (Book) | https://www.manning.com/books/grokking-algorithms | Book |
| Visualgo | https://visualgo.net/ | Visualization |
| Big-O Cheat Sheet | https://www.bigocheatsheet.com/ | Reference |
| Codeforces | https://codeforces.com/ | Competitive |
| HackerRank | https://www.hackerrank.com/ | Practice |

---

## 3. Python Libraries

### Pandas Interview Questions

**Q1: How do you handle missing data in Pandas?**

```python
import pandas as pd
import numpy as np

df = pd.DataFrame({
    'A': [1, 2, np.nan, 4],
    'B': [5, np.nan, np.nan, 8],
    'C': [9, 10, 11, 12]
})

# Check for missing values
df.isnull().sum()  # Count per column
df.isnull().sum().sum()  # Total count

# Drop missing values
df.dropna()  # Drop rows with any NaN
df.dropna(subset=['A'])  # Drop rows where 'A' is NaN
df.dropna(thresh=2)  # Keep rows with at least 2 non-NaN

# Fill missing values
df.fillna(0)  # Fill with constant
df.fillna(df.mean())  # Fill with column mean
df.fillna(method='ffill')  # Forward fill
df.fillna(method='bfill')  # Backward fill
df['A'].interpolate()  # Linear interpolation
```

---

**Q2: Optimize a slow Pandas operation**

```python
import pandas as pd
import numpy as np

# BAD: Iterating with iterrows (very slow)
for idx, row in df.iterrows():
    df.at[idx, 'new_col'] = row['A'] * 2

# GOOD: Vectorized operations (100x+ faster)
df['new_col'] = df['A'] * 2

# BETTER: Use numpy directly for numeric operations
df['new_col'] = np.multiply(df['A'].values, 2)

# For complex operations, use apply with raw=True
df['result'] = df.apply(lambda x: x['A'] + x['B'], axis=1)  # Slow
df['result'] = df[['A', 'B']].sum(axis=1)  # Fast

# Use categorical for string columns with few unique values
df['category'] = df['category'].astype('category')  # 90% memory reduction

# Use chunking for large files
chunks = pd.read_csv('large_file.csv', chunksize=10000)
result = pd.concat([process(chunk) for chunk in chunks])
```

---

### NumPy Interview Questions

**Q3: Explain broadcasting in NumPy**

```python
import numpy as np

# Broadcasting rules:
# 1. Arrays with fewer dimensions are padded with 1s on the left
# 2. Arrays with size 1 in a dimension act as if they had the size of the largest array

a = np.array([[1, 2, 3],
              [4, 5, 6]])  # Shape: (2, 3)

b = np.array([10, 20, 30])  # Shape: (3,) -> broadcasts to (2, 3)

result = a + b  # Works! b is broadcast across rows
# [[11, 22, 33],
#  [14, 25, 36]]

c = np.array([[10], [20]])  # Shape: (2, 1) -> broadcasts to (2, 3)
result = a + c  # Works! c is broadcast across columns

# Common pattern: Outer product using broadcasting
x = np.array([1, 2, 3])
y = np.array([4, 5])
outer = x[:, np.newaxis] * y  # Shape: (3,) -> (3, 1) * (2,) -> (3, 2)
```

---

### AsyncIO Interview Questions

**Q4: Explain async/await and implement concurrent API calls**

```python
import asyncio
import aiohttp
from typing import List

async def fetch_url(session: aiohttp.ClientSession, url: str) -> dict:
    """Fetch a single URL asynchronously."""
    async with session.get(url) as response:
        return await response.json()

async def fetch_all_urls(urls: List[str]) -> List[dict]:
    """Fetch multiple URLs concurrently."""
    async with aiohttp.ClientSession() as session:
        # Create tasks for concurrent execution
        tasks = [fetch_url(session, url) for url in urls]
        # gather runs all tasks concurrently
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return results

async def fetch_with_semaphore(urls: List[str], max_concurrent: int = 10):
    """Rate-limited concurrent fetching."""
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def fetch_limited(session, url):
        async with semaphore:
            return await fetch_url(session, url)
    
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_limited(session, url) for url in urls]
        return await asyncio.gather(*tasks)

# Running async code
async def main():
    urls = [f"https://api.example.com/item/{i}" for i in range(100)]
    results = await fetch_all_urls(urls)
    return results

# Python 3.10+
asyncio.run(main())
```

---

**Q5: Implement a producer-consumer pattern with asyncio**

```python
import asyncio
from asyncio import Queue

async def producer(queue: Queue, items: list):
    """Produces items and puts them in queue."""
    for item in items:
        await queue.put(item)
        print(f"Produced: {item}")
        await asyncio.sleep(0.1)  # Simulate work
    
    # Signal completion
    await queue.put(None)

async def consumer(queue: Queue, consumer_id: int):
    """Consumes items from queue."""
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            await queue.put(None)  # Signal other consumers
            break
        
        print(f"Consumer {consumer_id} processing: {item}")
        await asyncio.sleep(0.2)  # Simulate processing
        queue.task_done()

async def main():
    queue = Queue(maxsize=10)  # Bounded queue for backpressure
    
    items = list(range(20))
    
    # Start producer and multiple consumers
    producer_task = asyncio.create_task(producer(queue, items))
    consumer_tasks = [
        asyncio.create_task(consumer(queue, i))
        for i in range(3)
    ]
    
    await producer_task
    await asyncio.gather(*consumer_tasks)
```

---

### FastAPI Interview Questions

**Q6: Build a REST API with FastAPI including validation, authentication, and error handling**

```python
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, validator
from typing import Optional, List
import jwt
from datetime import datetime, timedelta

app = FastAPI(title="User API", version="1.0.0")
security = HTTPBearer()

# Pydantic models with validation
class UserCreate(BaseModel):
    email: str = Field(..., regex=r'^[\w\.-]+@[\w\.-]+\.\w+$')
    password: str = Field(..., min_length=8)
    age: int = Field(..., ge=0, le=150)
    
    @validator('password')
    def password_strength(cls, v):
        if not any(c.isupper() for c in v):
            raise ValueError('Password must contain uppercase')
        if not any(c.isdigit() for c in v):
            raise ValueError('Password must contain digit')
        return v

class UserResponse(BaseModel):
    id: int
    email: str
    age: int
    created_at: datetime
    
    class Config:
        orm_mode = True  # Allows from ORM objects

# Dependency injection
async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> dict:
    try:
        payload = jwt.decode(
            credentials.credentials, 
            "SECRET_KEY", 
            algorithms=["HS256"]
        )
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expired"
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )

# Routes
@app.post("/users/", response_model=UserResponse, status_code=201)
async def create_user(user: UserCreate):
    # Create user logic
    return {"id": 1, "email": user.email, "age": user.age, "created_at": datetime.now()}

@app.get("/users/me", response_model=UserResponse)
async def get_me(current_user: dict = Depends(get_current_user)):
    return current_user

@app.get("/users/{user_id}", response_model=UserResponse)
async def get_user(user_id: int):
    # Fetch user from database
    user = await fetch_user(user_id)  # Your DB logic
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User {user_id} not found"
        )
    return user

# Background tasks
from fastapi import BackgroundTasks

@app.post("/send-notification/")
async def send_notification(
    email: str, 
    background_tasks: BackgroundTasks
):
    background_tasks.add_task(send_email, email)
    return {"message": "Notification scheduled"}

# Middleware for timing
from fastapi import Request
import time

@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response
```

---

### Learning Resources - Python Libraries

| Resource | Link | Type |
|----------|------|------|
| Pandas Documentation | https://pandas.pydata.org/docs/ | Documentation |
| 10 Minutes to Pandas | https://pandas.pydata.org/docs/user_guide/10min.html | Tutorial |
| NumPy Documentation | https://numpy.org/doc/ | Documentation |
| AsyncIO Documentation | https://docs.python.org/3/library/asyncio.html | Documentation |
| FastAPI Documentation | https://fastapi.tiangolo.com/ | Documentation |
| FastAPI Tutorial | https://fastapi.tiangolo.com/tutorial/ | Tutorial |
| Pydantic Documentation | https://docs.pydantic.dev/ | Documentation |
| aiohttp Documentation | https://docs.aiohttp.org/ | Documentation |

---

## 4. System Design

### Interview Questions & Answers

**Q1: Design a URL Shortener (like bit.ly)**

```
Requirements:
- Shorten URLs
- Redirect to original URL
- Handle 100M URLs, 10K requests/second

Components:
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Client    │────▶│ Load Balancer│────▶│  API Server │
└─────────────┘     └──────────────┘     └──────┬──────┘
                                                │
                    ┌───────────────────────────┼───────────────────────────┐
                    │                           │                           │
              ┌─────▼─────┐              ┌──────▼──────┐             ┌──────▼──────┐
              │   Cache   │              │  Database   │             │ ID Generator │
              │  (Redis)  │              │ (Postgres)  │             │ (Snowflake)  │
              └───────────┘              └─────────────┘             └──────────────┘

Short URL Generation:
1. Base62 encoding: [a-zA-Z0-9] = 62 characters
2. 7 characters = 62^7 = 3.5 trillion combinations
3. Use distributed ID generator (Snowflake/UUID) → Base62 encode

Database Schema:
┌─────────────────────────────────────┐
│ urls                                │
├─────────────────────────────────────┤
│ id: BIGINT PRIMARY KEY              │
│ short_code: VARCHAR(10) UNIQUE      │
│ original_url: TEXT                  │
│ created_at: TIMESTAMP               │
│ expires_at: TIMESTAMP               │
│ click_count: INT                    │
└─────────────────────────────────────┘

API Design:
POST /shorten { "url": "https://..." } → { "short_url": "abc123" }
GET /{short_code} → 301 Redirect to original URL

Scaling:
- Cache popular URLs in Redis (90% cache hit rate)
- Database sharding by short_code hash
- CDN for global distribution
- Rate limiting per IP/user
```

---

**Q2: Design a Rate Limiter**

```python
# Token Bucket Algorithm Implementation
import time
from threading import Lock

class TokenBucket:
    def __init__(self, capacity: int, refill_rate: float):
        """
        capacity: Maximum tokens in bucket
        refill_rate: Tokens added per second
        """
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity
        self.last_refill = time.time()
        self.lock = Lock()
    
    def _refill(self):
        now = time.time()
        elapsed = now - self.last_refill
        tokens_to_add = elapsed * self.refill_rate
        self.tokens = min(self.capacity, self.tokens + tokens_to_add)
        self.last_refill = now
    
    def consume(self, tokens: int = 1) -> bool:
        with self.lock:
            self._refill()
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False

# Sliding Window Log (More accurate)
class SlidingWindowLog:
    def __init__(self, window_size: int, max_requests: int):
        self.window_size = window_size  # seconds
        self.max_requests = max_requests
        self.requests = []  # List of timestamps
        self.lock = Lock()
    
    def allow_request(self) -> bool:
        with self.lock:
            now = time.time()
            cutoff = now - self.window_size
            
            # Remove old requests
            self.requests = [t for t in self.requests if t > cutoff]
            
            if len(self.requests) < self.max_requests:
                self.requests.append(now)
                return True
            return False

# Distributed Rate Limiter with Redis
"""
-- Sliding window counter in Redis (Lua script for atomicity)
local key = KEYS[1]
local window = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
local now = tonumber(ARGV[3])

redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)

if count < limit then
    redis.call('ZADD', key, now, now)
    redis.call('EXPIRE', key, window)
    return 1
end
return 0
"""
```

---

**Q3: Design a Distributed Cache (like Redis)**

```
Architecture:
┌──────────────────────────────────────────────────────────────┐
│                        Client Library                         │
│  (Consistent hashing, Connection pooling, Retry logic)       │
└───────────────────────────────┬──────────────────────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        │                       │                       │
   ┌────▼────┐            ┌─────▼────┐           ┌─────▼────┐
   │ Node 1  │            │  Node 2  │           │  Node 3  │
   │(Primary)│◄──────────▶│(Primary) │◄─────────▶│(Primary) │
   └────┬────┘            └────┬─────┘           └────┬─────┘
        │                      │                      │
   ┌────▼────┐            ┌────▼─────┐          ┌────▼─────┐
   │Replica 1│            │Replica 2 │          │Replica 3 │
   └─────────┘            └──────────┘          └──────────┘

Key Concepts:

1. Consistent Hashing:
   - Hash ring with virtual nodes
   - Minimize data movement when nodes added/removed

2. Eviction Policies:
   - LRU (Least Recently Used)
   - LFU (Least Frequently Used)  
   - TTL (Time To Live)

3. Replication:
   - Async replication for performance
   - Sync replication for consistency

4. Partitioning:
   - Range-based: Keys a-m → Node 1, n-z → Node 2
   - Hash-based: hash(key) % num_nodes

Cache Patterns:
┌─────────────────────────────────────────────┐
│ Cache-Aside (Lazy Loading)                  │
│ 1. App checks cache                         │
│ 2. If miss, fetch from DB                   │
│ 3. Store in cache, return                   │
└─────────────────────────────────────────────┘

┌─────────────────────────────────────────────┐
│ Write-Through                               │
│ 1. Write to cache                           │
│ 2. Cache writes to DB synchronously         │
│ 3. Return to client                         │
└─────────────────────────────────────────────┘

┌─────────────────────────────────────────────┐
│ Write-Behind (Write-Back)                   │
│ 1. Write to cache                           │
│ 2. Return to client immediately             │
│ 3. Async batch write to DB                  │
└─────────────────────────────────────────────┘
```

---

**Q4: Design a Message Queue (like Kafka)**

```
Architecture:
                    ┌─────────────────────────────────────┐
                    │           ZooKeeper/Raft            │
                    │    (Metadata, Leader Election)      │
                    └─────────────────────────────────────┘
                                      │
    ┌─────────────────────────────────┼─────────────────────────────────┐
    │                                 │                                 │
┌───▼───┐                        ┌────▼───┐                       ┌────▼───┐
│Broker1│                        │Broker 2│                       │Broker 3│
└───┬───┘                        └───┬────┘                       └───┬────┘
    │                                │                                │
┌───▼───────────────┐  ┌─────────────▼──────────────┐  ┌──────────────▼───┐
│Topic A            │  │Topic A                     │  │Topic B           │
│├─ Partition 0 (L) │  │├─ Partition 1 (L)          │  │├─ Partition 0 (L)│
│├─ Partition 1 (F) │  │├─ Partition 0 (F)          │  │├─ Partition 1 (F)│
│└─ Partition 2 (F) │  │└─ Partition 2 (L)          │  │└─ Partition 2 (F)│
└───────────────────┘  └────────────────────────────┘  └──────────────────┘
(L = Leader, F = Follower)

Key Concepts:

1. Topics & Partitions:
   - Topic = logical channel
   - Partition = unit of parallelism
   - Messages within partition are ordered

2. Producer:
   - Partitioning strategies: Round-robin, Key-based, Custom
   - Batching for throughput
   - Acks: 0 (fire-forget), 1 (leader ack), all (full replication)

3. Consumer Groups:
   - Consumers in group share partitions
   - Each partition → one consumer
   - Rebalancing on consumer join/leave

4. Offset Management:
   - Each consumer tracks offset per partition
   - At-least-once: Commit after processing
   - At-most-once: Commit before processing
   - Exactly-once: Transactional writes

5. Replication:
   - ISR (In-Sync Replicas)
   - Leader handles reads/writes
   - Followers replicate asynchronously

Performance Optimizations:
- Sequential writes (append-only log)
- Zero-copy transfer
- Page cache utilization
- Batch compression
```

---

### Learning Resources - System Design

| Resource | Link | Type |
|----------|------|------|
| System Design Primer | https://github.com/donnemartin/system-design-primer | GitHub |
| Designing Data-Intensive Apps | https://dataintensive.net/ | Book |
| Grokking System Design | https://www.designgurus.io/course/grokking-the-system-design-interview | Course |
| ByteByteGo | https://bytebytego.com/ | Newsletter/Course |
| High Scalability Blog | http://highscalability.com/ | Blog |
| Martin Kleppmann's Blog | https://martin.kleppmann.com/ | Blog |
| InfoQ Architecture | https://www.infoq.com/architecture-design/ | Articles |

---

## 5. ML/DS Fundamentals

### Interview Questions & Answers

**Q1: Explain the bias-variance tradeoff**

```
Error = Bias² + Variance + Irreducible Error

┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  High Bias (Underfitting)     High Variance (Overfitting)  │
│  ┌─────────────────┐          ┌─────────────────┐          │
│  │    ○  ○         │          │  ╭─╮ ╭─╮        │          │
│  │  ─────────      │          │ ╭╯ ╰─╯ ╰─╮      │          │
│  │      ○  ○       │          │╯○   ○   ○╰      │          │
│  │        ○        │          │    ○            │          │
│  └─────────────────┘          └─────────────────┘          │
│  - Simple model               - Complex model               │
│  - High training error        - Low training error          │
│  - High test error            - High test error             │
│  - Model too simple           - Model memorizes noise       │
└─────────────────────────────────────────────────────────────┘

Solutions:
- High Bias: More features, complex model, less regularization
- High Variance: More data, regularization, simpler model, dropout
```

---

**Q2: Implement Gradient Descent from scratch**

```python
import numpy as np

class LinearRegressionGD:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iter = n_iterations
        self.weights = None
        self.bias = None
        self.losses = []
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for _ in range(self.n_iter):
            # Forward pass
            y_pred = np.dot(X, self.weights) + self.bias
            
            # Compute loss (MSE)
            loss = np.mean((y_pred - y) ** 2)
            self.losses.append(loss)
            
            # Compute gradients
            dw = (2 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (2 / n_samples) * np.sum(y_pred - y)
            
            # Update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
        
        return self
    
    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

# Stochastic Gradient Descent with mini-batches
def sgd_step(params, grads, learning_rate):
    return {k: params[k] - learning_rate * grads[k] for k in params}

# Adam Optimizer
class AdamOptimizer:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}  # First moment
        self.v = {}  # Second moment
        self.t = 0
    
    def update(self, params, grads):
        self.t += 1
        for key in params:
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key])
                self.v[key] = np.zeros_like(params[key])
            
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grads[key]**2
            
            # Bias correction
            m_hat = self.m[key] / (1 - self.beta1**self.t)
            v_hat = self.v[key] / (1 - self.beta2**self.t)
            
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        
        return params
```

---

**Q3: Explain different types of regularization**

```python
import numpy as np

# L1 Regularization (Lasso) - Promotes sparsity
# Loss = MSE + λ * Σ|w|
def l1_loss(y_true, y_pred, weights, lambda_):
    mse = np.mean((y_true - y_pred) ** 2)
    l1_penalty = lambda_ * np.sum(np.abs(weights))
    return mse + l1_penalty

# L2 Regularization (Ridge) - Prevents large weights
# Loss = MSE + λ * Σw²
def l2_loss(y_true, y_pred, weights, lambda_):
    mse = np.mean((y_true - y_pred) ** 2)
    l2_penalty = lambda_ * np.sum(weights ** 2)
    return mse + l2_penalty

# Elastic Net - Combination of L1 and L2
# Loss = MSE + λ1 * Σ|w| + λ2 * Σw²

# Dropout (Neural Networks)
def dropout_forward(x, dropout_rate, training=True):
    if not training:
        return x
    mask = np.random.binomial(1, 1 - dropout_rate, size=x.shape)
    return x * mask / (1 - dropout_rate)  # Scale during training

# Early Stopping
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
    
    def should_stop(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience
```

---

**Q4: Explain cross-validation and implement K-Fold**

```python
import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

def k_fold_cross_validation(X, y, model, k=5):
    """Manual K-Fold implementation."""
    n_samples = len(X)
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    fold_size = n_samples // k
    scores = []
    
    for i in range(k):
        # Split indices
        val_start = i * fold_size
        val_end = (i + 1) * fold_size if i < k - 1 else n_samples
        
        val_indices = indices[val_start:val_end]
        train_indices = np.concatenate([indices[:val_start], indices[val_end:]])
        
        # Split data
        X_train, X_val = X[train_indices], X[val_indices]
        y_train, y_val = y[train_indices], y[val_indices]
        
        # Train and evaluate
        model.fit(X_train, y_train)
        score = model.score(X_val, y_val)
        scores.append(score)
    
    return np.mean(scores), np.std(scores)

# Using sklearn
kf = KFold(n_splits=5, shuffle=True, random_state=42)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # For classification

for train_idx, val_idx in kf.split(X):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
```

---

**Q5: What evaluation metrics would you use for imbalanced classification?**

```python
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    precision_recall_curve
)
import numpy as np

def evaluate_imbalanced(y_true, y_pred, y_prob):
    """Comprehensive evaluation for imbalanced classification."""
    
    # Confusion Matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # Precision: Of predicted positives, how many are correct?
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    # Recall (Sensitivity): Of actual positives, how many were found?
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    # Specificity: Of actual negatives, how many were correct?
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # F1 Score: Harmonic mean of precision and recall
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # F-beta: Weighted F1 (beta=2 weighs recall higher)
    beta = 2
    f_beta = (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall)
    
    # ROC-AUC: Area under ROC curve
    roc_auc = roc_auc_score(y_true, y_prob)
    
    # PR-AUC: Area under Precision-Recall curve (better for imbalanced)
    pr_auc = average_precision_score(y_true, y_prob)
    
    # Matthews Correlation Coefficient (balanced measure)
    mcc = (tp * tn - fp * fn) / np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    
    return {
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'f1': f1,
        'f_beta': f_beta,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'mcc': mcc
    }

# Handling Class Imbalance:
# 1. Resampling: SMOTE, undersampling, oversampling
# 2. Class weights: model.fit(X, y, class_weight='balanced')
# 3. Threshold tuning: Adjust decision threshold based on PR curve
# 4. Ensemble methods: BalancedRandomForest, EasyEnsemble
```

---

### Learning Resources - ML/DS

| Resource | Link | Type |
|----------|------|------|
| Andrew Ng's ML Course | https://www.coursera.org/learn/machine-learning | Course |
| Fast.ai | https://www.fast.ai/ | Course |
| Hands-On ML (Book) | https://www.oreilly.com/library/view/hands-on-machine-learning/9781492032632/ | Book |
| StatQuest | https://www.youtube.com/c/joshstarmer | YouTube |
| Kaggle Learn | https://www.kaggle.com/learn | Tutorials |
| Papers With Code | https://paperswithcode.com/ | Papers |
| ML Interviews Book | https://huyenchip.com/ml-interviews-book/ | Book |
| Scikit-learn Docs | https://scikit-learn.org/stable/documentation.html | Documentation |

---

## 6. Distributed Systems & APIs

### Interview Questions & Answers

**Q1: Explain CAP theorem and PACELC**

```
CAP Theorem:
In a distributed system, you can only guarantee 2 of 3:
- Consistency: Every read receives most recent write
- Availability: Every request receives a response
- Partition Tolerance: System works despite network partitions

┌─────────────────────────────────────────────────────────────┐
│                         CAP                                 │
│                          C                                  │
│                         /\                                  │
│                        /  \                                 │
│                  CP   /    \  CA                            │
│              (MongoDB)/      \(RDBMS)                       │
│                      /        \                             │
│                     /__________\                            │
│                    A     AP     P                           │
│                      (Cassandra)                            │
└─────────────────────────────────────────────────────────────┘

Since network partitions are inevitable, real choice is CP vs AP:
- CP: System refuses requests during partition (bank transactions)
- AP: System serves stale data during partition (social media)

PACELC Extension:
If Partition: choose Availability or Consistency
Else: choose Latency or Consistency

Examples:
- DynamoDB: PA/EL (Available during partition, Low latency otherwise)
- MongoDB: PC/EC (Consistent during partition, Consistent otherwise)
- Cassandra: PA/EL (Tunable consistency)
```

---

**Q2: Design a consistent hashing system**

```python
import hashlib
from bisect import bisect_left, insort
from typing import List, Optional

class ConsistentHash:
    def __init__(self, nodes: List[str] = None, virtual_nodes: int = 100):
        self.virtual_nodes = virtual_nodes
        self.ring = []  # Sorted list of hashes
        self.hash_to_node = {}  # Map hash → node
        
        if nodes:
            for node in nodes:
                self.add_node(node)
    
    def _hash(self, key: str) -> int:
        """Generate hash for a key."""
        return int(hashlib.md5(key.encode()).hexdigest(), 16)
    
    def add_node(self, node: str) -> None:
        """Add a node with virtual nodes."""
        for i in range(self.virtual_nodes):
            virtual_key = f"{node}:{i}"
            hash_value = self._hash(virtual_key)
            insort(self.ring, hash_value)
            self.hash_to_node[hash_value] = node
    
    def remove_node(self, node: str) -> None:
        """Remove a node and its virtual nodes."""
        for i in range(self.virtual_nodes):
            virtual_key = f"{node}:{i}"
            hash_value = self._hash(virtual_key)
            self.ring.remove(hash_value)
            del self.hash_to_node[hash_value]
    
    def get_node(self, key: str) -> Optional[str]:
        """Get the node responsible for a key."""
        if not self.ring:
            return None
        
        hash_value = self._hash(key)
        idx = bisect_left(self.ring, hash_value)
        
        # Wrap around to first node if past the end
        if idx == len(self.ring):
            idx = 0
        
        return self.hash_to_node[self.ring[idx]]
    
    def get_nodes(self, key: str, n: int = 3) -> List[str]:
        """Get n nodes for replication."""
        if not self.ring:
            return []
        
        hash_value = self._hash(key)
        idx = bisect_left(self.ring, hash_value)
        
        nodes = []
        seen = set()
        
        for i in range(len(self.ring)):
            node_idx = (idx + i) % len(self.ring)
            node = self.hash_to_node[self.ring[node_idx]]
            
            if node not in seen:
                nodes.append(node)
                seen.add(node)
                if len(nodes) == n:
                    break
        
        return nodes

# Usage
ch = ConsistentHash(['node1', 'node2', 'node3'])
print(ch.get_node('user:123'))  # Returns responsible node
print(ch.get_nodes('user:123', 3))  # Returns 3 nodes for replication
```

---

**Q3: Explain different database isolation levels**

```
Isolation Levels (from least to most strict):

┌──────────────────┬──────────────┬──────────────────┬────────────────┐
│ Isolation Level  │ Dirty Read   │ Non-Repeatable   │ Phantom Read   │
│                  │              │ Read             │                │
├──────────────────┼──────────────┼──────────────────┼────────────────┤
│ Read Uncommitted │ Possible     │ Possible         │ Possible       │
│ Read Committed   │ Not Possible │ Possible         │ Possible       │
│ Repeatable Read  │ Not Possible │ Not Possible     │ Possible       │
│ Serializable     │ Not Possible │ Not Possible     │ Not Possible   │
└──────────────────┴──────────────┴──────────────────┴────────────────┘

Anomalies:
1. Dirty Read: Reading uncommitted changes from another transaction
2. Non-Repeatable Read: Same query returns different results within transaction
3. Phantom Read: New rows appear in repeated range queries

Implementation Mechanisms:
- Locking: Shared locks (read), Exclusive locks (write)
- MVCC: Multi-Version Concurrency Control
  - Each transaction sees a snapshot
  - Writers don't block readers
  - Used by PostgreSQL, MySQL InnoDB

PostgreSQL Example:
BEGIN;
SET TRANSACTION ISOLATION LEVEL SERIALIZABLE;
-- Your queries here
COMMIT;
```

---

**Q4: Design a RESTful API with best practices**

```python
"""
REST API Design Best Practices
"""

# URL Design
# ✓ Use nouns, not verbs
# ✓ Use plural names
# ✓ Use hyphens for readability
# ✓ Hierarchical relationships

# Good:
GET    /api/v1/users              # List users
GET    /api/v1/users/{id}         # Get user
POST   /api/v1/users              # Create user
PUT    /api/v1/users/{id}         # Update user (full)
PATCH  /api/v1/users/{id}         # Update user (partial)
DELETE /api/v1/users/{id}         # Delete user
GET    /api/v1/users/{id}/orders  # Get user's orders

# Bad:
GET    /api/v1/getUsers
POST   /api/v1/createUser
GET    /api/v1/user_orders

# HTTP Status Codes
"""
2xx Success:
  200 OK - General success
  201 Created - Resource created
  204 No Content - Success with no body (DELETE)

4xx Client Errors:
  400 Bad Request - Invalid input
  401 Unauthorized - Authentication required
  403 Forbidden - No permission
  404 Not Found - Resource doesn't exist
  409 Conflict - Resource conflict
  422 Unprocessable Entity - Validation error
  429 Too Many Requests - Rate limited

5xx Server Errors:
  500 Internal Server Error - Unexpected error
  502 Bad Gateway - Upstream error
  503 Service Unavailable - Temporary overload
"""

# Pagination
GET /api/v1/users?page=2&per_page=20
GET /api/v1/users?cursor=eyJpZCI6MTAwfQ&limit=20  # Cursor-based

# Response format
{
    "data": [...],
    "meta": {
        "total": 1000,
        "page": 2,
        "per_page": 20,
        "total_pages": 50
    },
    "links": {
        "self": "/api/v1/users?page=2",
        "next": "/api/v1/users?page=3",
        "prev": "/api/v1/users?page=1"
    }
}

# Error Response
{
    "error": {
        "code": "VALIDATION_ERROR",
        "message": "Invalid input data",
        "details": [
            {"field": "email", "message": "Invalid email format"},
            {"field": "age", "message": "Must be positive"}
        ]
    }
}

# Filtering, Sorting, Field Selection
GET /api/v1/users?status=active&role=admin           # Filtering
GET /api/v1/users?sort=-created_at,name              # Sorting (- for desc)
GET /api/v1/users?fields=id,name,email               # Sparse fieldsets

# Versioning strategies
/api/v1/users          # URL path (recommended)
Accept: application/vnd.api+json;version=1  # Header
/api/users?version=1   # Query param (not recommended)

# FastAPI Implementation
from fastapi import FastAPI, Query, Path, HTTPException
from pydantic import BaseModel
from typing import List, Optional

app = FastAPI()

class UserCreate(BaseModel):
    email: str
    name: str

class UserResponse(BaseModel):
    id: int
    email: str
    name: str

@app.get("/api/v1/users", response_model=List[UserResponse])
async def list_users(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    status: Optional[str] = Query(None),
    sort: str = Query("-created_at")
):
    # Implementation
    pass

@app.get("/api/v1/users/{user_id}", response_model=UserResponse)
async def get_user(user_id: int = Path(..., ge=1)):
    user = await fetch_user(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user
```

---

### Learning Resources - Distributed Systems

| Resource | Link | Type |
|----------|------|------|
| Designing Data-Intensive Apps | https://dataintensive.net/ | Book |
| MIT 6.824 Distributed Systems | https://pdos.csail.mit.edu/6.824/ | Course |
| Distributed Systems for Fun | https://book.mixu.net/distsys/ | Book |
| Jepsen (Distributed Testing) | https://jepsen.io/ | Blog |
| Martin Fowler's Blog | https://martinfowler.com/ | Blog |
| The Morning Paper | https://blog.acolyer.org/ | Blog |

---

## 7. Cloud & CI/CD

### Interview Questions & Answers

**Q1: Explain different AWS compute options and when to use each**

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        AWS Compute Options                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  EC2 (Virtual Machines)                                                 │
│  └─ Use when: Need full control, specific OS/hardware, long-running    │
│                                                                         │
│  ECS/EKS (Containers)                                                   │
│  └─ Use when: Microservices, consistent environments, orchestration    │
│                                                                         │
│  Lambda (Serverless)                                                    │
│  └─ Use when: Event-driven, sporadic workloads, <15 min execution      │
│                                                                         │
│  Fargate (Serverless Containers)                                        │
│  └─ Use when: Containers without managing servers                       │
│                                                                         │
│  Elastic Beanstalk (PaaS)                                               │
│  └─ Use when: Quick deployment, managed infrastructure                  │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘

Lambda Example:
import json
import boto3

def lambda_handler(event, context):
    # Process S3 event
    bucket = event['Records'][0]['s3']['bucket']['name']
    key = event['Records'][0]['s3']['object']['key']
    
    # Process file
    s3 = boto3.client('s3')
    response = s3.get_object(Bucket=bucket, Key=key)
    content = response['Body'].read()
    
    return {
        'statusCode': 200,
        'body': json.dumps({'processed': key})
    }
```

---

**Q2: Design a CI/CD pipeline**

```yaml
# .github/workflows/ci-cd.yml
name: CI/CD Pipeline

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

env:
  PYTHON_VERSION: '3.11'
  DOCKER_REGISTRY: ghcr.io
  IMAGE_NAME: ${{ github.repository }}

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: ${{ env.PYTHON_VERSION }}
      
      - name: Install dependencies
        run: |
          pip install ruff mypy black isort
      
      - name: Run linters
        run: |
          ruff check .
          black --check .
          isort --check-only .
          mypy src/

  test:
    runs-on: ubuntu-latest
    needs: lint
    services:
      postgres:
        image: postgres:15
        env:
          POSTGRES_PASSWORD: test
        options: >-
          --health-cmd pg_isready
          --health-interval 10s
          --health-timeout 5s
          --health-retries 5
        ports:
          - 5432:5432
    
    steps:
      - uses: actions/checkout@v4
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: ${{ env.PYTHON_VERSION }}
          cache: 'pip'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install pytest pytest-cov pytest-asyncio
      
      - name: Run tests
        env:
          DATABASE_URL: postgresql://postgres:test@localhost:5432/test
        run: |
          pytest --cov=src --cov-report=xml
      
      - name: Upload coverage
        uses: codecov/codecov-action@v3

  build:
    runs-on: ubuntu-latest
    needs: test
    if: github.event_name == 'push'
    
    steps:
      - uses: actions/checkout@v4
      
      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v3
      
      - name: Login to Registry
        uses: docker/login-action@v3
        with:
          registry: ${{ env.DOCKER_REGISTRY }}
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      
      - name: Build and push
        uses: docker/build-push-action@v5
        with:
          context: .
          push: true
          tags: |
            ${{ env.DOCKER_REGISTRY }}/${{ env.IMAGE_NAME }}:${{ github.sha }}
            ${{ env.DOCKER_REGISTRY }}/${{ env.IMAGE_NAME }}:latest
          cache-from: type=gha
          cache-to: type=gha,mode=max

  deploy-staging:
    runs-on: ubuntu-latest
    needs: build
    if: github.ref == 'refs/heads/develop'
    environment: staging
    
    steps:
      - name: Deploy to staging
        run: |
          # kubectl, helm, or AWS CLI commands
          echo "Deploying to staging..."

  deploy-production:
    runs-on: ubuntu-latest
    needs: build
    if: github.ref == 'refs/heads/main'
    environment: production
    
    steps:
      - name: Deploy to production
        run: |
          echo "Deploying to production..."
```

---

**Q3: Explain Infrastructure as Code (Terraform basics)**

```hcl
# main.tf - AWS ECS Fargate Example

terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
  
  backend "s3" {
    bucket = "terraform-state-bucket"
    key    = "prod/terraform.tfstate"
    region = "us-west-2"
  }
}

provider "aws" {
  region = var.aws_region
}

# Variables
variable "aws_region" {
  default = "us-west-2"
}

variable "environment" {
  default = "production"
}

# VPC
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "5.0.0"

  name = "${var.environment}-vpc"
  cidr = "10.0.0.0/16"

  azs             = ["${var.aws_region}a", "${var.aws_region}b"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24"]
  public_subnets  = ["10.0.101.0/24", "10.0.102.0/24"]

  enable_nat_gateway = true
  single_nat_gateway = true
}

# ECS Cluster
resource "aws_ecs_cluster" "main" {
  name = "${var.environment}-cluster"

  setting {
    name  = "containerInsights"
    value = "enabled"
  }
}

# ECS Task Definition
resource "aws_ecs_task_definition" "app" {
  family                   = "${var.environment}-app"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = 256
  memory                   = 512
  execution_role_arn       = aws_iam_role.ecs_execution.arn

  container_definitions = jsonencode([
    {
      name  = "app"
      image = "${var.ecr_repository_url}:latest"
      portMappings = [
        {
          containerPort = 8000
          hostPort      = 8000
        }
      ]
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          awslogs-group         = "/ecs/${var.environment}-app"
          awslogs-region        = var.aws_region
          awslogs-stream-prefix = "ecs"
        }
      }
    }
  ])
}

# ECS Service
resource "aws_ecs_service" "app" {
  name            = "${var.environment}-app"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.app.arn
  desired_count   = 2
  launch_type     = "FARGATE"

  network_configuration {
    subnets         = module.vpc.private_subnets
    security_groups = [aws_security_group.ecs.id]
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.app.arn
    container_name   = "app"
    container_port   = 8000
  }
}

# Outputs
output "alb_dns_name" {
  value = aws_lb.main.dns_name
}
```

---

### Learning Resources - Cloud & CI/CD

| Resource | Link | Type |
|----------|------|------|
| AWS Documentation | https://docs.aws.amazon.com/ | Documentation |
| AWS Well-Architected | https://aws.amazon.com/architecture/well-architected/ | Best Practices |
| GCP Documentation | https://cloud.google.com/docs | Documentation |
| Azure Documentation | https://docs.microsoft.com/azure/ | Documentation |
| Terraform Documentation | https://www.terraform.io/docs | Documentation |
| GitHub Actions Docs | https://docs.github.com/actions | Documentation |
| Docker Documentation | https://docs.docker.com/ | Documentation |
| Kubernetes Documentation | https://kubernetes.io/docs/ | Documentation |
| Cloud Design Patterns | https://docs.microsoft.com/azure/architecture/patterns/ | Patterns |

---

## 8. Coding Platform Practice

### Recommended LeetCode Problems by Topic

#### Arrays & Hashing
| Problem | Difficulty | Link |
|---------|------------|------|
| Two Sum | Easy | https://leetcode.com/problems/two-sum/ |
| Group Anagrams | Medium | https://leetcode.com/problems/group-anagrams/ |
| Top K Frequent Elements | Medium | https://leetcode.com/problems/top-k-frequent-elements/ |
| Product of Array Except Self | Medium | https://leetcode.com/problems/product-of-array-except-self/ |

#### Two Pointers
| Problem | Difficulty | Link |
|---------|------------|------|
| Valid Palindrome | Easy | https://leetcode.com/problems/valid-palindrome/ |
| 3Sum | Medium | https://leetcode.com/problems/3sum/ |
| Container With Most Water | Medium | https://leetcode.com/problems/container-with-most-water/ |
| Trapping Rain Water | Hard | https://leetcode.com/problems/trapping-rain-water/ |

#### Sliding Window
| Problem | Difficulty | Link |
|---------|------------|------|
| Best Time to Buy and Sell Stock | Easy | https://leetcode.com/problems/best-time-to-buy-and-sell-stock/ |
| Longest Substring Without Repeating | Medium | https://leetcode.com/problems/longest-substring-without-repeating-characters/ |
| Minimum Window Substring | Hard | https://leetcode.com/problems/minimum-window-substring/ |

#### Binary Search
| Problem | Difficulty | Link |
|---------|------------|------|
| Binary Search | Easy | https://leetcode.com/problems/binary-search/ |
| Search in Rotated Sorted Array | Medium | https://leetcode.com/problems/search-in-rotated-sorted-array/ |
| Median of Two Sorted Arrays | Hard | https://leetcode.com/problems/median-of-two-sorted-arrays/ |

#### Trees
| Problem | Difficulty | Link |
|---------|------------|------|
| Invert Binary Tree | Easy | https://leetcode.com/problems/invert-binary-tree/ |
| Validate Binary Search Tree | Medium | https://leetcode.com/problems/validate-binary-search-tree/ |
| Binary Tree Level Order Traversal | Medium | https://leetcode.com/problems/binary-tree-level-order-traversal/ |
| Serialize and Deserialize Tree | Hard | https://leetcode.com/problems/serialize-and-deserialize-binary-tree/ |

#### Graphs
| Problem | Difficulty | Link |
|---------|------------|------|
| Number of Islands | Medium | https://leetcode.com/problems/number-of-islands/ |
| Clone Graph | Medium | https://leetcode.com/problems/clone-graph/ |
| Course Schedule | Medium | https://leetcode.com/problems/course-schedule/ |
| Word Ladder | Hard | https://leetcode.com/problems/word-ladder/ |

#### Dynamic Programming
| Problem | Difficulty | Link |
|---------|------------|------|
| Climbing Stairs | Easy | https://leetcode.com/problems/climbing-stairs/ |
| Coin Change | Medium | https://leetcode.com/problems/coin-change/ |
| Longest Increasing Subsequence | Medium | https://leetcode.com/problems/longest-increasing-subsequence/ |
| Edit Distance | Hard | https://leetcode.com/problems/edit-distance/ |

---

### Study Plan Timeline

#### Week 1-2: Python Fundamentals
- [ ] Review Python advanced concepts (decorators, metaclasses, GIL)
- [ ] Practice with asyncio and FastAPI
- [ ] Build a small project using async patterns

#### Week 3-4: Data Structures & Algorithms
- [ ] Complete NeetCode 150 (or similar curated list)
- [ ] Focus on patterns: Two Pointers, Sliding Window, Binary Search
- [ ] Time yourself - aim for 15-20 min easy, 25-30 min medium

#### Week 5-6: System Design
- [ ] Study common system design patterns
- [ ] Practice designing: URL Shortener, Twitter, Chat System
- [ ] Learn about trade-offs (CAP, consistency vs availability)

#### Week 7-8: Cloud & Infrastructure
- [ ] Hands-on with AWS/GCP (free tier)
- [ ] Build and deploy a containerized application
- [ ] Set up a CI/CD pipeline

#### Ongoing: Mock Interviews
- [ ] Practice with Pramp (free): https://www.pramp.com/
- [ ] Use Interviewing.io: https://interviewing.io/
- [ ] Record yourself and review

---

## Quick Reference Cheat Sheet

```python
# Time Complexity Quick Reference
O(1)       - Hash table lookup, array access
O(log n)   - Binary search, balanced BST operations
O(n)       - Linear search, single loop
O(n log n) - Efficient sorting (merge, quick, heap)
O(n²)      - Nested loops, bubble sort
O(2^n)     - Recursive subsets
O(n!)      - Permutations

# Space Complexity
O(1)       - Fixed variables
O(n)       - Linear data structure
O(n²)      - 2D matrix

# Python Time Complexities
list.append()      O(1)
list.pop()         O(1)
list.pop(0)        O(n)     # Use collections.deque
list[i]            O(1)
x in list          O(n)     # Use set for O(1)
dict[key]          O(1)
x in dict          O(1)
set.add()          O(1)
x in set           O(1)
heapq.heappush()   O(log n)
heapq.heappop()    O(log n)
sorted()           O(n log n)
```

---

## Final Tips

1. **Communicate clearly** - Think out loud during interviews
2. **Clarify requirements** - Ask questions before coding
3. **Start with brute force** - Then optimize
4. **Test your code** - Walk through with examples
5. **Know your resume** - Be ready to discuss all projects
6. **Practice under time pressure** - Use a timer
7. **Review fundamentals** - Don't skip the basics
8. **Stay calm** - It's okay to not know everything

Good luck with your interview preparation! 🚀
