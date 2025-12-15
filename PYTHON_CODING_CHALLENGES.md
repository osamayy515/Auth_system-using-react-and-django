# Python Coding Challenges - Common Interview Questions

## Table of Contents
1. [String Manipulation](#string-manipulation)
2. [Array & List Problems](#array--list-problems)
3. [Dictionary & HashMap](#dictionary--hashmap)
4. [Tree & Graph Problems](#tree--graph-problems)
5. [Concurrency & Parallelism](#concurrency--parallelism)
6. [Advanced Python Features](#advanced-python-features)

---

## String Manipulation

### 1. Valid Anagram
**Problem**: Determine if two strings are anagrams.

```python
def is_anagram(s: str, t: str) -> bool:
    """
    Time: O(n), Space: O(1) - limited to 26 characters
    """
    if len(s) != len(t):
        return False
    
    # Method 1: Using Counter
    from collections import Counter
    return Counter(s) == Counter(t)
    
    # Method 2: Using sorting
    return sorted(s) == sorted(t)
    
    # Method 3: Manual counting
    count = {}
    for char in s:
        count[char] = count.get(char, 0) + 1
    
    for char in t:
        if char not in count:
            return False
        count[char] -= 1
        if count[char] < 0:
            return False
    
    return all(v == 0 for v in count.values())
```

### 2. Longest Substring Without Repeating Characters
**Problem**: Find length of longest substring without repeating characters.

```python
def length_of_longest_substring(s: str) -> int:
    """
    Time: O(n), Space: O(min(n, m)) where m is charset size
    """
    char_index = {}
    max_length = 0
    start = 0
    
    for end, char in enumerate(s):
        # If char is in the map and its index is >= start
        if char in char_index and char_index[char] >= start:
            start = char_index[char] + 1
        
        char_index[char] = end
        max_length = max(max_length, end - start + 1)
    
    return max_length

# Test
print(length_of_longest_substring("abcabcbb"))  # 3 ("abc")
print(length_of_longest_substring("bbbbb"))     # 1 ("b")
print(length_of_longest_substring("pwwkew"))    # 3 ("wke")
```

### 3. Group Anagrams
**Problem**: Group strings that are anagrams of each other.

```python
def group_anagrams(strs: list[str]) -> list[list[str]]:
    """
    Time: O(n * k log k) where k is max length of string
    Space: O(n * k)
    """
    from collections import defaultdict
    
    # Method 1: Using sorted string as key
    anagrams = defaultdict(list)
    for s in strs:
        key = ''.join(sorted(s))
        anagrams[key].append(s)
    return list(anagrams.values())
    
    # Method 2: Using character count as key
    anagrams = defaultdict(list)
    for s in strs:
        count = [0] * 26
        for char in s:
            count[ord(char) - ord('a')] += 1
        anagrams[tuple(count)].append(s)
    return list(anagrams.values())

# Test
print(group_anagrams(["eat","tea","tan","ate","nat","bat"]))
# [["eat","tea","ate"],["tan","nat"],["bat"]]
```

### 4. Palindrome Substrings
**Problem**: Count all palindromic substrings.

```python
def count_palindromic_substrings(s: str) -> int:
    """
    Time: O(n²), Space: O(1)
    """
    def expand_around_center(left: int, right: int) -> int:
        count = 0
        while left >= 0 and right < len(s) and s[left] == s[right]:
            count += 1
            left -= 1
            right += 1
        return count
    
    total = 0
    for i in range(len(s)):
        # Odd length palindromes
        total += expand_around_center(i, i)
        # Even length palindromes
        total += expand_around_center(i, i + 1)
    
    return total

# Test
print(count_palindromic_substrings("abc"))   # 3
print(count_palindromic_substrings("aaa"))   # 6
```

---

## Array & List Problems

### 5. Two Sum
**Problem**: Find indices of two numbers that add up to target.

```python
def two_sum(nums: list[int], target: int) -> list[int]:
    """
    Time: O(n), Space: O(n)
    """
    seen = {}
    for i, num in enumerate(nums):
        complement = target - num
        if complement in seen:
            return [seen[complement], i]
        seen[num] = i
    return []

# Test
print(two_sum([2, 7, 11, 15], 9))  # [0, 1]
```

### 6. Best Time to Buy and Sell Stock
**Problem**: Find maximum profit from stock prices.

```python
def max_profit(prices: list[int]) -> int:
    """
    Time: O(n), Space: O(1)
    """
    min_price = float('inf')
    max_profit = 0
    
    for price in prices:
        min_price = min(min_price, price)
        profit = price - min_price
        max_profit = max(max_profit, profit)
    
    return max_profit

# Multiple transactions allowed
def max_profit_multiple(prices: list[int]) -> int:
    """
    Buy and sell multiple times
    Time: O(n), Space: O(1)
    """
    total_profit = 0
    for i in range(1, len(prices)):
        if prices[i] > prices[i - 1]:
            total_profit += prices[i] - prices[i - 1]
    return total_profit

# Test
print(max_profit([7, 1, 5, 3, 6, 4]))  # 5
print(max_profit_multiple([7, 1, 5, 3, 6, 4]))  # 7
```

### 7. Product of Array Except Self
**Problem**: Return array where each element is product of all others.

```python
def product_except_self(nums: list[int]) -> list[int]:
    """
    Time: O(n), Space: O(1) - output array doesn't count
    """
    n = len(nums)
    result = [1] * n
    
    # Calculate left products
    left_product = 1
    for i in range(n):
        result[i] = left_product
        left_product *= nums[i]
    
    # Calculate right products and multiply
    right_product = 1
    for i in range(n - 1, -1, -1):
        result[i] *= right_product
        right_product *= nums[i]
    
    return result

# Test
print(product_except_self([1, 2, 3, 4]))  # [24, 12, 8, 6]
```

### 8. Maximum Subarray (Kadane's Algorithm)
**Problem**: Find contiguous subarray with maximum sum.

```python
def max_subarray(nums: list[int]) -> int:
    """
    Time: O(n), Space: O(1)
    """
    max_sum = current_sum = nums[0]
    
    for num in nums[1:]:
        current_sum = max(num, current_sum + num)
        max_sum = max(max_sum, current_sum)
    
    return max_sum

# Return the actual subarray
def max_subarray_with_indices(nums: list[int]) -> tuple:
    """
    Returns (max_sum, start_index, end_index)
    """
    max_sum = current_sum = nums[0]
    start = end = temp_start = 0
    
    for i in range(1, len(nums)):
        if nums[i] > current_sum + nums[i]:
            current_sum = nums[i]
            temp_start = i
        else:
            current_sum += nums[i]
        
        if current_sum > max_sum:
            max_sum = current_sum
            start = temp_start
            end = i
    
    return max_sum, start, end

# Test
print(max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]))  # 6
```

### 9. Merge Intervals
**Problem**: Merge overlapping intervals.

```python
def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    """
    Time: O(n log n), Space: O(n)
    """
    if not intervals:
        return []
    
    # Sort by start time
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    
    for current in intervals[1:]:
        last = merged[-1]
        
        if current[0] <= last[1]:
            # Overlapping intervals, merge
            last[1] = max(last[1], current[1])
        else:
            # Non-overlapping interval, add to result
            merged.append(current)
    
    return merged

# Test
print(merge_intervals([[1,3],[2,6],[8,10],[15,18]]))
# [[1,6],[8,10],[15,18]]
```

### 10. Rotate Array
**Problem**: Rotate array to the right by k steps.

```python
def rotate_array(nums: list[int], k: int) -> None:
    """
    Time: O(n), Space: O(1)
    Modifies nums in-place
    """
    n = len(nums)
    k = k % n
    
    # Method 1: Reverse approach
    def reverse(left: int, right: int):
        while left < right:
            nums[left], nums[right] = nums[right], nums[left]
            left += 1
            right -= 1
    
    # Reverse entire array
    reverse(0, n - 1)
    # Reverse first k elements
    reverse(0, k - 1)
    # Reverse remaining elements
    reverse(k, n - 1)

# Test
nums = [1, 2, 3, 4, 5, 6, 7]
rotate_array(nums, 3)
print(nums)  # [5, 6, 7, 1, 2, 3, 4]
```

---

## Dictionary & HashMap

### 11. LRU Cache
**Problem**: Implement Least Recently Used cache.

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

# Using custom doubly linked list
class Node:
    def __init__(self, key=0, value=0):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None

class LRUCacheOptimized:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}  # key -> node
        # Dummy head and tail
        self.head = Node()
        self.tail = Node()
        self.head.next = self.tail
        self.tail.prev = self.head
    
    def _remove(self, node: Node):
        """Remove node from linked list"""
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_node
        next_node.prev = prev_node
    
    def _add_to_head(self, node: Node):
        """Add node right after head"""
        node.next = self.head.next
        node.prev = self.head
        self.head.next.prev = node
        self.head.next = node
    
    def get(self, key: int) -> int:
        if key in self.cache:
            node = self.cache[key]
            self._remove(node)
            self._add_to_head(node)
            return node.value
        return -1
    
    def put(self, key: int, value: int) -> None:
        if key in self.cache:
            node = self.cache[key]
            node.value = value
            self._remove(node)
            self._add_to_head(node)
        else:
            node = Node(key, value)
            self.cache[key] = node
            self._add_to_head(node)
            
            if len(self.cache) > self.capacity:
                # Remove LRU (node before tail)
                lru = self.tail.prev
                self._remove(lru)
                del self.cache[lru.key]
```

### 12. Top K Frequent Elements
**Problem**: Find k most frequent elements in array.

```python
def top_k_frequent(nums: list[int], k: int) -> list[int]:
    """
    Time: O(n log k), Space: O(n)
    """
    from collections import Counter
    import heapq
    
    # Method 1: Using Counter and heap
    count = Counter(nums)
    return heapq.nlargest(k, count.keys(), key=count.get)
    
    # Method 2: Bucket sort (O(n) time)
    count = Counter(nums)
    buckets = [[] for _ in range(len(nums) + 1)]
    
    for num, freq in count.items():
        buckets[freq].append(num)
    
    result = []
    for freq in range(len(buckets) - 1, 0, -1):
        for num in buckets[freq]:
            result.append(num)
            if len(result) == k:
                return result
    
    return result

# Test
print(top_k_frequent([1, 1, 1, 2, 2, 3], 2))  # [1, 2]
```

### 13. Design HashMap
**Problem**: Implement a HashMap from scratch.

```python
class MyHashMap:
    def __init__(self):
        self.size = 1000
        self.buckets = [[] for _ in range(self.size)]
    
    def _hash(self, key: int) -> int:
        return key % self.size
    
    def put(self, key: int, value: int) -> None:
        hash_key = self._hash(key)
        bucket = self.buckets[hash_key]
        
        # Update if key exists
        for i, (k, v) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        
        # Add new key-value pair
        bucket.append((key, value))
    
    def get(self, key: int) -> int:
        hash_key = self._hash(key)
        bucket = self.buckets[hash_key]
        
        for k, v in bucket:
            if k == key:
                return v
        
        return -1
    
    def remove(self, key: int) -> None:
        hash_key = self._hash(key)
        bucket = self.buckets[hash_key]
        
        for i, (k, v) in enumerate(bucket):
            if k == key:
                bucket.pop(i)
                return
```

---

## Tree & Graph Problems

### 14. Binary Tree Level Order Traversal
**Problem**: Return level order traversal of binary tree.

```python
from collections import deque

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

def level_order(root: TreeNode) -> list[list[int]]:
    """
    Time: O(n), Space: O(n)
    """
    if not root:
        return []
    
    result = []
    queue = deque([root])
    
    while queue:
        level_size = len(queue)
        current_level = []
        
        for _ in range(level_size):
            node = queue.popleft()
            current_level.append(node.val)
            
            if node.left:
                queue.append(node.left)
            if node.right:
                queue.append(node.right)
        
        result.append(current_level)
    
    return result

# Zigzag level order
def zigzag_level_order(root: TreeNode) -> list[list[int]]:
    if not root:
        return []
    
    result = []
    queue = deque([root])
    left_to_right = True
    
    while queue:
        level_size = len(queue)
        current_level = deque()
        
        for _ in range(level_size):
            node = queue.popleft()
            
            if left_to_right:
                current_level.append(node.val)
            else:
                current_level.appendleft(node.val)
            
            if node.left:
                queue.append(node.left)
            if node.right:
                queue.append(node.right)
        
        result.append(list(current_level))
        left_to_right = not left_to_right
    
    return result
```

### 15. Validate Binary Search Tree
**Problem**: Check if a tree is a valid BST.

```python
def is_valid_bst(root: TreeNode) -> bool:
    """
    Time: O(n), Space: O(h) where h is height
    """
    def validate(node, min_val, max_val):
        if not node:
            return True
        
        if node.val <= min_val or node.val >= max_val:
            return False
        
        return (validate(node.left, min_val, node.val) and
                validate(node.right, node.val, max_val))
    
    return validate(root, float('-inf'), float('inf'))

# Using inorder traversal
def is_valid_bst_inorder(root: TreeNode) -> bool:
    """
    Inorder traversal of BST should be sorted
    """
    prev = float('-inf')
    stack = []
    current = root
    
    while stack or current:
        while current:
            stack.append(current)
            current = current.left
        
        current = stack.pop()
        
        if current.val <= prev:
            return False
        
        prev = current.val
        current = current.right
    
    return True
```

### 16. Lowest Common Ancestor
**Problem**: Find LCA of two nodes in binary tree.

```python
def lowest_common_ancestor(root: TreeNode, p: TreeNode, q: TreeNode) -> TreeNode:
    """
    Time: O(n), Space: O(h)
    """
    if not root or root == p or root == q:
        return root
    
    left = lowest_common_ancestor(root.left, p, q)
    right = lowest_common_ancestor(root.right, p, q)
    
    if left and right:
        return root
    
    return left if left else right

# For BST (optimized)
def lca_bst(root: TreeNode, p: TreeNode, q: TreeNode) -> TreeNode:
    """
    Time: O(h), Space: O(1)
    """
    while root:
        if p.val < root.val and q.val < root.val:
            root = root.left
        elif p.val > root.val and q.val > root.val:
            root = root.right
        else:
            return root
    return None
```

### 17. Graph - Number of Islands
**Problem**: Count number of islands in 2D grid.

```python
def num_islands(grid: list[list[str]]) -> int:
    """
    Time: O(m*n), Space: O(m*n)
    """
    if not grid:
        return 0
    
    rows, cols = len(grid), len(grid[0])
    islands = 0
    
    def dfs(r: int, c: int):
        if (r < 0 or r >= rows or c < 0 or c >= cols or
            grid[r][c] != '1'):
            return
        
        grid[r][c] = '0'  # Mark as visited
        
        # Explore all 4 directions
        dfs(r + 1, c)
        dfs(r - 1, c)
        dfs(r, c + 1)
        dfs(r, c - 1)
    
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == '1':
                islands += 1
                dfs(r, c)
    
    return islands

# BFS approach
def num_islands_bfs(grid: list[list[str]]) -> int:
    from collections import deque
    
    if not grid:
        return 0
    
    rows, cols = len(grid), len(grid[0])
    islands = 0
    
    def bfs(r: int, c: int):
        queue = deque([(r, c)])
        grid[r][c] = '0'
        
        while queue:
            row, col = queue.popleft()
            
            for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                new_row, new_col = row + dr, col + dc
                
                if (0 <= new_row < rows and 0 <= new_col < cols and
                    grid[new_row][new_col] == '1'):
                    queue.append((new_row, new_col))
                    grid[new_row][new_col] = '0'
    
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == '1':
                islands += 1
                bfs(r, c)
    
    return islands
```

### 18. Course Schedule (Cycle Detection)
**Problem**: Determine if you can finish all courses given prerequisites.

```python
def can_finish(num_courses: int, prerequisites: list[list[int]]) -> bool:
    """
    Detect cycle in directed graph using DFS
    Time: O(V + E), Space: O(V + E)
    """
    from collections import defaultdict
    
    # Build adjacency list
    graph = defaultdict(list)
    for course, prereq in prerequisites:
        graph[course].append(prereq)
    
    # 0: unvisited, 1: visiting, 2: visited
    state = [0] * num_courses
    
    def has_cycle(course: int) -> bool:
        if state[course] == 1:
            return True  # Cycle detected
        if state[course] == 2:
            return False  # Already processed
        
        state[course] = 1  # Mark as visiting
        
        for prereq in graph[course]:
            if has_cycle(prereq):
                return True
        
        state[course] = 2  # Mark as visited
        return False
    
    for course in range(num_courses):
        if has_cycle(course):
            return False
    
    return True

# Topological sort approach
def can_finish_topological(num_courses: int, prerequisites: list[list[int]]) -> bool:
    from collections import defaultdict, deque
    
    # Build graph and in-degree array
    graph = defaultdict(list)
    in_degree = [0] * num_courses
    
    for course, prereq in prerequisites:
        graph[prereq].append(course)
        in_degree[course] += 1
    
    # Start with courses that have no prerequisites
    queue = deque([i for i in range(num_courses) if in_degree[i] == 0])
    completed = 0
    
    while queue:
        course = queue.popleft()
        completed += 1
        
        for next_course in graph[course]:
            in_degree[next_course] -= 1
            if in_degree[next_course] == 0:
                queue.append(next_course)
    
    return completed == num_courses
```

---

## Concurrency & Parallelism

### 19. Thread-Safe Counter
**Problem**: Implement a thread-safe counter.

```python
import threading
from threading import Lock, RLock

class Counter:
    def __init__(self):
        self._value = 0
        self._lock = Lock()
    
    def increment(self):
        with self._lock:
            self._value += 1
    
    def decrement(self):
        with self._lock:
            self._value -= 1
    
    def get_value(self):
        with self._lock:
            return self._value

# Using RLock for recursive locking
class ReentrantCounter:
    def __init__(self):
        self._value = 0
        self._lock = RLock()
    
    def increment_by(self, n):
        with self._lock:
            for _ in range(n):
                self.increment()
    
    def increment(self):
        with self._lock:
            self._value += 1

# Test
counter = Counter()
threads = []

def worker():
    for _ in range(1000):
        counter.increment()

for _ in range(10):
    t = threading.Thread(target=worker)
    t.start()
    threads.append(t)

for t in threads:
    t.join()

print(counter.get_value())  # Should be 10000
```

### 20. Producer-Consumer Pattern
**Problem**: Implement producer-consumer using Queue.

```python
import queue
import threading
import time
import random

def producer_consumer():
    q = queue.Queue(maxsize=10)
    
    def producer(id):
        while True:
            item = random.randint(1, 100)
            q.put(item)
            print(f"Producer {id} produced {item}")
            time.sleep(random.uniform(0.1, 0.5))
    
    def consumer(id):
        while True:
            item = q.get()
            print(f"Consumer {id} consumed {item}")
            q.task_done()
            time.sleep(random.uniform(0.1, 0.5))
    
    # Create producers and consumers
    producers = [threading.Thread(target=producer, args=(i,)) for i in range(2)]
    consumers = [threading.Thread(target=consumer, args=(i,)) for i in range(3)]
    
    for p in producers:
        p.daemon = True
        p.start()
    
    for c in consumers:
        c.daemon = True
        c.start()
    
    # Run for a while
    time.sleep(5)
    q.join()

# Using asyncio
import asyncio

async def async_producer_consumer():
    queue = asyncio.Queue(maxsize=10)
    
    async def producer(id):
        for i in range(10):
            item = f"item-{id}-{i}"
            await queue.put(item)
            print(f"Producer {id} produced {item}")
            await asyncio.sleep(random.uniform(0.1, 0.3))
    
    async def consumer(id):
        while True:
            item = await queue.get()
            print(f"Consumer {id} consumed {item}")
            queue.task_done()
            await asyncio.sleep(random.uniform(0.1, 0.3))
    
    # Create tasks
    producers = [asyncio.create_task(producer(i)) for i in range(2)]
    consumers = [asyncio.create_task(consumer(i)) for i in range(3)]
    
    # Wait for producers to finish
    await asyncio.gather(*producers)
    
    # Wait for queue to be empty
    await queue.join()
    
    # Cancel consumers
    for c in consumers:
        c.cancel()

# asyncio.run(async_producer_consumer())
```

### 21. Async Web Scraper
**Problem**: Implement concurrent web scraper.

```python
import asyncio
import aiohttp
from typing import List

async def fetch_url(session: aiohttp.ClientSession, url: str) -> str:
    """Fetch single URL"""
    try:
        async with session.get(url, timeout=10) as response:
            return await response.text()
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return ""

async def fetch_all_urls(urls: List[str]) -> List[str]:
    """Fetch multiple URLs concurrently"""
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_url(session, url) for url in urls]
        return await asyncio.gather(*tasks)

# With rate limiting
class RateLimitedScraper:
    def __init__(self, max_concurrent=5):
        self.semaphore = asyncio.Semaphore(max_concurrent)
    
    async def fetch_url(self, session: aiohttp.ClientSession, url: str) -> str:
        async with self.semaphore:
            try:
                async with session.get(url, timeout=10) as response:
                    return await response.text()
            except Exception as e:
                print(f"Error: {e}")
                return ""
    
    async def scrape_urls(self, urls: List[str]) -> List[str]:
        async with aiohttp.ClientSession() as session:
            tasks = [self.fetch_url(session, url) for url in urls]
            return await asyncio.gather(*tasks)

# Usage
# urls = ["http://example.com"] * 10
# scraper = RateLimitedScraper(max_concurrent=3)
# results = asyncio.run(scraper.scrape_urls(urls))
```

---

## Advanced Python Features

### 22. Metaclass for Singleton
**Problem**: Implement Singleton pattern using metaclass.

```python
class SingletonMeta(type):
    """Metaclass for Singleton pattern"""
    _instances = {}
    
    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            instance = super().__call__(*args, **kwargs)
            cls._instances[cls] = instance
        return cls._instances[cls]

class Database(metaclass=SingletonMeta):
    def __init__(self):
        print("Database connection initialized")
        self.connection = "connected"

# Test
db1 = Database()  # Prints: Database connection initialized
db2 = Database()  # No print
print(db1 is db2)  # True

# Thread-safe Singleton
import threading

class ThreadSafeSingletonMeta(type):
    _instances = {}
    _lock = threading.Lock()
    
    def __call__(cls, *args, **kwargs):
        with cls._lock:
            if cls not in cls._instances:
                instance = super().__call__(*args, **kwargs)
                cls._instances[cls] = instance
        return cls._instances[cls]
```

### 23. Context Manager
**Problem**: Implement custom context manager.

```python
# Method 1: Using class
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
        # Return False to propagate exceptions
        return False

# Method 2: Using contextmanager decorator
from contextlib import contextmanager

@contextmanager
def file_manager(filename, mode):
    file = open(filename, mode)
    try:
        yield file
    finally:
        file.close()

# Database transaction context manager
class DatabaseTransaction:
    def __init__(self, connection):
        self.connection = connection
    
    def __enter__(self):
        self.connection.begin()
        return self.connection
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.connection.commit()
        else:
            self.connection.rollback()
        return False

# Timer context manager
import time

@contextmanager
def timer(name):
    start = time.time()
    try:
        yield
    finally:
        end = time.time()
        print(f"{name} took {end - start:.4f} seconds")

# Usage
with timer("Long operation"):
    time.sleep(1)
```

### 24. Descriptor Protocol
**Problem**: Implement property validation using descriptors.

```python
class Validator:
    def __init__(self, min_value=None, max_value=None):
        self.min_value = min_value
        self.max_value = max_value
    
    def __set_name__(self, owner, name):
        self.name = name
        self.private_name = f'_{name}'
    
    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return getattr(obj, self.private_name, None)
    
    def __set__(self, obj, value):
        if self.min_value is not None and value < self.min_value:
            raise ValueError(f'{self.name} must be >= {self.min_value}')
        if self.max_value is not None and value > self.max_value:
            raise ValueError(f'{self.name} must be <= {self.max_value}')
        setattr(obj, self.private_name, value)

class Person:
    age = Validator(min_value=0, max_value=150)
    salary = Validator(min_value=0)
    
    def __init__(self, age, salary):
        self.age = age
        self.salary = salary

# Test
person = Person(30, 50000)
print(person.age)  # 30

try:
    person.age = -5  # Raises ValueError
except ValueError as e:
    print(e)

# Lazy property descriptor
class LazyProperty:
    def __init__(self, func):
        self.func = func
        self.name = func.__name__
    
    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        
        value = self.func(obj)
        setattr(obj, self.name, value)
        return value

class Circle:
    def __init__(self, radius):
        self.radius = radius
    
    @LazyProperty
    def area(self):
        print("Computing area...")
        return 3.14159 * self.radius ** 2

# Test
c = Circle(5)
print(c.area)  # Prints "Computing area..." and value
print(c.area)  # Just prints value (cached)
```

### 25. Generator Patterns
**Problem**: Implement useful generator patterns.

```python
# Infinite sequence
def infinite_sequence():
    num = 0
    while True:
        yield num
        num += 1

# Take n items from infinite generator
from itertools import islice

gen = infinite_sequence()
first_10 = list(islice(gen, 10))
print(first_10)  # [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

# Generator pipeline
def read_large_file(file_path):
    """Generator that yields lines from file"""
    with open(file_path) as f:
        for line in f:
            yield line.strip()

def filter_lines(lines, pattern):
    """Filter lines containing pattern"""
    for line in lines:
        if pattern in line:
            yield line

def process_line(lines):
    """Process each line"""
    for line in lines:
        yield line.upper()

# Usage
# lines = read_large_file('huge_file.txt')
# filtered = filter_lines(lines, 'ERROR')
# processed = process_line(filtered)
# for line in processed:
#     print(line)

# Generator for batching
def batch_generator(iterable, batch_size):
    """Yield batches of specified size"""
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch

# Test
numbers = range(15)
for batch in batch_generator(numbers, 4):
    print(batch)
# [0, 1, 2, 3]
# [4, 5, 6, 7]
# [8, 9, 10, 11]
# [12, 13, 14]

# Coroutine (generator-based)
def averager():
    """Compute running average"""
    total = 0.0
    count = 0
    average = None
    
    while True:
        term = yield average
        total += term
        count += 1
        average = total / count

# Usage
# avg = averager()
# next(avg)  # Prime the coroutine
# print(avg.send(10))  # 10.0
# print(avg.send(20))  # 15.0
# print(avg.send(30))  # 20.0
```

---

## Bonus: Real-World Scenarios

### 26. Rate Limiter API Middleware
**Problem**: Implement FastAPI middleware for rate limiting.

```python
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
import time
from collections import defaultdict
import asyncio

class RateLimiter:
    def __init__(self, calls: int, period: int):
        self.calls = calls
        self.period = period
        self.requests = defaultdict(list)
        self.lock = asyncio.Lock()
    
    async def is_allowed(self, key: str) -> bool:
        async with self.lock:
            now = time.time()
            
            # Remove old requests
            self.requests[key] = [
                req_time for req_time in self.requests[key]
                if now - req_time < self.period
            ]
            
            # Check rate limit
            if len(self.requests[key]) < self.calls:
                self.requests[key].append(now)
                return True
            
            return False

app = FastAPI()
rate_limiter = RateLimiter(calls=10, period=60)  # 10 calls per minute

@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    # Use IP address as key (or user_id from auth)
    client_ip = request.client.host
    
    if not await rate_limiter.is_allowed(client_ip):
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded"}
        )
    
    response = await call_next(request)
    return response

@app.get("/api/data")
async def get_data():
    return {"message": "Success"}
```

### 27. Data Processing Pipeline
**Problem**: Build ETL pipeline with error handling.

```python
import pandas as pd
from typing import Callable, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPipeline:
    def __init__(self):
        self.transformations: List[Callable] = []
    
    def add_transformation(self, func: Callable):
        """Add transformation function to pipeline"""
        self.transformations.append(func)
        return self
    
    def run(self, data: pd.DataFrame) -> pd.DataFrame:
        """Execute pipeline"""
        result = data.copy()
        
        for i, transform in enumerate(self.transformations):
            try:
                logger.info(f"Running transformation {i+1}: {transform.__name__}")
                result = transform(result)
                logger.info(f"Shape after {transform.__name__}: {result.shape}")
            except Exception as e:
                logger.error(f"Error in {transform.__name__}: {e}")
                raise
        
        return result

# Example transformations
def remove_nulls(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna()

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    df[numeric_cols] = (df[numeric_cols] - df[numeric_cols].mean()) / df[numeric_cols].std()
    return df

def filter_outliers(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    return df

# Usage
pipeline = (DataPipeline()
    .add_transformation(remove_nulls)
    .add_transformation(filter_outliers)
    .add_transformation(normalize_columns))

# df = pd.read_csv('data.csv')
# result = pipeline.run(df)
```

### 28. Caching Decorator with Expiration
**Problem**: Implement cache with TTL support.

```python
import time
import functools
from typing import Any, Callable

def timed_cache(ttl: int):
    """Cache with time-to-live in seconds"""
    def decorator(func: Callable) -> Callable:
        cache = {}
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key = str((args, frozenset(kwargs.items())))
            
            if key in cache:
                result, timestamp = cache[key]
                if time.time() - timestamp < ttl:
                    print(f"Cache hit for {func.__name__}")
                    return result
                else:
                    print(f"Cache expired for {func.__name__}")
            
            print(f"Computing {func.__name__}")
            result = func(*args, **kwargs)
            cache[key] = (result, time.time())
            return result
        
        def clear_cache():
            cache.clear()
        
        wrapper.clear_cache = clear_cache
        return wrapper
    
    return decorator

# Example usage
@timed_cache(ttl=5)
def expensive_computation(n: int) -> int:
    time.sleep(2)
    return n ** 2

# Test
print(expensive_computation(5))  # Computes
print(expensive_computation(5))  # Cache hit
time.sleep(6)
print(expensive_computation(5))  # Cache expired, recomputes
```

This covers the most common Python coding challenges asked in technical interviews!
