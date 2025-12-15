# Quick Reference Guide - Interview Prep

## 🚀 Top 20 Python Interview Questions

### 1. What is the GIL?
**Answer**: Global Interpreter Lock - mutex that protects Python objects, prevents multiple threads from executing Python bytecode simultaneously. Use multiprocessing for CPU-bound tasks, asyncio for I/O-bound.

### 2. Explain decorators
**Answer**: Functions that modify behavior of other functions/methods. Use `@wraps` from functools.
```python
from functools import wraps
def decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        # before
        result = func(*args, **kwargs)
        # after
        return result
    return wrapper
```

### 3. What's the difference between list and tuple?
**Answer**: Lists are mutable, tuples immutable. Tuples are faster, hashable (can be dict keys), use less memory.

### 4. Explain generators
**Answer**: Functions that yield values lazily using `yield`. Memory efficient for large sequences.
```python
def gen():
    yield 1
    yield 2
```

### 5. What is `*args` and `**kwargs`?
**Answer**: `*args` = variable positional arguments (tuple), `**kwargs` = variable keyword arguments (dict)

### 6. Explain list comprehension
**Answer**: Concise way to create lists: `[expr for item in iterable if condition]`

### 7. What is `__init__` and `__new__`?
**Answer**: `__new__` creates instance (rarely used), `__init__` initializes it

### 8. Explain context managers
**Answer**: Objects with `__enter__` and `__exit__` methods. Used with `with` statement for resource management.

### 9. What is the difference between `==` and `is`?
**Answer**: `==` compares values, `is` compares identity (memory address)

### 10. Explain asyncio
**Answer**: Library for concurrent programming using async/await. Event loop manages coroutines.

### 11. What are metaclasses?
**Answer**: Classes of classes. Control class creation. `type` is default metaclass.

### 12. Explain Python memory management
**Answer**: Reference counting + generational garbage collection for cycles

### 13. What is duck typing?
**Answer**: "If it walks like a duck and quacks like a duck, it's a duck" - type determined by behavior, not inheritance

### 14. Explain closures
**Answer**: Function that remembers variables from enclosing scope
```python
def outer():
    x = 1
    def inner():
        return x
    return inner
```

### 15. What is MRO (Method Resolution Order)?
**Answer**: Order in which Python searches for methods in inheritance. Use `Class.__mro__` or `Class.mro()`

### 16. Explain `@staticmethod` vs `@classmethod`
**Answer**: `@staticmethod` - no self/cls, `@classmethod` - receives class as first arg

### 17. What are descriptors?
**Answer**: Objects with `__get__`, `__set__`, `__delete__` methods. Properties are descriptors.

### 18. Explain shallow vs deep copy
**Answer**: Shallow copies references, deep copies recursively. Use `copy` vs `deepcopy`

### 19. What is `__slots__`?
**Answer**: Restricts instance attributes, saves memory by not creating `__dict__`

### 20. Explain iterators vs iterables
**Answer**: Iterable has `__iter__`, iterator has `__iter__` and `__next__`

---

## 🎯 Top 10 Algorithm Patterns

### 1. Two Pointers
```python
# Find pair with target sum in sorted array
def two_sum_sorted(arr, target):
    left, right = 0, len(arr) - 1
    while left < right:
        curr_sum = arr[left] + arr[right]
        if curr_sum == target:
            return [left, right]
        elif curr_sum < target:
            left += 1
        else:
            right -= 1
```

### 2. Sliding Window
```python
# Max sum subarray of size k
def max_sum_subarray(arr, k):
    window_sum = sum(arr[:k])
    max_sum = window_sum
    for i in range(len(arr) - k):
        window_sum = window_sum - arr[i] + arr[i + k]
        max_sum = max(max_sum, window_sum)
    return max_sum
```

### 3. Fast & Slow Pointers
```python
# Detect cycle in linked list
def has_cycle(head):
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow == fast:
            return True
    return False
```

### 4. BFS (Level Order Traversal)
```python
from collections import deque
def bfs(root):
    if not root:
        return []
    queue = deque([root])
    result = []
    while queue:
        node = queue.popleft()
        result.append(node.val)
        if node.left:
            queue.append(node.left)
        if node.right:
            queue.append(node.right)
    return result
```

### 5. DFS (Depth First Search)
```python
def dfs(root):
    if not root:
        return []
    return [root.val] + dfs(root.left) + dfs(root.right)
```

### 6. Dynamic Programming
```python
# Fibonacci with memoization
def fib(n, memo={}):
    if n in memo:
        return memo[n]
    if n <= 1:
        return n
    memo[n] = fib(n-1, memo) + fib(n-2, memo)
    return memo[n]
```

### 7. Backtracking
```python
# Generate all subsets
def subsets(nums):
    result = []
    def backtrack(start, path):
        result.append(path[:])
        for i in range(start, len(nums)):
            path.append(nums[i])
            backtrack(i + 1, path)
            path.pop()
    backtrack(0, [])
    return result
```

### 8. Binary Search
```python
def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1
```

### 9. Merge Intervals
```python
def merge_intervals(intervals):
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for current in intervals[1:]:
        if current[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], current[1])
        else:
            merged.append(current)
    return merged
```

### 10. Topological Sort
```python
from collections import defaultdict, deque
def topological_sort(n, edges):
    graph = defaultdict(list)
    in_degree = [0] * n
    
    for u, v in edges:
        graph[u].append(v)
        in_degree[v] += 1
    
    queue = deque([i for i in range(n) if in_degree[i] == 0])
    result = []
    
    while queue:
        node = queue.popleft()
        result.append(node)
        for neighbor in graph[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)
    
    return result if len(result) == n else []
```

---

## 🏗️ System Design Checklist

### Step 1: Requirements (5 min)
- [ ] Functional requirements
- [ ] Non-functional requirements (scalability, availability, latency)
- [ ] Scale estimates (users, requests/sec, storage)

### Step 2: High-Level Design (10 min)
- [ ] Draw major components
- [ ] API design
- [ ] Data flow

### Step 3: Database Design (5 min)
- [ ] Schema
- [ ] SQL vs NoSQL choice
- [ ] Indexing strategy

### Step 4: Deep Dive (15 min)
- [ ] Bottlenecks
- [ ] Caching strategy
- [ ] Load balancing
- [ ] Sharding/partitioning
- [ ] Replication

### Step 5: Tradeoffs (5 min)
- [ ] CAP theorem choices
- [ ] Consistency vs Availability
- [ ] Cost vs Performance

---

## 📊 ML Quick Facts

### Bias-Variance Tradeoff
- **High Bias** → Underfitting → Add complexity
- **High Variance** → Overfitting → More data, regularization

### Regularization
- **L1 (Lasso)**: Feature selection, sparse weights
- **L2 (Ridge)**: Prevent large weights
- **Elastic Net**: L1 + L2

### Common Metrics
```python
# Classification
- Accuracy = (TP + TN) / Total
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 * (Precision * Recall) / (Precision + Recall)

# Regression
- MSE = mean((y_true - y_pred)²)
- RMSE = sqrt(MSE)
- MAE = mean(|y_true - y_pred|)
- R² = 1 - SS_res / SS_tot
```

### Cross-Validation
```python
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X, y, cv=5)
```

---

## ⚡ Performance Optimization Quick Tips

### 1. Use Built-ins
```python
# Slow
result = []
for x in range(1000):
    result.append(x**2)

# Fast
result = [x**2 for x in range(1000)]
```

### 2. Use Local Variables
```python
# Slow
def process(items):
    for item in items:
        result = len(items)  # Global lookup each time

# Fast
def process(items):
    length = len(items)  # Store locally
    for item in items:
        result = length
```

### 3. String Concatenation
```python
# Slow
s = ""
for i in range(1000):
    s += str(i)

# Fast
s = "".join(str(i) for i in range(1000))
```

### 4. Use `set` for Membership
```python
# Slow (O(n))
if item in my_list:
    pass

# Fast (O(1))
if item in my_set:
    pass
```

### 5. Use Generators
```python
# Memory heavy
squares = [x**2 for x in range(1000000)]

# Memory efficient
squares = (x**2 for x in range(1000000))
```

---

## 🎯 Blind 75 LeetCode Problems (Must Do)

### Array
1. Two Sum
2. Best Time to Buy and Sell Stock
3. Contains Duplicate
4. Product of Array Except Self
5. Maximum Subarray
6. Maximum Product Subarray
7. Find Minimum in Rotated Sorted Array
8. Search in Rotated Sorted Array
9. 3Sum
10. Container With Most Water

### Binary
11. Sum of Two Integers
12. Number of 1 Bits
13. Counting Bits
14. Missing Number
15. Reverse Bits

### Dynamic Programming
16. Climbing Stairs
17. Coin Change
18. Longest Increasing Subsequence
19. Longest Common Subsequence
20. Word Break
21. Combination Sum
22. House Robber
23. House Robber II
24. Decode Ways
25. Unique Paths
26. Jump Game

### Graph
27. Clone Graph
28. Course Schedule
29. Pacific Atlantic Water Flow
30. Number of Islands
31. Longest Consecutive Sequence
32. Graph Valid Tree
33. Number of Connected Components

### Interval
34. Insert Interval
35. Merge Intervals
36. Non-overlapping Intervals
37. Meeting Rooms (premium)
38. Meeting Rooms II (premium)

### Linked List
39. Reverse a Linked List
40. Detect Cycle in a Linked List
41. Merge Two Sorted Lists
42. Merge K Sorted Lists
43. Remove Nth Node From End Of List
44. Reorder List

### Matrix
45. Set Matrix Zeroes
46. Spiral Matrix
47. Rotate Image
48. Word Search

### String
49. Longest Substring Without Repeating Characters
50. Longest Repeating Character Replacement
51. Minimum Window Substring
52. Valid Anagram
53. Group Anagrams
54. Valid Parentheses
55. Valid Palindrome
56. Longest Palindromic Substring
57. Palindromic Substrings
58. Encode and Decode Strings (premium)

### Tree
59. Maximum Depth of Binary Tree
60. Same Tree
61. Invert/Flip Binary Tree
62. Binary Tree Maximum Path Sum
63. Binary Tree Level Order Traversal
64. Serialize and Deserialize Binary Tree
65. Subtree of Another Tree
66. Construct Binary Tree from Preorder and Inorder
67. Validate Binary Search Tree
68. Kth Smallest Element in a BST
69. Lowest Common Ancestor of BST
70. Implement Trie (Prefix Tree)
71. Add and Search Word
72. Word Search II

### Heap
73. Merge K Sorted Lists (also in Linked List)
74. Top K Frequent Elements
75. Find Median from Data Stream

---

## 📅 Interview Day Checklist

### 24 Hours Before
- [ ] Review key concepts
- [ ] Get 8 hours sleep
- [ ] Prepare questions for interviewer
- [ ] Test video/audio setup

### 30 Minutes Before
- [ ] Use restroom
- [ ] Get water
- [ ] Test tech again
- [ ] Review company info
- [ ] Deep breathing exercises

### During Interview
- [ ] Smile and be enthusiastic
- [ ] Ask clarifying questions
- [ ] Think out loud
- [ ] Handle hints gracefully
- [ ] Test your code
- [ ] Discuss time/space complexity

### After Interview
- [ ] Send thank you email within 24 hours
- [ ] Note what went well/poorly
- [ ] Practice weak areas
- [ ] Follow up after 1 week if no response

---

## 💡 Common Interview Mistakes to Avoid

1. ❌ **Starting to code immediately** → Ask clarifying questions first
2. ❌ **Silent coding** → Think out loud
3. ❌ **Ignoring hints** → Interviewers want to help
4. ❌ **Not testing** → Walk through with examples
5. ❌ **Giving up too easily** → Show perseverance
6. ❌ **Memorizing solutions** → Understand patterns
7. ❌ **Poor time management** → Practice with timer
8. ❌ **Not asking questions** → Show curiosity
9. ❌ **Negative attitude** → Stay positive
10. ❌ **Lying about experience** → Be honest

---

## 🚀 Last Minute Tips

### 1 Week Before
- Solve 2-3 problems daily
- Review system design concepts
- Practice behavioral answers

### 1 Day Before
- Light review only
- Early sleep
- Prepare outfit/setup

### Morning Of
- Light breakfast
- Exercise/meditation
- Arrive early (online: 15 min early)

### During Interview
- Breathe
- Be yourself
- Show enthusiasm
- Ask for clarification
- Stay positive

---

## 📞 Resources At A Glance

- **LeetCode**: https://leetcode.com/
- **NeetCode**: https://neetcode.io/
- **System Design Primer**: https://github.com/donnemartin/system-design-primer
- **Pramp** (Mock): https://www.pramp.com/
- **Real Python**: https://realpython.com/

---

**Remember**: You've got this! Trust your preparation. 💪

Good luck! 🍀
