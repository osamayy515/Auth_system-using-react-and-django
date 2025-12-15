# System Design & ML/DS Interview Questions

## Table of Contents
1. [System Design Questions](#system-design-questions)
2. [Machine Learning Theory](#machine-learning-theory)
3. [Data Science Case Studies](#data-science-case-studies)
4. [ML System Design](#ml-system-design)
5. [SQL & Database Questions](#sql--database-questions)

---

## System Design Questions

### 1. Design Twitter/Social Media Feed

**Requirements:**
- Users can post tweets (280 chars)
- Follow/unfollow other users
- View personalized feed
- 100M daily active users
- Read-heavy system (100:1 read/write ratio)

**Solution:**

```
1. High-Level Architecture:
   ┌──────────┐     ┌──────────┐     ┌──────────┐
   │  Client  │────▶│   CDN    │     │   LB     │
   └──────────┘     └──────────┘     └────┬─────┘
                                           │
                    ┌──────────────────────┼───────────────┐
                    │                      │               │
              ┌─────▼─────┐        ┌──────▼─────┐  ┌─────▼─────┐
              │  API      │        │   Feed     │  │  Timeline │
              │  Gateway  │        │  Service   │  │  Service  │
              └───────────┘        └────────────┘  └───────────┘
                    │                      │               │
              ┌─────┴──────┬──────────────┴───────────────┘
              │            │
        ┌─────▼─────┐  ┌──▼──────────┐
        │  User DB  │  │  Tweet DB   │
        │ (Postgres)│  │ (Cassandra) │
        └───────────┘  └─────────────┘
              │
        ┌─────▼──────┐
        │  Redis     │
        │  (Cache)   │
        └────────────┘

2. Database Schema:

Users Table:
- user_id (PK)
- username
- email
- created_at

Tweets Table:
- tweet_id (PK)
- user_id (FK)
- content
- created_at
- likes_count
- retweets_count

Follows Table:
- follower_id (FK)
- followee_id (FK)
- created_at

3. Feed Generation Approaches:

A. Fan-out on Write (Push Model):
   - When user posts tweet, write to all followers' feeds
   - Pros: Fast reads
   - Cons: Slow writes for users with many followers
   
   Implementation:
   ```python
   def post_tweet(user_id, content):
       tweet_id = create_tweet(user_id, content)
       followers = get_followers(user_id)
       
       for follower_id in followers:
           redis.zadd(f'feed:{follower_id}', 
                     {tweet_id: timestamp})
       
       return tweet_id
   
   def get_feed(user_id, limit=20):
       tweet_ids = redis.zrevrange(
           f'feed:{user_id}', 0, limit-1
       )
       return get_tweets_by_ids(tweet_ids)
   ```

B. Fan-out on Read (Pull Model):
   - When user requests feed, fetch from followed users
   - Pros: Fast writes
   - Cons: Slow reads
   
   Implementation:
   ```python
   def get_feed(user_id, limit=20):
       following = get_following(user_id)
       
       tweets = []
       for followee_id in following:
           user_tweets = get_user_tweets(
               followee_id, limit=100
           )
           tweets.extend(user_tweets)
       
       # Sort by timestamp and return top N
       tweets.sort(key=lambda x: x.created_at, reverse=True)
       return tweets[:limit]
   ```

C. Hybrid Approach:
   - Fan-out for users with few followers
   - Pull for celebrities with millions of followers
   - Cache celebrity tweets separately

4. Caching Strategy:
   - Cache user feeds in Redis (sorted sets)
   - Cache hot tweets (trending)
   - Cache user metadata
   - TTL: 10 minutes for feeds

5. Scaling:
   - Horizontal scaling with load balancers
   - Database sharding by user_id
   - Read replicas for heavy read traffic
   - CDN for media content
```

### 2. Design URL Shortener (bit.ly)

**Requirements:**
- Shorten long URLs
- Redirect to original URL
- 100M URLs shortened per day
- 10:1 read/write ratio
- URLs should be short (7 characters)

**Solution:**

```python
import hashlib
import base62  # Custom base62 encoder
from typing import Optional

class URLShortener:
    """
    Approach 1: Hash-based
    """
    def __init__(self, db):
        self.db = db
        self.base_url = "https://short.ly/"
    
    def shorten(self, long_url: str) -> str:
        # Generate MD5 hash
        hash_value = hashlib.md5(long_url.encode()).hexdigest()
        
        # Take first 7 characters
        short_code = hash_value[:7]
        
        # Handle collisions
        while self.db.exists(short_code):
            hash_value = hashlib.md5(
                (long_url + str(time.time())).encode()
            ).hexdigest()
            short_code = hash_value[:7]
        
        # Store in database
        self.db.set(short_code, long_url)
        
        return self.base_url + short_code
    
    def expand(self, short_code: str) -> Optional[str]:
        return self.db.get(short_code)

class URLShortenerAutoIncrement:
    """
    Approach 2: Auto-increment ID with base62 encoding
    Better for avoiding collisions
    """
    def __init__(self, db):
        self.db = db
        self.base_url = "https://short.ly/"
        self.counter_key = "url_counter"
    
    def _encode_base62(self, num: int) -> str:
        """Convert number to base62"""
        chars = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if num == 0:
            return chars[0]
        
        result = []
        while num:
            result.append(chars[num % 62])
            num //= 62
        
        return ''.join(reversed(result))
    
    def _decode_base62(self, string: str) -> int:
        """Convert base62 string to number"""
        chars = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        num = 0
        for char in string:
            num = num * 62 + chars.index(char)
        return num
    
    def shorten(self, long_url: str) -> str:
        # Get next ID
        url_id = self.db.incr(self.counter_key)
        
        # Encode to base62
        short_code = self._encode_base62(url_id)
        
        # Store mapping
        self.db.set(f"short:{short_code}", long_url)
        self.db.set(f"long:{long_url}", short_code)
        
        return self.base_url + short_code
    
    def expand(self, short_code: str) -> Optional[str]:
        return self.db.get(f"short:{short_code}")

"""
Database Design:

Table: urls
- id (BIGINT, PK, AUTO_INCREMENT)
- short_code (VARCHAR(10), UNIQUE INDEX)
- long_url (TEXT)
- created_at (TIMESTAMP)
- expires_at (TIMESTAMP)
- user_id (INT, FK)

Table: url_analytics
- id (BIGINT, PK)
- short_code (VARCHAR(10), INDEX)
- accessed_at (TIMESTAMP)
- user_agent (VARCHAR(255))
- ip_address (VARCHAR(45))
- referrer (VARCHAR(255))

Caching Strategy:
- Cache popular URLs in Redis
- Use LRU eviction policy
- TTL: No expiration (or based on access pattern)

Scaling:
1. Database Sharding:
   - Shard by range of IDs
   - Or use consistent hashing on short_code

2. Rate Limiting:
   - Limit requests per user/IP
   - Use token bucket algorithm

3. Analytics:
   - Use message queue (Kafka) for click events
   - Process asynchronously
   - Store in data warehouse (e.g., BigQuery)

Capacity Estimation:
- 100M URLs/day = ~1,200 URLs/sec
- With 10:1 read/write ratio: 12,000 reads/sec
- Storage: 100M * 365 * 5 years * 500 bytes = ~90 TB
- With base62 and 7 characters: 62^7 = 3.5 trillion URLs
```

### 3. Design Netflix/Video Streaming Platform

**Requirements:**
- Upload and store videos
- Transcode to multiple formats/resolutions
- Stream videos with minimal buffering
- Support millions of concurrent users
- CDN integration

**Solution:**

```
Architecture:

1. Upload Flow:
   Client → API Gateway → Upload Service → S3 (Raw Video)
                                          ↓
                                    Transcoding Queue (SQS)
                                          ↓
                              Transcoding Workers (EC2/Lambda)
                                          ↓
                                    S3 (Encoded Videos)
                                          ↓
                                    CDN (CloudFront)

2. Streaming Flow:
   Client → CDN → S3 (if CDN miss)

3. Components:

A. Upload Service:
   ```python
   import boto3
   import uuid
   
   class VideoUploadService:
       def __init__(self):
           self.s3 = boto3.client('s3')
           self.sqs = boto3.client('sqs')
           self.bucket = 'videos-raw'
           self.queue_url = 'transcoding-queue-url'
       
       def upload_video(self, user_id, file_stream, filename):
           # Generate unique video ID
           video_id = str(uuid.uuid4())
           
           # Upload to S3
           key = f'raw/{user_id}/{video_id}/{filename}'
           self.s3.upload_fileobj(file_stream, self.bucket, key)
           
           # Send to transcoding queue
           message = {
               'video_id': video_id,
               'user_id': user_id,
               's3_key': key,
               'resolutions': ['1080p', '720p', '480p', '360p']
           }
           self.sqs.send_message(
               QueueUrl=self.queue_url,
               MessageBody=json.dumps(message)
           )
           
           return video_id
   ```

B. Transcoding Service:
   ```python
   import ffmpeg
   
   class VideoTranscoder:
       def __init__(self):
           self.s3 = boto3.client('s3')
           self.encoded_bucket = 'videos-encoded'
       
       def transcode_video(self, video_id, input_key, resolutions):
           # Download from S3
           local_input = f'/tmp/{video_id}_input.mp4'
           self.s3.download_file('videos-raw', input_key, local_input)
           
           encoding_tasks = []
           
           for resolution in resolutions:
               output_key = f'encoded/{video_id}/{resolution}.mp4'
               local_output = f'/tmp/{video_id}_{resolution}.mp4'
               
               # Transcode using ffmpeg
               stream = ffmpeg.input(local_input)
               
               if resolution == '1080p':
                   stream = ffmpeg.output(stream, local_output, 
                                         vcodec='libx264', 
                                         video_bitrate='5M',
                                         s='1920x1080')
               elif resolution == '720p':
                   stream = ffmpeg.output(stream, local_output,
                                         vcodec='libx264',
                                         video_bitrate='2.5M',
                                         s='1280x720')
               # ... other resolutions
               
               ffmpeg.run(stream)
               
               # Upload to S3
               self.s3.upload_file(local_output, 
                                  self.encoded_bucket, 
                                  output_key)
               
               encoding_tasks.append({
                   'resolution': resolution,
                   's3_key': output_key,
                   'cdn_url': f'https://cdn.example.com/{output_key}'
               })
           
           return encoding_tasks
   ```

C. Streaming Service (Adaptive Bitrate):
   ```python
   class StreamingService:
       """
       Uses HLS (HTTP Live Streaming) or DASH
       """
       def generate_manifest(self, video_id):
           # Generate M3U8 playlist for HLS
           manifest = "#EXTM3U\n#EXT-X-VERSION:3\n"
           
           resolutions = ['1080p', '720p', '480p', '360p']
           bitrates = [5000000, 2500000, 1000000, 500000]
           
           for res, bitrate in zip(resolutions, bitrates):
               manifest += f"#EXT-X-STREAM-INF:BANDWIDTH={bitrate},"
               manifest += f"RESOLUTION={res}\n"
               manifest += f"https://cdn.example.com/encoded/{video_id}/{res}.m3u8\n"
           
           return manifest
       
       def get_streaming_url(self, video_id, quality='auto'):
           if quality == 'auto':
               # Return manifest for adaptive streaming
               return f"https://cdn.example.com/manifests/{video_id}.m3u8"
           else:
               # Return specific quality
               return f"https://cdn.example.com/encoded/{video_id}/{quality}.mp4"
   ```

4. Database Schema:

Videos Table:
- video_id (UUID, PK)
- user_id (BIGINT, FK)
- title (VARCHAR)
- description (TEXT)
- duration (INT) -- seconds
- upload_date (TIMESTAMP)
- status (ENUM: 'processing', 'ready', 'failed')
- thumbnail_url (VARCHAR)

Video_Files Table:
- file_id (BIGINT, PK)
- video_id (UUID, FK)
- resolution (VARCHAR)
- bitrate (INT)
- s3_key (VARCHAR)
- cdn_url (VARCHAR)
- file_size (BIGINT)

5. Optimizations:
   - Use CDN with multiple edge locations
   - Implement video chunking (DASH/HLS)
   - Prefetch next chunks based on playback
   - Use Redis for video metadata caching
   - Implement thumbnail generation
   - Add content recommendation system
```

### 4. Design Distributed Cache

**Requirements:**
- Get/Put operations
- LRU eviction policy
- High availability
- Horizontal scalability
- Handle node failures

**Solution:**

```python
import hashlib
import time
from bisect import bisect_right
from typing import Optional, Any
from dataclasses import dataclass
from collections import OrderedDict
import pickle
import socket

@dataclass
class CacheNode:
    host: str
    port: int
    
    def __hash__(self):
        return hash(f"{self.host}:{self.port}")

class ConsistentHash:
    """Consistent hashing for distributing keys across nodes"""
    
    def __init__(self, nodes=None, virtual_nodes=150):
        self.virtual_nodes = virtual_nodes
        self.ring = {}
        self.sorted_keys = []
        self.nodes = set()
        
        if nodes:
            for node in nodes:
                self.add_node(node)
    
    def _hash(self, key: str) -> int:
        return int(hashlib.md5(key.encode()).hexdigest(), 16)
    
    def add_node(self, node: CacheNode):
        """Add node to the ring"""
        self.nodes.add(node)
        
        for i in range(self.virtual_nodes):
            virtual_key = f"{node.host}:{node.port}:{i}"
            hash_key = self._hash(virtual_key)
            self.ring[hash_key] = node
            self.sorted_keys.append(hash_key)
        
        self.sorted_keys.sort()
    
    def remove_node(self, node: CacheNode):
        """Remove node from the ring"""
        self.nodes.discard(node)
        
        for i in range(self.virtual_nodes):
            virtual_key = f"{node.host}:{node.port}:{i}"
            hash_key = self._hash(virtual_key)
            if hash_key in self.ring:
                del self.ring[hash_key]
                self.sorted_keys.remove(hash_key)
    
    def get_node(self, key: str) -> Optional[CacheNode]:
        """Get node responsible for key"""
        if not self.ring:
            return None
        
        hash_key = self._hash(key)
        idx = bisect_right(self.sorted_keys, hash_key)
        
        if idx == len(self.sorted_keys):
            idx = 0
        
        return self.ring[self.sorted_keys[idx]]

class DistributedCache:
    """Distributed cache client"""
    
    def __init__(self, nodes: list[CacheNode], replication_factor=2):
        self.hash_ring = ConsistentHash(nodes)
        self.replication_factor = replication_factor
    
    def _get_nodes_for_key(self, key: str) -> list[CacheNode]:
        """Get primary and replica nodes for key"""
        nodes = []
        hash_key = self.hash_ring._hash(key)
        
        # Get primary node
        primary = self.hash_ring.get_node(key)
        if primary:
            nodes.append(primary)
        
        # Get replica nodes
        for i in range(1, self.replication_factor):
            idx = bisect_right(self.hash_ring.sorted_keys, hash_key) + i
            if idx >= len(self.hash_ring.sorted_keys):
                idx = idx % len(self.hash_ring.sorted_keys)
            
            if idx < len(self.hash_ring.sorted_keys):
                replica = self.hash_ring.ring[self.hash_ring.sorted_keys[idx]]
                if replica not in nodes:
                    nodes.append(replica)
        
        return nodes
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        nodes = self._get_nodes_for_key(key)
        
        # Try each node until we get a value
        for node in nodes:
            try:
                value = self._get_from_node(node, key)
                if value is not None:
                    return value
            except Exception as e:
                print(f"Error getting from {node}: {e}")
                continue
        
        return None
    
    def put(self, key: str, value: Any, ttl: int = 3600):
        """Put value in cache"""
        nodes = self._get_nodes_for_key(key)
        
        success_count = 0
        for node in nodes:
            try:
                self._put_to_node(node, key, value, ttl)
                success_count += 1
            except Exception as e:
                print(f"Error putting to {node}: {e}")
        
        # Quorum write: succeed if majority of replicas written
        return success_count > len(nodes) // 2
    
    def delete(self, key: str):
        """Delete key from cache"""
        nodes = self._get_nodes_for_key(key)
        
        for node in nodes:
            try:
                self._delete_from_node(node, key)
            except Exception as e:
                print(f"Error deleting from {node}: {e}")
    
    def _get_from_node(self, node: CacheNode, key: str) -> Optional[Any]:
        """Get value from specific node"""
        # Send request to node
        # This is a simplified version - in reality, use proper protocol
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((node.host, node.port))
            s.sendall(f"GET {key}\n".encode())
            response = s.recv(4096)
            
            if response.startswith(b"VALUE"):
                return pickle.loads(response[6:])
            return None
    
    def _put_to_node(self, node: CacheNode, key: str, value: Any, ttl: int):
        """Put value to specific node"""
        serialized = pickle.dumps(value)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((node.host, node.port))
            s.sendall(f"PUT {key} {ttl}\n".encode() + serialized)
    
    def _delete_from_node(self, node: CacheNode, key: str):
        """Delete key from specific node"""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((node.host, node.port))
            s.sendall(f"DELETE {key}\n".encode())

class CacheServer:
    """Individual cache server with LRU eviction"""
    
    def __init__(self, max_size: int = 10000):
        self.cache = OrderedDict()
        self.max_size = max_size
        self.expiry = {}  # key -> expiry_time
    
    def get(self, key: str) -> Optional[Any]:
        if key not in self.cache:
            return None
        
        # Check expiry
        if key in self.expiry and time.time() > self.expiry[key]:
            del self.cache[key]
            del self.expiry[key]
            return None
        
        # Move to end (most recently used)
        self.cache.move_to_end(key)
        return self.cache[key]
    
    def put(self, key: str, value: Any, ttl: int = 3600):
        if key in self.cache:
            self.cache.move_to_end(key)
        
        self.cache[key] = value
        self.expiry[key] = time.time() + ttl
        
        # Evict LRU if over capacity
        if len(self.cache) > self.max_size:
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
            if oldest_key in self.expiry:
                del self.expiry[oldest_key]
    
    def delete(self, key: str):
        if key in self.cache:
            del self.cache[key]
        if key in self.expiry:
            del self.expiry[key]
```

---

## Machine Learning Theory

### 5. Bias-Variance Decomposition

**Question**: Explain bias-variance tradeoff with examples.

**Answer**:

```
Total Error = Bias² + Variance + Irreducible Error

1. Bias:
   - Error from wrong assumptions in the learning algorithm
   - High bias → Underfitting
   - Example: Using linear regression for non-linear data
   
2. Variance:
   - Error from sensitivity to small fluctuations in training set
   - High variance → Overfitting
   - Example: Deep decision tree that memorizes training data

3. Tradeoff:
   Simple Model (High Bias, Low Variance):
   - Linear regression
   - Logistic regression
   - Naive Bayes
   
   Complex Model (Low Bias, High Variance):
   - Deep neural networks
   - Decision trees (without pruning)
   - KNN with small K

4. Solutions:
   
   For High Bias:
   - Add more features
   - Use more complex model
   - Decrease regularization
   - Train longer
   
   For High Variance:
   - Get more training data
   - Reduce features (feature selection)
   - Increase regularization
   - Use ensemble methods
   - Apply dropout (neural networks)
   - Early stopping

5. How to Detect:
   ```python
   from sklearn.model_selection import learning_curve
   import matplotlib.pyplot as plt
   
   def plot_learning_curve(estimator, X, y):
       train_sizes, train_scores, val_scores = learning_curve(
           estimator, X, y, 
           cv=5,
           train_sizes=np.linspace(0.1, 1.0, 10),
           n_jobs=-1
       )
       
       train_mean = np.mean(train_scores, axis=1)
       train_std = np.std(train_scores, axis=1)
       val_mean = np.mean(val_scores, axis=1)
       val_std = np.std(val_scores, axis=1)
       
       plt.plot(train_sizes, train_mean, label='Training score')
       plt.plot(train_sizes, val_mean, label='Cross-validation score')
       plt.fill_between(train_sizes, train_mean - train_std,
                        train_mean + train_std, alpha=0.1)
       plt.fill_between(train_sizes, val_mean - val_std,
                        val_mean + val_std, alpha=0.1)
       
       plt.xlabel('Training Size')
       plt.ylabel('Score')
       plt.legend()
       plt.show()
       
       # Interpretation:
       # - If train and val scores both low → High Bias
       # - If large gap between train and val → High Variance
       # - If val score plateaus → Need more data
   ```
```

### 6. Regularization Techniques

**Question**: Explain L1, L2, and other regularization methods.

**Answer**:

```python
import numpy as np
from sklearn.linear_model import Lasso, Ridge, ElasticNet

"""
1. L2 Regularization (Ridge):
   Loss = MSE + λ * Σ(w²)
   
   - Penalizes large weights
   - Doesn't make weights exactly zero
   - Good when all features are relevant
"""

class RidgeRegression:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.weights = None
    
    def fit(self, X, y):
        # Closed-form solution
        n_features = X.shape[1]
        identity = np.eye(n_features)
        
        # w = (X^T X + λI)^(-1) X^T y
        self.weights = np.linalg.inv(
            X.T @ X + self.alpha * identity
        ) @ X.T @ y
    
    def predict(self, X):
        return X @ self.weights

"""
2. L1 Regularization (Lasso):
   Loss = MSE + λ * Σ|w|
   
   - Can make weights exactly zero
   - Performs feature selection
   - Good when many features are irrelevant
"""

# Gradient descent for Lasso
class LassoRegression:
    def __init__(self, alpha=1.0, learning_rate=0.01, n_iters=1000):
        self.alpha = alpha
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
    
    def _soft_threshold(self, x, threshold):
        """Soft thresholding operator"""
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        
        for _ in range(self.n_iters):
            y_pred = X @ self.weights
            
            # Gradient of MSE
            mse_grad = -2 * X.T @ (y - y_pred) / n_samples
            
            # Update with soft thresholding
            self.weights = self._soft_threshold(
                self.weights - self.lr * mse_grad,
                self.lr * self.alpha
            )
    
    def predict(self, X):
        return X @ self.weights

"""
3. Elastic Net:
   Loss = MSE + λ1 * Σ|w| + λ2 * Σ(w²)
   
   - Combines L1 and L2
   - Good when features are correlated
"""

"""
4. Dropout (Neural Networks):
   - Randomly drop neurons during training
   - Prevents co-adaptation of neurons
"""

import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),  # Drop 50% of neurons
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(10, activation='softmax')
])

"""
5. Early Stopping:
   - Stop training when validation error increases
"""

from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

model.fit(X_train, y_train,
          validation_data=(X_val, y_val),
          callbacks=[early_stop])

"""
6. Data Augmentation:
   - Increase training data artificially
"""

from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)

"""
7. Batch Normalization:
   - Normalize activations of each layer
   - Reduces internal covariate shift
"""

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation('relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

"""
Choosing Regularization:
- Use L2 for general purpose
- Use L1 for feature selection
- Use Elastic Net for correlated features
- Use Dropout for deep networks
- Always use early stopping
```

### 7. Gradient Descent Variants

**Question**: Compare different optimization algorithms.

**Answer**:

```python
import numpy as np

class GradientDescentVariants:
    """Implementation of various gradient descent algorithms"""
    
    def __init__(self, learning_rate=0.01):
        self.lr = learning_rate
    
    def vanilla_gd(self, X, y, weights, gradient_fn, n_epochs=100):
        """
        Standard Gradient Descent
        - Computes gradient on entire dataset
        - Slow for large datasets
        """
        for epoch in range(n_epochs):
            gradient = gradient_fn(X, y, weights)
            weights -= self.lr * gradient
        return weights
    
    def sgd(self, X, y, weights, gradient_fn, n_epochs=100):
        """
        Stochastic Gradient Descent
        - Updates weights after each sample
        - Faster but noisier updates
        """
        n_samples = len(X)
        
        for epoch in range(n_epochs):
            indices = np.random.permutation(n_samples)
            
            for idx in indices:
                gradient = gradient_fn(X[idx:idx+1], y[idx:idx+1], weights)
                weights -= self.lr * gradient
        
        return weights
    
    def mini_batch_gd(self, X, y, weights, gradient_fn, 
                      batch_size=32, n_epochs=100):
        """
        Mini-batch Gradient Descent
        - Best of both worlds
        - Updates weights on small batches
        """
        n_samples = len(X)
        
        for epoch in range(n_epochs):
            indices = np.random.permutation(n_samples)
            
            for i in range(0, n_samples, batch_size):
                batch_indices = indices[i:i+batch_size]
                X_batch = X[batch_indices]
                y_batch = y[batch_indices]
                
                gradient = gradient_fn(X_batch, y_batch, weights)
                weights -= self.lr * gradient
        
        return weights
    
    def momentum(self, X, y, weights, gradient_fn, 
                 batch_size=32, n_epochs=100, beta=0.9):
        """
        Momentum
        - Accumulates velocity in directions of persistent gradients
        - Faster convergence
        """
        velocity = np.zeros_like(weights)
        n_samples = len(X)
        
        for epoch in range(n_epochs):
            for i in range(0, n_samples, batch_size):
                X_batch = X[i:i+batch_size]
                y_batch = y[i:i+batch_size]
                
                gradient = gradient_fn(X_batch, y_batch, weights)
                velocity = beta * velocity + self.lr * gradient
                weights -= velocity
        
        return weights
    
    def rmsprop(self, X, y, weights, gradient_fn,
                batch_size=32, n_epochs=100, beta=0.9, epsilon=1e-8):
        """
        RMSprop
        - Adapts learning rate for each parameter
        - Good for non-stationary objectives
        """
        squared_grad = np.zeros_like(weights)
        n_samples = len(X)
        
        for epoch in range(n_epochs):
            for i in range(0, n_samples, batch_size):
                X_batch = X[i:i+batch_size]
                y_batch = y[i:i+batch_size]
                
                gradient = gradient_fn(X_batch, y_batch, weights)
                squared_grad = beta * squared_grad + (1 - beta) * gradient**2
                weights -= self.lr * gradient / (np.sqrt(squared_grad) + epsilon)
        
        return weights
    
    def adam(self, X, y, weights, gradient_fn,
             batch_size=32, n_epochs=100,
             beta1=0.9, beta2=0.999, epsilon=1e-8):
        """
        Adam (Adaptive Moment Estimation)
        - Combines momentum and RMSprop
        - Most popular optimizer
        - Adaptive learning rate
        """
        m = np.zeros_like(weights)  # First moment
        v = np.zeros_like(weights)  # Second moment
        t = 0
        n_samples = len(X)
        
        for epoch in range(n_epochs):
            for i in range(0, n_samples, batch_size):
                t += 1
                X_batch = X[i:i+batch_size]
                y_batch = y[i:i+batch_size]
                
                gradient = gradient_fn(X_batch, y_batch, weights)
                
                # Update biased first moment estimate
                m = beta1 * m + (1 - beta1) * gradient
                
                # Update biased second raw moment estimate
                v = beta2 * v + (1 - beta2) * gradient**2
                
                # Compute bias-corrected first moment estimate
                m_hat = m / (1 - beta1**t)
                
                # Compute bias-corrected second raw moment estimate
                v_hat = v / (1 - beta2**t)
                
                # Update parameters
                weights -= self.lr * m_hat / (np.sqrt(v_hat) + epsilon)
        
        return weights

"""
Comparison:

Algorithm     | Pros                        | Cons
------------- | --------------------------- | ---------------------------
Vanilla GD    | Stable convergence          | Slow for large datasets
SGD           | Fast, online learning       | Noisy updates
Mini-batch GD | Good balance                | Requires tuning batch size
Momentum      | Faster convergence          | Can overshoot
RMSprop       | Adaptive per-parameter LR   | Can be unstable
Adam          | Fast, adaptive, robust      | Can have generalization issues

Recommendations:
- Default choice: Adam with learning_rate=0.001
- For CNNs: SGD with momentum (better generalization)
- For RNNs: Adam or RMSprop
- For sparse data: Adagrad or Adam
```

---

## Data Science Case Studies

### 8. A/B Testing Design

**Question**: Design an A/B test to evaluate a new feature.

**Answer**:

```python
import numpy as np
from scipy import stats
import pandas as pd

class ABTest:
    """
    Complete A/B testing framework
    """
    
    def __init__(self, alpha=0.05, power=0.8):
        self.alpha = alpha  # Significance level
        self.power = power  # Statistical power
        self.results = None
    
    def calculate_sample_size(self, baseline_rate, mde, ratio=1):
        """
        Calculate required sample size
        
        Args:
            baseline_rate: Current conversion rate
            mde: Minimum Detectable Effect (e.g., 0.02 for 2% absolute increase)
            ratio: Ratio of treatment to control (default 1:1)
        """
        # Effect size (Cohen's h)
        p1 = baseline_rate
        p2 = baseline_rate + mde
        
        effect_size = 2 * (np.arcsin(np.sqrt(p2)) - np.arcsin(np.sqrt(p1)))
        
        # Z-scores
        z_alpha = stats.norm.ppf(1 - self.alpha / 2)
        z_beta = stats.norm.ppf(self.power)
        
        # Sample size per group
        n = ((z_alpha + z_beta)**2 * (p1 * (1 - p1) + p2 * (1 - p2))) / (mde**2)
        
        return int(np.ceil(n))
    
    def assign_variant(self, user_id, salt='experiment_1'):
        """
        Randomly assign user to variant
        Hash-based assignment ensures consistency
        """
        import hashlib
        
        hash_value = int(hashlib.md5(
            f"{user_id}{salt}".encode()
        ).hexdigest(), 16)
        
        return 'treatment' if hash_value % 2 == 0 else 'control'
    
    def analyze_results(self, control_conversions, control_total,
                       treatment_conversions, treatment_total):
        """
        Analyze A/B test results
        """
        # Conversion rates
        p_control = control_conversions / control_total
        p_treatment = treatment_conversions / treatment_total
        
        # Pooled probability
        p_pool = (control_conversions + treatment_conversions) / \
                 (control_total + treatment_total)
        
        # Standard error
        se = np.sqrt(p_pool * (1 - p_pool) * \
                    (1/control_total + 1/treatment_total))
        
        # Z-score
        z_score = (p_treatment - p_control) / se
        
        # P-value (two-tailed)
        p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
        
        # Confidence interval
        diff = p_treatment - p_control
        ci_margin = 1.96 * se
        ci_lower = diff - ci_margin
        ci_upper = diff + ci_margin
        
        # Relative uplift
        relative_uplift = (p_treatment - p_control) / p_control * 100
        
        self.results = {
            'control_rate': p_control,
            'treatment_rate': p_treatment,
            'absolute_diff': diff,
            'relative_uplift': relative_uplift,
            'p_value': p_value,
            'is_significant': p_value < self.alpha,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'z_score': z_score
        }
        
        return self.results
    
    def sequential_testing(self, data, max_samples=10000):
        """
        Sequential testing (early stopping)
        Using Sequential Probability Ratio Test (SPRT)
        """
        # Implement SPRT
        pass
    
    def multiple_testing_correction(self, p_values):
        """
        Bonferroni correction for multiple comparisons
        """
        adjusted_alpha = self.alpha / len(p_values)
        return [p < adjusted_alpha for p in p_values]

# Example usage
test = ABTest(alpha=0.05, power=0.8)

# Calculate sample size
sample_size = test.calculate_sample_size(
    baseline_rate=0.10,  # 10% conversion
    mde=0.02             # Want to detect 2% absolute increase
)
print(f"Required sample size per group: {sample_size}")

# Simulate experiment
np.random.seed(42)
control_conversions = 1050
control_total = 10000
treatment_conversions = 1250
treatment_total = 10000

results = test.analyze_results(
    control_conversions, control_total,
    treatment_conversions, treatment_total
)

print(f"""
A/B Test Results:
-----------------
Control Rate: {results['control_rate']:.2%}
Treatment Rate: {results['treatment_rate']:.2%}
Absolute Difference: {results['absolute_diff']:.2%}
Relative Uplift: {results['relative_uplift']:.2f}%
P-value: {results['p_value']:.4f}
Significant: {results['is_significant']}
95% CI: [{results['ci_lower']:.2%}, {results['ci_upper']:.2%}]
""")

"""
Key Considerations for A/B Testing:

1. Sample Size:
   - Calculate before running test
   - Don't stop test early based on results (p-hacking)
   - Account for multiple testing

2. Randomization:
   - Use hash-based assignment for consistency
   - Check for balance across segments

3. Duration:
   - Run for full weeks to account for day-of-week effects
   - Account for seasonality

4. Metrics:
   - Primary metric: One pre-defined metric
   - Secondary metrics: Monitor for unintended consequences
   - Guardrail metrics: Ensure no harm

5. Common Pitfalls:
   - Selection bias
   - Simpson's paradox
   - Novelty effect
   - Carryover effects

6. Advanced Techniques:
   - CUPED (Controlled-experiment Using Pre-Experiment Data)
   - Stratification
   - Multi-armed bandits
```

This comprehensive guide covers system design, ML theory, and practical implementation details!
