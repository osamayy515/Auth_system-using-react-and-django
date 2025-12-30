# Senior Python (AI/ML) Developer - Interview Questions & Answers

## Table of Contents
1. [Python Development & Best Practices](#1-python-development--best-practices)
2. [AI/ML Fundamentals & Frameworks](#2-aiml-fundamentals--frameworks)
3. [Backend Development (Flask, FastAPI, Django)](#3-backend-development-flask-fastapi-django)
4. [Cloud Platforms (AWS & GCP)](#4-cloud-platforms-aws--gcp)
5. [MLOps & Model Deployment](#5-mlops--model-deployment)
6. [APIs & Integration](#6-apis--integration)
7. [DevOps & Infrastructure](#7-devops--infrastructure)
8. [Frontend Development (React.js & TypeScript)](#8-frontend-development-reactjs--typescript)
9. [System Design & Architecture](#9-system-design--architecture)
10. [Leadership & Collaboration](#10-leadership--collaboration)

---

## 1. Python Development & Best Practices

### Q1.1: How do you ensure code quality and maintainability in large Python projects?

**Answer:**
To ensure code quality and maintainability, I follow these practices:

**Code Organization:**
- Use modular design with clear separation of concerns
- Follow PEP 8 style guidelines consistently
- Implement proper package structure with `__init__.py` files
- Use meaningful naming conventions for variables, functions, and classes

**Quality Assurance:**
- Write comprehensive unit tests using `pytest` or `unittest`
- Maintain test coverage above 80% for critical paths
- Use type hints (Python 3.5+) and validate with `mypy`
- Implement linting tools like `pylint`, `flake8`, and `black` for code formatting
- Set up pre-commit hooks for automated checks

**Documentation:**
- Write clear docstrings following Google or NumPy style
- Maintain updated README files and API documentation
- Use tools like Sphinx for generating documentation

**Code Review Process:**
- Implement pull request reviews with at least one approver
- Use automated CI/CD pipelines for testing before merge
- Follow SOLID principles and design patterns where appropriate

**Example of well-structured Python code:**
```python
from typing import List, Optional, Dict
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class ModelConfig:
    """Configuration for ML model.
    
    Attributes:
        model_path: Path to the trained model file
        threshold: Confidence threshold for predictions
        batch_size: Batch size for inference
    """
    model_path: str
    threshold: float = 0.5
    batch_size: int = 32
    
    def validate(self) -> bool:
        """Validate configuration parameters."""
        if not 0 <= self.threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        return True

class ModelPredictor:
    """Handles model predictions with proper error handling."""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.config.validate()
        self.model = self._load_model()
    
    def _load_model(self):
        """Load model with error handling."""
        try:
            # Model loading logic
            logger.info(f"Model loaded from {self.config.model_path}")
            return model
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def predict(self, data: List[Dict]) -> List[float]:
        """Make predictions on input data.
        
        Args:
            data: List of input samples
            
        Returns:
            List of prediction scores
            
        Raises:
            ValueError: If input data is invalid
        """
        if not data:
            raise ValueError("Input data cannot be empty")
        
        # Prediction logic
        predictions = []
        for batch in self._create_batches(data):
            batch_predictions = self.model.predict(batch)
            predictions.extend(batch_predictions)
        
        return predictions
    
    def _create_batches(self, data: List, batch_size: Optional[int] = None):
        """Create batches from input data."""
        batch_size = batch_size or self.config.batch_size
        for i in range(0, len(data), batch_size):
            yield data[i:i + batch_size]
```

---

### Q1.2: Explain the difference between `@staticmethod`, `@classmethod`, and instance methods. When would you use each?

**Answer:**

**Instance Methods:**
- Take `self` as the first parameter
- Can access and modify instance state
- Can access class state via `self.__class__`
- Most common method type

**Class Methods (@classmethod):**
- Take `cls` as the first parameter
- Cannot access instance state
- Can access and modify class state
- Useful for factory methods and alternative constructors

**Static Methods (@staticmethod):**
- Don't take `self` or `cls` parameters
- Cannot access instance or class state
- Behave like regular functions but belong to class namespace
- Useful for utility functions related to the class

**Practical Example:**
```python
from datetime import datetime
from typing import Optional

class User:
    """User class demonstrating different method types."""
    
    total_users = 0  # Class variable
    
    def __init__(self, username: str, email: str, created_at: Optional[datetime] = None):
        self.username = username
        self.email = email
        self.created_at = created_at or datetime.now()
        User.total_users += 1
    
    # Instance method - operates on instance data
    def get_user_info(self) -> dict:
        """Returns user information."""
        return {
            'username': self.username,
            'email': self.email,
            'created_at': self.created_at.isoformat()
        }
    
    def update_email(self, new_email: str) -> None:
        """Updates user email after validation."""
        if self.validate_email(new_email):
            self.email = new_email
    
    # Class method - alternative constructor
    @classmethod
    def from_dict(cls, data: dict) -> 'User':
        """Create User instance from dictionary."""
        return cls(
            username=data['username'],
            email=data['email'],
            created_at=datetime.fromisoformat(data.get('created_at', datetime.now().isoformat()))
        )
    
    @classmethod
    def get_total_users(cls) -> int:
        """Returns total number of users created."""
        return cls.total_users
    
    # Static method - utility function
    @staticmethod
    def validate_email(email: str) -> bool:
        """Validates email format."""
        import re
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return bool(re.match(pattern, email))
    
    @staticmethod
    def hash_password(password: str) -> str:
        """Hashes password - doesn't need instance or class data."""
        import hashlib
        return hashlib.sha256(password.encode()).hexdigest()

# Usage examples
user1 = User("john_doe", "john@example.com")
print(user1.get_user_info())  # Instance method

# Class method - alternative constructor
user_data = {'username': 'jane_doe', 'email': 'jane@example.com'}
user2 = User.from_dict(user_data)

# Class method - accessing class state
print(User.get_total_users())  # Returns 2

# Static method - no instance needed
is_valid = User.validate_email("test@example.com")  # Returns True
hashed = User.hash_password("mypassword")
```

**When to use each:**
- **Instance methods**: When you need to access or modify object-specific data
- **Class methods**: For factory patterns, alternative constructors, or when working with class-level state
- **Static methods**: For utility functions that logically belong to the class but don't need access to class or instance data

---

### Q1.3: Explain Python's GIL (Global Interpreter Lock) and how it affects concurrent programming. How would you handle CPU-intensive tasks in Python?

**Answer:**

**What is the GIL?**
The Global Interpreter Lock (GIL) is a mutex that protects access to Python objects, preventing multiple native threads from executing Python bytecode simultaneously. This means that even on multi-core systems, only one thread can execute Python code at a time.

**Impact on Concurrent Programming:**
- **I/O-bound tasks**: GIL is not a problem because threads release the GIL during I/O operations
- **CPU-bound tasks**: GIL becomes a bottleneck as threads compete for the lock, preventing true parallelism

**Solutions for CPU-Intensive Tasks:**

**1. Multiprocessing (Best for CPU-bound tasks):**
```python
from multiprocessing import Pool, cpu_count
import numpy as np
from typing import List

def process_chunk(data_chunk: np.ndarray) -> np.ndarray:
    """CPU-intensive processing on a data chunk."""
    # Simulate heavy computation
    result = np.sum(data_chunk ** 2) + np.mean(data_chunk)
    return result

def parallel_processing(data: np.ndarray, num_workers: int = None) -> List[float]:
    """Process data in parallel using multiprocessing.
    
    Args:
        data: Input data array
        num_workers: Number of worker processes (defaults to CPU count)
    
    Returns:
        List of processed results
    """
    num_workers = num_workers or cpu_count()
    
    # Split data into chunks
    chunk_size = len(data) // num_workers
    chunks = [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]
    
    # Process chunks in parallel
    with Pool(processes=num_workers) as pool:
        results = pool.map(process_chunk, chunks)
    
    return results

# Usage
if __name__ == '__main__':
    data = np.random.rand(1000000)
    results = parallel_processing(data)
    print(f"Processed {len(results)} chunks")
```

**2. Concurrent.futures (Higher-level abstraction):**
```python
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Callable, List, Any
import time

def cpu_intensive_task(n: int) -> int:
    """Simulate CPU-intensive work."""
    result = sum(i * i for i in range(n))
    return result

def io_intensive_task(url: str) -> str:
    """Simulate I/O-intensive work."""
    time.sleep(2)  # Simulate network call
    return f"Data from {url}"

class ParallelExecutor:
    """Handles parallel execution of tasks."""
    
    @staticmethod
    def run_cpu_tasks(tasks: List[int], max_workers: int = None) -> List[int]:
        """Execute CPU-bound tasks using process pool."""
        max_workers = max_workers or cpu_count()
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(cpu_intensive_task, task): task 
                      for task in tasks}
            
            results = []
            for future in as_completed(futures):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    print(f"Task generated an exception: {e}")
        
        return results
    
    @staticmethod
    def run_io_tasks(urls: List[str], max_workers: int = 10) -> List[str]:
        """Execute I/O-bound tasks using thread pool."""
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(io_intensive_task, urls))
        return results

# Usage
if __name__ == '__main__':
    # CPU-bound: Use ProcessPoolExecutor
    cpu_tasks = [1000000, 2000000, 3000000, 4000000]
    cpu_results = ParallelExecutor.run_cpu_tasks(cpu_tasks)
    
    # I/O-bound: Use ThreadPoolExecutor
    urls = [f"https://api.example.com/data/{i}" for i in range(10)]
    io_results = ParallelExecutor.run_io_tasks(urls)
```

**3. Async/Await (Best for I/O-bound tasks):**
```python
import asyncio
import aiohttp
from typing import List, Dict

async def fetch_data(session: aiohttp.ClientSession, url: str) -> Dict:
    """Asynchronously fetch data from URL."""
    async with session.get(url) as response:
        return await response.json()

async def process_multiple_urls(urls: List[str]) -> List[Dict]:
    """Process multiple URLs concurrently."""
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_data(session, url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    return results

# Usage
# asyncio.run(process_multiple_urls(urls))
```

**4. Using Cython or PyPy:**
For critical performance sections, compile to C using Cython or use PyPy (which doesn't have GIL in some implementations).

**Best Practices:**
- Use **multiprocessing** for CPU-intensive tasks (ML training, data processing)
- Use **threading** or **asyncio** for I/O-intensive tasks (API calls, database queries)
- Consider **Celery** for distributed task processing
- Profile code first to identify bottlenecks
- Use **numpy** and **pandas** which release the GIL for computations

---

## 2. AI/ML Fundamentals & Frameworks

### Q2.1: Explain the bias-variance tradeoff and how you would address overfitting in production ML models.

**Answer:**

**Bias-Variance Tradeoff:**

**Bias:**
- Error from incorrect assumptions in the learning algorithm
- High bias → underfitting (model too simple)
- Model fails to capture underlying patterns

**Variance:**
- Error from sensitivity to small fluctuations in training data
- High variance → overfitting (model too complex)
- Model memorizes training data, performs poorly on new data

**Total Error = Bias² + Variance + Irreducible Error**

**Identifying and Addressing Overfitting:**

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List

class ModelValidator:
    """Comprehensive model validation to detect and address overfitting."""
    
    def __init__(self, model, X: np.ndarray, y: np.ndarray):
        self.model = model
        self.X = X
        self.y = y
        self.X_train, self.X_test, self.y_train, self.y_test = None, None, None, None
    
    def split_data(self, test_size: float = 0.2, random_state: int = 42) -> None:
        """Split data into train and test sets."""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
    
    def detect_overfitting(self) -> Dict[str, float]:
        """Detect overfitting by comparing train and test performance."""
        self.model.fit(self.X_train, self.y_train)
        
        train_score = accuracy_score(self.y_train, self.model.predict(self.X_train))
        test_score = accuracy_score(self.y_test, self.model.predict(self.X_test))
        
        gap = train_score - test_score
        
        result = {
            'train_score': train_score,
            'test_score': test_score,
            'gap': gap,
            'is_overfitting': gap > 0.1  # More than 10% gap indicates overfitting
        }
        
        return result
    
    def cross_validation_analysis(self, cv: int = 5) -> Dict[str, float]:
        """Perform cross-validation to assess model stability."""
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, 
                                    cv=cv, scoring='accuracy')
        
        return {
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_scores': cv_scores.tolist()
        }
    
    def plot_learning_curves(self, train_sizes: np.ndarray = None) -> None:
        """Plot learning curves to visualize bias-variance tradeoff."""
        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 10)
        
        train_sizes, train_scores, test_scores = learning_curve(
            self.model, self.X_train, self.y_train, 
            train_sizes=train_sizes, cv=5, n_jobs=-1
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, label='Training score', color='blue')
        plt.fill_between(train_sizes, train_mean - train_std, 
                        train_mean + train_std, alpha=0.1, color='blue')
        plt.plot(train_sizes, test_mean, label='Cross-validation score', color='red')
        plt.fill_between(train_sizes, test_mean - test_std, 
                        test_mean + test_std, alpha=0.1, color='red')
        
        plt.xlabel('Training Set Size')
        plt.ylabel('Accuracy Score')
        plt.title('Learning Curves')
        plt.legend(loc='best')
        plt.grid(True)
        plt.tight_layout()

class OverfittingSolutions:
    """Techniques to address overfitting in production."""
    
    @staticmethod
    def regularization_example():
        """Example using L1/L2 regularization."""
        from sklearn.linear_model import LogisticRegression
        
        # L2 regularization (Ridge)
        model_l2 = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)
        
        # L1 regularization (Lasso) - feature selection
        model_l1 = LogisticRegression(penalty='l1', C=1.0, solver='liblinear', 
                                     max_iter=1000)
        
        # Elastic Net (combination of L1 and L2)
        model_elastic = LogisticRegression(penalty='elasticnet', C=1.0, 
                                          solver='saga', l1_ratio=0.5, max_iter=1000)
        
        return model_l2, model_l1, model_elastic
    
    @staticmethod
    def ensemble_methods():
        """Use ensemble methods to reduce overfitting."""
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
        
        # Random Forest with proper hyperparameters
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,  # Limit depth to prevent overfitting
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt',
            random_state=42
        )
        
        # Gradient Boosting with regularization
        gb = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,  # Lower learning rate
            max_depth=3,
            min_samples_split=10,
            subsample=0.8,  # Use subset of data
            random_state=42
        )
        
        return rf, gb
    
    @staticmethod
    def early_stopping_example():
        """Early stopping for neural networks and boosting."""
        from sklearn.neural_network import MLPClassifier
        
        mlp = MLPClassifier(
            hidden_layer_sizes=(100, 50),
            early_stopping=True,  # Enable early stopping
            validation_fraction=0.1,  # Use 10% for validation
            n_iter_no_change=10,  # Stop if no improvement for 10 iterations
            max_iter=1000,
            random_state=42
        )
        
        return mlp
    
    @staticmethod
    def dropout_and_data_augmentation():
        """Deep learning specific techniques."""
        import tensorflow as tf
        from tensorflow.keras import layers, models, regularizers
        
        model = models.Sequential([
            layers.Dense(128, activation='relu', 
                        kernel_regularizer=regularizers.l2(0.01)),
            layers.Dropout(0.5),  # Dropout for regularization
            layers.Dense(64, activation='relu',
                        kernel_regularizer=regularizers.l2(0.01)),
            layers.Dropout(0.3),
            layers.Dense(10, activation='softmax')
        ])
        
        # Use data augmentation for image data
        data_augmentation = tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ])
        
        return model, data_augmentation

# Practical usage
def comprehensive_overfitting_solution(X, y):
    """Complete pipeline to address overfitting."""
    
    # 1. Data validation
    validator = ModelValidator(RandomForestClassifier(), X, y)
    validator.split_data()
    
    # 2. Detect overfitting
    results = validator.detect_overfitting()
    print(f"Overfitting detected: {results['is_overfitting']}")
    print(f"Train score: {results['train_score']:.3f}")
    print(f"Test score: {results['test_score']:.3f}")
    print(f"Gap: {results['gap']:.3f}")
    
    # 3. Cross-validation analysis
    cv_results = validator.cross_validation_analysis()
    print(f"CV Mean: {cv_results['cv_mean']:.3f} (+/- {cv_results['cv_std']:.3f})")
    
    # 4. Apply solutions
    solutions = OverfittingSolutions()
    
    # 5. Monitor in production
    return validator, results, cv_results
```

**Production Best Practices:**
1. **Regular monitoring**: Track train vs. validation metrics
2. **Cross-validation**: Use k-fold CV during training
3. **Regularization**: Apply L1/L2/Dropout based on model type
4. **Feature engineering**: Remove irrelevant features
5. **More data**: Collect more training data when possible
6. **Ensemble methods**: Combine multiple models
7. **Early stopping**: Stop training when validation performance plateaus
8. **Hyperparameter tuning**: Use grid/random search with validation set

---

### Q2.2: Compare TensorFlow, PyTorch, and Scikit-learn. When would you use each, and can you provide examples of production-ready implementations?

**Answer:**

**Comparison:**

| Aspect | Scikit-learn | TensorFlow | PyTorch |
|--------|-------------|------------|---------|
| **Use Case** | Traditional ML | Production DL | Research & Production DL |
| **Learning Curve** | Easy | Moderate | Moderate |
| **Flexibility** | Low | High | Very High |
| **Debugging** | Easy | Harder | Easier (Pythonic) |
| **Deployment** | Easy | Very Easy (TF Serving) | Moderate (TorchServe) |
| **Community** | Mature | Very Large | Growing Fast |
| **Best For** | Classical ML, prototyping | Production DL, mobile | Research, experimentation |

**1. Scikit-learn - Traditional ML Pipeline:**

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from typing import Tuple, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProductionMLPipeline:
    """Production-ready ML pipeline using Scikit-learn."""
    
    def __init__(self, model_path: str = 'model.joblib'):
        self.model_path = model_path
        self.pipeline = None
        self.feature_names = None
        
    def build_pipeline(self, numeric_features: list, categorical_features: list) -> Pipeline:
        """Build preprocessing and model pipeline.
        
        Args:
            numeric_features: List of numeric feature names
            categorical_features: List of categorical feature names
        
        Returns:
            Complete sklearn Pipeline
        """
        # Preprocessing
        numeric_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        # Complete pipeline
        self.pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            ))
        ])
        
        return self.pipeline
    
    def hyperparameter_tuning(self, X_train: pd.DataFrame, y_train: np.ndarray) -> Dict:
        """Perform hyperparameter tuning with cross-validation."""
        param_grid = {
            'classifier__n_estimators': [50, 100, 200],
            'classifier__max_depth': [5, 10, 15],
            'classifier__min_samples_split': [2, 5, 10]
        }
        
        grid_search = GridSearchCV(
            self.pipeline,
            param_grid,
            cv=5,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=1
        )
        
        logger.info("Starting hyperparameter tuning...")
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
        
        self.pipeline = grid_search.best_estimator_
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
    
    def train(self, X_train: pd.DataFrame, y_train: np.ndarray) -> None:
        """Train the model."""
        logger.info("Training model...")
        self.pipeline.fit(X_train, y_train)
        logger.info("Training completed")
    
    def evaluate(self, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict:
        """Evaluate model performance."""
        y_pred = self.pipeline.predict(X_test)
        
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        
        logger.info(f"Test Accuracy: {report['accuracy']:.4f}")
        
        return {
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': y_pred
        }
    
    def save_model(self) -> None:
        """Save trained model to disk."""
        joblib.dump(self.pipeline, self.model_path)
        logger.info(f"Model saved to {self.model_path}")
    
    def load_model(self) -> None:
        """Load trained model from disk."""
        self.pipeline = joblib.load(self.model_path)
        logger.info(f"Model loaded from {self.model_path}")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data."""
        if self.pipeline is None:
            raise ValueError("Model not trained or loaded")
        return self.pipeline.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities."""
        if self.pipeline is None:
            raise ValueError("Model not trained or loaded")
        return self.pipeline.predict_proba(X)

# Usage example
if __name__ == '__main__':
    # Load data
    # df = pd.read_csv('data.csv')
    # X = df.drop('target', axis=1)
    # y = df['target']
    
    # Split data
    # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    # Initialize and train
    pipeline = ProductionMLPipeline('fraud_detection_model.joblib')
    # numeric_features = ['amount', 'age', 'balance']
    # categorical_features = ['country', 'merchant_category']
    
    # pipeline.build_pipeline(numeric_features, categorical_features)
    # pipeline.hyperparameter_tuning(X_train, y_train)
    # results = pipeline.evaluate(X_test, y_test)
    # pipeline.save_model()
```

**2. TensorFlow - Production Deep Learning:**

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import numpy as np
from typing import Tuple, List, Dict, Optional
import logging
import os
from datetime import datetime

logger = logging.getLogger(__name__)

class TensorFlowProductionModel:
    """Production-ready TensorFlow model with best practices."""
    
    def __init__(self, model_dir: str = 'tf_models'):
        self.model_dir = model_dir
        self.model: Optional[keras.Model] = None
        self.history = None
        os.makedirs(model_dir, exist_ok=True)
    
    def build_model(self, input_shape: Tuple, num_classes: int) -> keras.Model:
        """Build a CNN model for image classification."""
        model = models.Sequential([
            # Input layer
            layers.Input(shape=input_shape),
            
            # Data augmentation (applied during training only)
            layers.RandomFlip('horizontal'),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            
            # Normalization
            layers.Rescaling(1./255),
            
            # Convolutional blocks
            layers.Conv2D(32, 3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            
            layers.Conv2D(64, 3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            
            layers.Conv2D(128, 3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),
            layers.Dropout(0.4),
            
            # Dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=5)]
        )
        
        self.model = model
        return model
    
    def get_callbacks(self) -> List[callbacks.Callback]:
        """Get training callbacks for production."""
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_dir = os.path.join(self.model_dir, 'logs', timestamp)
        checkpoint_path = os.path.join(self.model_dir, 'checkpoints', 
                                      f'model_{timestamp}.h5')
        
        return [
            # TensorBoard for monitoring
            callbacks.TensorBoard(
                log_dir=log_dir,
                histogram_freq=1,
                write_graph=True
            ),
            
            # Model checkpointing
            callbacks.ModelCheckpoint(
                filepath=checkpoint_path,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            
            # Early stopping
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Learning rate reduction
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            
            # CSV logger
            callbacks.CSVLogger(
                os.path.join(log_dir, 'training.log')
            )
        ]
    
    def train(self, train_dataset: tf.data.Dataset, 
              val_dataset: tf.data.Dataset,
              epochs: int = 50) -> keras.callbacks.History:
        """Train the model with production callbacks."""
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        logger.info("Starting training...")
        
        self.history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=self.get_callbacks(),
            verbose=1
        )
        
        logger.info("Training completed")
        return self.history
    
    def evaluate(self, test_dataset: tf.data.Dataset) -> Dict[str, float]:
        """Evaluate model on test set."""
        results = self.model.evaluate(test_dataset, verbose=1)
        metrics = dict(zip(self.model.metrics_names, results))
        
        logger.info(f"Test metrics: {metrics}")
        return metrics
    
    def save_for_serving(self, version: int = 1) -> str:
        """Save model in TensorFlow Serving format."""
        export_path = os.path.join(self.model_dir, 'serving', str(version))
        tf.saved_model.save(self.model, export_path)
        logger.info(f"Model exported to {export_path}")
        return export_path
    
    def convert_to_tflite(self, quantize: bool = True) -> str:
        """Convert model to TensorFlow Lite for mobile deployment."""
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        
        if quantize:
            # Quantization for smaller model size
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        tflite_model = converter.convert()
        
        # Save model
        tflite_path = os.path.join(self.model_dir, 'model.tflite')
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        logger.info(f"TFLite model saved to {tflite_path}")
        return tflite_path
    
    def predict(self, data: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(data)

# Data pipeline for efficient training
def create_tf_dataset(X: np.ndarray, y: np.ndarray, 
                     batch_size: int = 32, 
                     shuffle: bool = True) -> tf.data.Dataset:
    """Create optimized TensorFlow dataset."""
    dataset = tf.data.Dataset.from_tensor_slices((X, y))
    
    if shuffle:
        dataset = dataset.shuffle(buffer_size=10000)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset
```

**3. PyTorch - Research and Production:**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from typing import Tuple, Dict, Optional
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)

class CustomDataset(Dataset):
    """Custom PyTorch Dataset."""
    
    def __init__(self, X: np.ndarray, y: np.ndarray, transform=None):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.X[idx]
        label = self.y[idx]
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample, label

class ResidualBlock(nn.Module):
    """Residual block for deep networks."""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super(ResidualBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ProductionPyTorchModel(nn.Module):
    """Production-ready PyTorch model."""
    
    def __init__(self, num_classes: int = 10):
        super(ProductionPyTorchModel, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        
        # Residual blocks
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        
        # Classification head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.5)
    
    def _make_layer(self, in_channels: int, out_channels: int, 
                   num_blocks: int, stride: int) -> nn.Sequential:
        """Create a layer with multiple residual blocks."""
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.dropout(out)
        out = self.fc(out)
        return out

class PyTorchTrainer:
    """Production trainer for PyTorch models."""
    
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', 
                                          factor=0.5, patience=5)
        self.history = {'train_loss': [], 'train_acc': [], 
                       'val_loss': [], 'val_acc': []}
    
    def train_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(dataloader, desc='Training')
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({'loss': loss.item(), 'acc': 100. * correct / total})
        
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """Validate the model."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in dataloader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              epochs: int = 50, early_stopping_patience: int = 10) -> Dict:
        """Full training loop with early stopping."""
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            logger.info(f"Epoch {epoch+1}/{epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            
            # Validate
            val_loss, val_acc = self.validate(val_loader)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.save_checkpoint('best_model.pth')
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping triggered at epoch {epoch+1}")
                    break
        
        return self.history
    
    def save_checkpoint(self, filepath: str) -> None:
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history
        }, filepath)
        logger.info(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint['history']
        logger.info(f"Checkpoint loaded from {filepath}")
    
    def export_to_onnx(self, filepath: str, input_shape: Tuple) -> None:
        """Export model to ONNX format for production."""
        self.model.eval()
        dummy_input = torch.randn(1, *input_shape).to(self.device)
        
        torch.onnx.export(
            self.model,
            dummy_input,
            filepath,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'},
                         'output': {0: 'batch_size'}}
        )
        logger.info(f"Model exported to ONNX format: {filepath}")
```

**When to use each:**

- **Scikit-learn**: Tabular data, traditional ML algorithms, quick prototyping, production-ready pipelines for non-DL tasks
- **TensorFlow**: Production deployment (TF Serving), mobile/edge devices (TFLite), large-scale training, when ecosystem tools are important
- **PyTorch**: Research, experimentation, custom architectures, when debugging and flexibility are priorities, increasingly for production with TorchServe

---

### Q2.3: How would you handle imbalanced datasets in production ML systems?

**Answer:**

Imbalanced datasets are common in real-world applications (fraud detection, medical diagnosis, anomaly detection). Here's a comprehensive approach:

**1. Understanding the Impact:**
```python
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics import (classification_report, confusion_matrix, 
                            roc_auc_score, precision_recall_curve, f1_score)
import matplotlib.pyplot as plt

class ImbalanceAnalyzer:
    """Analyze and visualize class imbalance."""
    
    def __init__(self, y: np.ndarray):
        self.y = y
        self.class_distribution = Counter(y)
    
    def analyze_imbalance(self) -> Dict[str, any]:
        """Analyze the degree of imbalance."""
        total = len(self.y)
        class_counts = dict(self.class_distribution)
        class_percentages = {k: (v/total)*100 for k, v in class_counts.items()}
        
        # Calculate imbalance ratio
        majority_class = max(class_counts.values())
        minority_class = min(class_counts.values())
        imbalance_ratio = majority_class / minority_class
        
        result = {
            'total_samples': total,
            'class_counts': class_counts,
            'class_percentages': class_percentages,
            'imbalance_ratio': imbalance_ratio,
            'is_severely_imbalanced': imbalance_ratio > 10
        }
        
        print(f"Total samples: {total}")
        print(f"Class distribution: {class_counts}")
        print(f"Class percentages: {class_percentages}")
        print(f"Imbalance ratio: {imbalance_ratio:.2f}:1")
        
        return result
```

**2. Resampling Techniques:**

```python
from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler, TomekLinks, NearMiss
from imblearn.combine import SMOTETomek, SMOTEENN
from sklearn.model_selection import train_test_split

class ResamplingStrategies:
    """Various resampling techniques for imbalanced data."""
    
    @staticmethod
    def random_oversampling(X: np.ndarray, y: np.ndarray) -> Tuple:
        """Random oversampling of minority class."""
        ros = RandomOverSampler(random_state=42)
        X_resampled, y_resampled = ros.fit_resample(X, y)
        print(f"After oversampling: {Counter(y_resampled)}")
        return X_resampled, y_resampled
    
    @staticmethod
    def smote_oversampling(X: np.ndarray, y: np.ndarray) -> Tuple:
        """SMOTE - Synthetic Minority Over-sampling Technique."""
        smote = SMOTE(random_state=42, k_neighbors=5)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        print(f"After SMOTE: {Counter(y_resampled)}")
        return X_resampled, y_resampled
    
    @staticmethod
    def adasyn_oversampling(X: np.ndarray, y: np.ndarray) -> Tuple:
        """ADASYN - Adaptive Synthetic Sampling."""
        adasyn = ADASYN(random_state=42)
        X_resampled, y_resampled = adasyn.fit_resample(X, y)
        print(f"After ADASYN: {Counter(y_resampled)}")
        return X_resampled, y_resampled
    
    @staticmethod
    def combined_sampling(X: np.ndarray, y: np.ndarray) -> Tuple:
        """Combination of over and under-sampling."""
        smote_tomek = SMOTETomek(random_state=42)
        X_resampled, y_resampled = smote_tomek.fit_resample(X, y)
        print(f"After SMOTE+Tomek: {Counter(y_resampled)}")
        return X_resampled, y_resampled
```

**3. Algorithm-Level Approaches:**

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_class_weight

class ImbalancedLearning:
    """Algorithm-level techniques for imbalanced data."""
    
    @staticmethod
    def class_weight_approach(X_train, y_train, X_test, y_test):
        """Use class weights to penalize misclassification of minority class."""
        
        # Calculate class weights
        classes = np.unique(y_train)
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
        class_weight_dict = dict(zip(classes, class_weights))
        
        print(f"Class weights: {class_weight_dict}")
        
        # Random Forest with class weights
        rf = RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',  # or class_weight_dict
            random_state=42
        )
        rf.fit(X_train, y_train)
        
        # Logistic Regression with class weights
        lr = LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=42
        )
        lr.fit(X_train, y_train)
        
        # XGBoost with scale_pos_weight
        minority_count = np.sum(y_train == 1)
        majority_count = np.sum(y_train == 0)
        scale_pos_weight = majority_count / minority_count
        
        xgb = XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            random_state=42
        )
        xgb.fit(X_train, y_train)
        
        return rf, lr, xgb
    
    @staticmethod
    def threshold_adjustment(model, X_test, y_test):
        """Adjust decision threshold for better recall/precision tradeoff."""
        
        # Get prediction probabilities
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate precision-recall curve
        from sklearn.metrics import precision_recall_curve
        precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
        
        # Find optimal threshold (maximize F1)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx]
        
        print(f"Optimal threshold: {optimal_threshold:.3f}")
        print(f"F1 score at optimal threshold: {f1_scores[optimal_idx]:.3f}")
        
        # Make predictions with optimal threshold
        y_pred_adjusted = (y_proba >= optimal_threshold).astype(int)
        
        return y_pred_adjusted, optimal_threshold
```

**4. Ensemble Methods:**

```python
from sklearn.ensemble import BalancedRandomForestClassifier, BalancedBaggingClassifier
from imblearn.ensemble import RUSBoostClassifier, EasyEnsembleClassifier

class EnsembleForImbalance:
    """Ensemble methods specifically designed for imbalanced data."""
    
    @staticmethod
    def balanced_random_forest(X_train, y_train):
        """Balanced Random Forest."""
        brf = BalancedRandomForestClassifier(
            n_estimators=100,
            sampling_strategy='auto',
            replacement=True,
            random_state=42
        )
        brf.fit(X_train, y_train)
        return brf
    
    @staticmethod
    def easy_ensemble(X_train, y_train):
        """Easy Ensemble - bag of balanced boosted learners."""
        eec = EasyEnsembleClassifier(
            n_estimators=10,
            random_state=42
        )
        eec.fit(X_train, y_train)
        return eec
    
    @staticmethod
    def rus_boost(X_train, y_train):
        """RUSBoost - Random Under-Sampling + Boosting."""
        rusboost = RUSBoostClassifier(
            n_estimators=100,
            random_state=42
        )
        rusboost.fit(X_train, y_train)
        return rusboost
```

**5. Custom Evaluation Metrics:**

```python
class ImbalancedMetrics:
    """Proper evaluation metrics for imbalanced datasets."""
    
    @staticmethod
    def comprehensive_evaluation(y_true, y_pred, y_proba=None):
        """Comprehensive evaluation for imbalanced data."""
        from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                    f1_score, roc_auc_score, average_precision_score,
                                    matthews_corrcoef, cohen_kappa_score)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1_score': f1_score(y_true, y_pred, average='weighted'),
            'matthews_corrcoef': matthews_corrcoef(y_true, y_pred),
            'cohen_kappa': cohen_kappa_score(y_true, y_pred)
        }
        
        if y_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
            metrics['pr_auc'] = average_precision_score(y_true, y_proba)
        
        # Print metrics
        print("\n=== Model Evaluation ===")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        print(f"\nConfusion Matrix:\n{cm}")
        
        # Per-class metrics
        print(f"\nPer-Class Report:")
        print(classification_report(y_true, y_pred))
        
        return metrics
```

**6. Production Pipeline:**

```python
class ProductionImbalancedPipeline:
    """Complete production pipeline for imbalanced data."""
    
    def __init__(self, strategy: str = 'smote'):
        self.strategy = strategy
        self.sampler = None
        self.model = None
        self.threshold = 0.5
        
    def setup_pipeline(self, X_train, y_train):
        """Setup complete pipeline."""
        
        # 1. Analyze imbalance
        analyzer = ImbalanceAnalyzer(y_train)
        analysis = analyzer.analyze_imbalance()
        
        # 2. Choose strategy based on analysis
        if analysis['imbalance_ratio'] > 20:
            print("Severe imbalance detected. Using combination of techniques.")
            self.sampler = SMOTETomek(random_state=42)
        elif analysis['imbalance_ratio'] > 5:
            print("Moderate imbalance. Using SMOTE.")
            self.sampler = SMOTE(random_state=42)
        else:
            print("Mild imbalance. Using class weights only.")
            self.sampler = None
        
        # 3. Apply resampling if needed
        if self.sampler:
            X_train_resampled, y_train_resampled = self.sampler.fit_resample(
                X_train, y_train
            )
        else:
            X_train_resampled, y_train_resampled = X_train, y_train
        
        # 4. Train model with class weights
        self.model = XGBClassifier(
            scale_pos_weight=analysis['imbalance_ratio'],
            eval_metric='aucpr',  # Use PR-AUC instead of accuracy
            random_state=42
        )
        self.model.fit(X_train_resampled, y_train_resampled)
        
        return self
    
    def predict_with_optimal_threshold(self, X, find_threshold=False, 
                                      X_val=None, y_val=None):
        """Predict with optimal threshold."""
        
        if find_threshold and X_val is not None and y_val is not None:
            # Find optimal threshold
            y_proba_val = self.model.predict_proba(X_val)[:, 1]
            _, self.threshold = ImbalancedLearning.threshold_adjustment(
                self.model, X_val, y_val
            )
        
        # Predict with threshold
        y_proba = self.model.predict_proba(X)[:, 1]
        y_pred = (y_proba >= self.threshold).astype(int)
        
        return y_pred, y_proba
    
    def evaluate(self, X_test, y_test):
        """Comprehensive evaluation."""
        y_pred, y_proba = self.predict_with_optimal_threshold(X_test)
        metrics = ImbalancedMetrics.comprehensive_evaluation(
            y_test, y_pred, y_proba[:, 1] if len(y_proba.shape) > 1 else y_proba
        )
        return metrics
```

**Best Practices for Production:**

1. **Monitor class distribution** in production data
2. **Use appropriate metrics** (F1, ROC-AUC, PR-AUC, not just accuracy)
3. **Adjust thresholds** based on business requirements (cost of false positives vs false negatives)
4. **Ensemble multiple strategies** for robust performance
5. **Regular retraining** with updated data
6. **A/B testing** different approaches
7. **Cost-sensitive learning** when costs of errors differ

---

## 3. Backend Development (Flask, FastAPI, Django)

### Q3.1: Compare Flask, FastAPI, and Django for building AI/ML APIs. Provide production-ready examples for each.

**Answer:**

**Comparison:**

| Aspect | Flask | FastAPI | Django |
|--------|-------|---------|--------|
| **Type** | Micro-framework | Modern async framework | Full-stack framework |
| **Performance** | Good | Excellent (async) | Good |
| **Learning Curve** | Easy | Moderate | Steep |
| **Built-in Features** | Minimal | API-focused | Batteries-included |
| **Async Support** | Limited | Native | Limited |
| **API Documentation** | Manual (Swagger) | Automatic (OpenAPI) | Manual (DRF) |
| **Type Validation** | Manual | Automatic (Pydantic) | Manual |
| **Best For** | Simple APIs, prototypes | Modern ML APIs | Full web apps with ML |

**1. Flask - Simple ML API:**

```python
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import joblib
import numpy as np
from functools import wraps
import logging
from datetime import datetime
import traceback

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Rate limiting
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load model at startup
MODEL_PATH = 'model.joblib'
try:
    model = joblib.load(MODEL_PATH)
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    model = None

# API key authentication decorator
def require_api_key(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        if not api_key or api_key != 'your-secret-api-key':
            return jsonify({'error': 'Invalid or missing API key'}), 401
        return f(*args, **kwargs)
    return decorated_function

# Error handler
@app.errorhandler(Exception)
def handle_exception(e):
    logger.error(f"Unhandled exception: {str(e)}\n{traceback.format_exc()}")
    return jsonify({
        'error': 'Internal server error',
        'message': str(e)
    }), 500

# Health check endpoint
@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint for monitoring."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'model_loaded': model is not None
    }), 200

# Model info endpoint
@app.route('/model/info', methods=['GET'])
@require_api_key
def model_info():
    """Get model information."""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 503
    
    return jsonify({
        'model_type': str(type(model).__name__),
        'features': getattr(model, 'n_features_in_', 'unknown'),
        'version': '1.0.0'
    }), 200

# Prediction endpoint
@app.route('/predict', methods=['POST'])
@require_api_key
@limiter.limit("10 per minute")
def predict():
    """Make predictions on input data.
    
    Expected JSON format:
    {
        "features": [[value1, value2, ...], ...]
    }
    """
    try:
        # Validate request
        if not request.json:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        if 'features' not in request.json:
            return jsonify({'error': 'Missing required field: features'}), 400
        
        # Extract features
        features = np.array(request.json['features'])
        
        # Validate dimensions
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        # Make prediction
        predictions = model.predict(features)
        probabilities = model.predict_proba(features) if hasattr(model, 'predict_proba') else None
        
        # Prepare response
        response = {
            'predictions': predictions.tolist(),
            'timestamp': datetime.utcnow().isoformat()
        }
        
        if probabilities is not None:
            response['probabilities'] = probabilities.tolist()
        
        logger.info(f"Prediction made for {len(features)} samples")
        return jsonify(response), 200
    
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': 'Prediction failed', 'details': str(e)}), 500

# Batch prediction endpoint
@app.route('/predict/batch', methods=['POST'])
@require_api_key
@limiter.limit("5 per minute")
def predict_batch():
    """Handle batch predictions (max 1000 samples)."""
    try:
        if not request.json or 'features' not in request.json:
            return jsonify({'error': 'Invalid request format'}), 400
        
        features = np.array(request.json['features'])
        
        # Limit batch size
        if len(features) > 1000:
            return jsonify({'error': 'Batch size exceeds maximum of 1000'}), 400
        
        predictions = model.predict(features)
        
        return jsonify({
            'predictions': predictions.tolist(),
            'count': len(predictions),
            'timestamp': datetime.utcnow().isoformat()
        }), 200
    
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({'error': str(e)}), 500

# Model reload endpoint (for production updates)
@app.route('/model/reload', methods=['POST'])
@require_api_key
def reload_model():
    """Reload model from disk."""
    global model
    try:
        model = joblib.load(MODEL_PATH)
        logger.info("Model reloaded successfully")
        return jsonify({'message': 'Model reloaded successfully'}), 200
    except Exception as e:
        logger.error(f"Model reload failed: {e}")
        return jsonify({'error': 'Model reload failed', 'details': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
```

**2. FastAPI - Modern Async ML API:**

```python
from fastapi import FastAPI, HTTPException, Depends, Security, status, BackgroundTasks
from fastapi.security.api_key import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
import numpy as np
import joblib
from datetime import datetime
import logging
import asyncio
from prometheus_client import Counter, Histogram, generate_latest
import time

# Initialize FastAPI app
app = FastAPI(
    title="ML Prediction API",
    description="Production-ready ML API with FastAPI",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prometheus metrics
prediction_counter = Counter('predictions_total', 'Total number of predictions')
prediction_duration = Histogram('prediction_duration_seconds', 'Prediction duration')

# API Key authentication
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

async def get_api_key(api_key: str = Security(api_key_header)):
    if api_key == "your-secret-api-key":
        return api_key
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API Key"
    )

# Pydantic models for request/response validation
class PredictionInput(BaseModel):
    """Input data model for predictions."""
    features: List[List[float]] = Field(..., description="Input features for prediction")
    return_probabilities: bool = Field(default=False, description="Whether to return class probabilities")
    
    @validator('features')
    def validate_features(cls, v):
        if len(v) == 0:
            raise ValueError('Features cannot be empty')
        if any(len(row) == 0 for row in v):
            raise ValueError('Feature rows cannot be empty')
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "features": [[1.0, 2.0, 3.0, 4.0]],
                "return_probabilities": True
            }
        }

class PredictionOutput(BaseModel):
    """Output data model for predictions."""
    predictions: List[float]
    probabilities: Optional[List[List[float]]] = None
    timestamp: str
    processing_time_ms: float

class ModelInfo(BaseModel):
    """Model information."""
    model_type: str
    version: str
    features_count: int
    status: str

class HealthCheck(BaseModel):
    """Health check response."""
    status: str
    timestamp: str
    model_loaded: bool
    uptime_seconds: float

# Global variables
model = None
model_load_time = None

@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    global model, model_load_time
    try:
        model = joblib.load('model.joblib')
        model_load_time = time.time()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        model = None

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Application shutting down")

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "ML Prediction API",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/health", response_model=HealthCheck, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    uptime = time.time() - model_load_time if model_load_time else 0
    return HealthCheck(
        status="healthy" if model is not None else "unhealthy",
        timestamp=datetime.utcnow().isoformat(),
        model_loaded=model is not None,
        uptime_seconds=uptime
    )

@app.get("/model/info", response_model=ModelInfo, tags=["Model"])
async def get_model_info(api_key: str = Depends(get_api_key)):
    """Get model information."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return ModelInfo(
        model_type=type(model).__name__,
        version="1.0.0",
        features_count=getattr(model, 'n_features_in_', 0),
        status="ready"
    )

@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
async def predict(
    input_data: PredictionInput,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(get_api_key)
):
    """Make predictions on input data."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start_time = time.time()
    
    try:
        # Convert to numpy array
        features = np.array(input_data.features)
        
        # Make prediction
        with prediction_duration.time():
            predictions = model.predict(features)
            prediction_counter.inc(len(features))
        
        # Get probabilities if requested
        probabilities = None
        if input_data.return_probabilities and hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features).tolist()
        
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Log prediction in background
        background_tasks.add_task(
            log_prediction,
            len(features),
            processing_time
        )
        
        return PredictionOutput(
            predictions=predictions.tolist(),
            probabilities=probabilities,
            timestamp=datetime.utcnow().isoformat(),
            processing_time_ms=processing_time
        )
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid input: {str(e)}")
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")

async def log_prediction(sample_count: int, processing_time: float):
    """Background task to log predictions."""
    logger.info(f"Processed {sample_count} samples in {processing_time:.2f}ms")

@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(
    input_data: PredictionInput,
    api_key: str = Depends(get_api_key)
):
    """Batch prediction endpoint with rate limiting."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if len(input_data.features) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Batch size exceeds maximum of 1000 samples"
        )
    
    # Reuse single prediction endpoint
    return await predict(input_data, BackgroundTasks(), api_key)

@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """Prometheus metrics endpoint."""
    return generate_latest()

# WebSocket for real-time predictions (bonus)
from fastapi import WebSocket, WebSocketDisconnect

@app.websocket("/ws/predict")
async def websocket_predict(websocket: WebSocket):
    """WebSocket endpoint for real-time predictions."""
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            features = np.array(data['features']).reshape(1, -1)
            prediction = model.predict(features)
            await websocket.send_json({
                'prediction': prediction.tolist()[0],
                'timestamp': datetime.utcnow().isoformat()
            })
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=4)
```

**3. Django with Django REST Framework - Full-Stack ML Application:**

```python
# models.py
from django.db import models
from django.contrib.auth.models import User
import uuid

class MLModel(models.Model):
    """ML Model metadata."""
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=200)
    version = models.CharField(max_length=50)
    model_file = models.FileField(upload_to='models/')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    is_active = models.BooleanField(default=True)
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.name} v{self.version}"

class Prediction(models.Model):
    """Prediction history."""
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    model = models.ForeignKey(MLModel, on_delete=models.CASCADE)
    user = models.ForeignKey(User, on_delete=models.SET_NULL, null=True)
    input_data = models.JSONField()
    output_data = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)
    processing_time_ms = models.FloatField()
    
    class Meta:
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['-created_at']),
            models.Index(fields=['model', '-created_at']),
        ]

# serializers.py
from rest_framework import serializers

class PredictionInputSerializer(serializers.Serializer):
    """Serializer for prediction input."""
    features = serializers.ListField(
        child=serializers.ListField(child=serializers.FloatField()),
        min_length=1
    )
    return_probabilities = serializers.BooleanField(default=False)

class PredictionOutputSerializer(serializers.Serializer):
    """Serializer for prediction output."""
    predictions = serializers.ListField(child=serializers.FloatField())
    probabilities = serializers.ListField(required=False)
    timestamp = serializers.DateTimeField()
    processing_time_ms = serializers.FloatField()

class MLModelSerializer(serializers.ModelSerializer):
    """Serializer for ML Model."""
    class Meta:
        model = MLModel
        fields = ['id', 'name', 'version', 'created_at', 'is_active']

class PredictionHistorySerializer(serializers.ModelSerializer):
    """Serializer for prediction history."""
    model_name = serializers.CharField(source='model.name', read_only=True)
    
    class Meta:
        model = Prediction
        fields = ['id', 'model_name', 'input_data', 'output_data', 
                 'created_at', 'processing_time_ms']

# views.py
from rest_framework import viewsets, status
from rest_framework.decorators import action, api_view, permission_classes
from rest_framework.response import Response
from rest_framework.permissions import IsAuthenticated
from rest_framework.throttling import UserRateThrottle, AnonRateThrottle
from django.core.cache import cache
import joblib
import numpy as np
import time
import logging

logger = logging.getLogger(__name__)

class PredictionRateThrottle(UserRateThrottle):
    rate = '100/hour'

class MLModelViewSet(viewsets.ReadOnlyModelViewSet):
    """ViewSet for ML Models."""
    queryset = MLModel.objects.filter(is_active=True)
    serializer_class = MLModelSerializer
    permission_classes = [IsAuthenticated]
    
    @action(detail=True, methods=['post'], 
            throttle_classes=[PredictionRateThrottle])
    def predict(self, request, pk=None):
        """Make predictions using specified model."""
        model_record = self.get_object()
        
        # Validate input
        input_serializer = PredictionInputSerializer(data=request.data)
        if not input_serializer.is_valid():
            return Response(input_serializer.errors, 
                          status=status.HTTP_400_BAD_REQUEST)
        
        start_time = time.time()
        
        try:
            # Load model (with caching)
            cache_key = f'model_{model_record.id}'
            model = cache.get(cache_key)
            
            if model is None:
                model = joblib.load(model_record.model_file.path)
                cache.set(cache_key, model, timeout=3600)  # Cache for 1 hour
            
            # Make prediction
            features = np.array(input_serializer.validated_data['features'])
            predictions = model.predict(features)
            
            # Get probabilities if requested
            probabilities = None
            if input_serializer.validated_data.get('return_probabilities'):
                if hasattr(model, 'predict_proba'):
                    probabilities = model.predict_proba(features).tolist()
            
            processing_time = (time.time() - start_time) * 1000
            
            # Save prediction history
            Prediction.objects.create(
                model=model_record,
                user=request.user,
                input_data=input_serializer.validated_data,
                output_data={
                    'predictions': predictions.tolist(),
                    'probabilities': probabilities
                },
                processing_time_ms=processing_time
            )
            
            # Prepare response
            response_data = {
                'predictions': predictions.tolist(),
                'timestamp': datetime.utcnow(),
                'processing_time_ms': processing_time
            }
            
            if probabilities:
                response_data['probabilities'] = probabilities
            
            output_serializer = PredictionOutputSerializer(data=response_data)
            output_serializer.is_valid()
            
            return Response(output_serializer.data, status=status.HTTP_200_OK)
        
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return Response(
                {'error': 'Prediction failed', 'details': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
    
    @action(detail=False, methods=['get'])
    def active_models(self, request):
        """Get all active models."""
        models = MLModel.objects.filter(is_active=True)
        serializer = self.get_serializer(models, many=True)
        return Response(serializer.data)

class PredictionHistoryViewSet(viewsets.ReadOnlyModelViewSet):
    """ViewSet for prediction history."""
    serializer_class = PredictionHistorySerializer
    permission_classes = [IsAuthenticated]
    
    def get_queryset(self):
        """Filter predictions by user."""
        return Prediction.objects.filter(user=self.request.user)

@api_view(['GET'])
def health_check(request):
    """Health check endpoint."""
    return Response({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat()
    })

# urls.py
from django.urls import path, include
from rest_framework.routers import DefaultRouter

router = DefaultRouter()
router.register(r'models', MLModelViewSet)
router.register(r'predictions', PredictionHistoryViewSet, basename='prediction')

urlpatterns = [
    path('api/', include(router.urls)),
    path('api/health/', health_check, name='health-check'),
]
```

**When to use each:**

- **Flask**: Quick prototypes, simple ML APIs, microservices, when you need full control
- **FastAPI**: Modern production ML APIs, async operations, automatic API documentation, type safety
- **Django**: Full web applications with ML capabilities, admin panel needed, complex data models, authentication/authorization requirements

---

(Content continues with remaining sections...)

Would you like me to continue with the remaining sections (4-10)?
## 4. Cloud Platforms (AWS & GCP)

### Q4.1: How would you architect and deploy a scalable ML system on AWS using services like SageMaker, Lambda, and ECS?

**Answer:**

**Architecture Components:**
1. **Data Pipeline**: S3 → Glue → Data Lake
2. **Training**: SageMaker Training Jobs
3. **Model Registry**: SageMaker Model Registry
4. **Inference**: SageMaker Endpoints / Lambda / ECS
5. **Monitoring**: CloudWatch + Custom Metrics

**Key Points:**
- Use SageMaker for managed training and hosting
- Lambda for serverless inference (lightweight models)
- ECS/EKS for containerized deployments (complex models)
- Auto-scaling based on traffic patterns
- Multi-AZ deployment for high availability
- CloudWatch for monitoring and alerting

### Q4.2: Compare AWS SageMaker and GCP Vertex AI for production ML deployments.

**Answer:**

| Feature | AWS SageMaker | GCP Vertex AI |
|---------|--------------|---------------|
| **Training** | Managed training jobs | Managed training jobs |
| **Deployment** | Real-time/batch/async | Real-time/batch |
| **Auto-scaling** | Yes | Yes |
| **Built-in algorithms** | 17+ algorithms | Limited |
| **Custom containers** | Full support | Full support |
| **Feature Store** | Yes | Yes |
| **Model monitoring** | Model Monitor | Model Monitoring |
| **Cost** | Pay-per-use | Pay-per-use |
| **Ecosystem** | Broader AWS integration | GCP services integration |

**When to use:**
- **SageMaker**: When deeply integrated with AWS, need built-in algorithms, established workflows
- **Vertex AI**: When using GCP, need unified ML platform, prefer Google's tooling

---

## 5. MLOps & Model Deployment

### Q5.1: Explain your end-to-end MLOps pipeline including model versioning, monitoring, and CI/CD.

**Answer:**

**MLOps Pipeline Stages:**

1. **Data Version Control (DVC)**
   - Track datasets with Git-like versioning
   - Store data in S3/GCS
   - Reproducible data pipelines

2. **Experiment Tracking (MLflow/Weights & Biases)**
   - Log hyperparameters, metrics, and artifacts
   - Compare experiments
   - Model registry for versioning

3. **Model Training**
   - Automated training pipelines (Airflow/Kubeflow)
   - Hyperparameter optimization
   - Distributed training for large models

4. **Model Validation**
   - A/B testing framework
   - Shadow deployment
   - Performance benchmarking

5. **Model Deployment**
   - Blue-green deployment
   - Canary releases
   - Rolling updates

6. **Monitoring & Alerting**
   - Prediction accuracy tracking
   - Data drift detection
   - System metrics (latency, throughput)
   - Prometheus + Grafana dashboards

7. **Automated Retraining**
   - Triggered by performance degradation
   - Scheduled retraining
   - Continuous learning pipelines

**Key Tools:**
- **CI/CD**: GitHub Actions, GitLab CI, Jenkins
- **Orchestration**: Airflow, Kubeflow Pipelines
- **Model Serving**: TF Serving, TorchServe, BentoML
- **Monitoring**: Prometheus, Grafana, ELK Stack
- **Feature Store**: Feast, Tecton, SageMaker Feature Store

### Q5.2: How do you handle model drift and ensure model reliability in production?

**Answer:**

**Types of Drift:**
1. **Data Drift**: Input feature distribution changes
2. **Concept Drift**: Relationship between features and target changes
3. **Prediction Drift**: Model output distribution changes

**Detection Methods:**

```python
# Statistical tests for data drift
from scipy import stats

def detect_drift(reference_data, current_data, threshold=0.05):
    """Kolmogorov-Smirnov test for drift detection."""
    statistic, p_value = stats.ks_2samp(reference_data, current_data)
    return p_value < threshold

# Population Stability Index (PSI)
def calculate_psi(expected, actual, bins=10):
    """Calculate PSI for feature monitoring."""
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins))
    expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)
    
    psi = np.sum((expected_percents - actual_percents) * 
                 np.log(expected_percents / actual_percents))
    return psi
```

**Mitigation Strategies:**
- Regular model retraining
- Online learning for real-time adaptation
- Ensemble models for robustness
- Automated alerts for drift detection
- A/B testing new models before full deployment

---

## 6. APIs & Integration

### Q6.1: How do you design and document RESTful APIs for ML services? Provide best practices.

**Answer:**

**API Design Principles:**

1. **Resource-Based URLs**
```
POST   /api/v1/predictions          # Create prediction
GET    /api/v1/predictions/{id}     # Get prediction result
GET    /api/v1/models                # List models
GET    /api/v1/models/{id}/info     # Model details
```

2. **Versioning**: Use URL versioning (`/api/v1/`) or header versioning

3. **Authentication**: API keys, OAuth 2.0, JWT tokens

4. **Rate Limiting**: Prevent abuse
```python
from flask_limiter import Limiter
limiter = Limiter(app, key_func=get_remote_address)

@app.route('/predict')
@limiter.limit("100 per hour")
def predict():
    pass
```

5. **Error Handling**: Consistent error responses
```json
{
  "error": {
    "code": "INVALID_INPUT",
    "message": "Feature count mismatch",
    "details": "Expected 10 features, got 8"
  }
}
```

6. **Documentation**: OpenAPI/Swagger specification

**FastAPI Example with Auto-Documentation:**
```python
from fastapi import FastAPI
from pydantic import BaseModel

class PredictionRequest(BaseModel):
    features: List[float]
    
    class Config:
        schema_extra = {
            "example": {
                "features": [1.0, 2.0, 3.0]
            }
        }

@app.post("/predict", tags=["Prediction"])
async def predict(request: PredictionRequest):
    """
    Make a prediction.
    
    - **features**: List of input features
    
    Returns prediction result with confidence scores.
    """
    pass
```

### Q6.2: How would you integrate multiple AI/ML services (OpenAI, Hugging Face, custom models) into a unified API?

**Answer:**

**Unified ML Gateway Pattern:**

```python
from abc import ABC, abstractmethod
from typing import Dict, Any, List

class MLServiceInterface(ABC):
    """Abstract interface for ML services."""
    
    @abstractmethod
    async def predict(self, input_data: Dict) -> Dict:
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict:
        pass

class OpenAIService(MLServiceInterface):
    """OpenAI GPT integration."""
    
    def __init__(self, api_key: str):
        import openai
        self.client = openai.OpenAI(api_key=api_key)
    
    async def predict(self, input_data: Dict) -> Dict:
        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": input_data["prompt"]}]
        )
        return {
            "result": response.choices[0].message.content,
            "model": "gpt-4",
            "tokens_used": response.usage.total_tokens
        }
    
    def get_model_info(self) -> Dict:
        return {"provider": "OpenAI", "model": "gpt-4"}

class HuggingFaceService(MLServiceInterface):
    """Hugging Face model integration."""
    
    def __init__(self, model_name: str):
        from transformers import pipeline
        self.pipeline = pipeline("text-classification", model=model_name)
        self.model_name = model_name
    
    async def predict(self, input_data: Dict) -> Dict:
        result = self.pipeline(input_data["text"])
        return {
            "result": result,
            "model": self.model_name
        }
    
    def get_model_info(self) -> Dict:
        return {"provider": "HuggingFace", "model": self.model_name}

class CustomModelService(MLServiceInterface):
    """Custom model service."""
    
    def __init__(self, model_path: str):
        import joblib
        self.model = joblib.load(model_path)
    
    async def predict(self, input_data: Dict) -> Dict:
        features = np.array(input_data["features"])
        prediction = self.model.predict(features)
        return {
            "result": prediction.tolist(),
            "model": "custom_model"
        }
    
    def get_model_info(self) -> Dict:
        return {"provider": "Custom", "model": "custom_model"}

class MLGateway:
    """Unified gateway for multiple ML services."""
    
    def __init__(self):
        self.services: Dict[str, MLServiceInterface] = {}
    
    def register_service(self, name: str, service: MLServiceInterface):
        """Register a new ML service."""
        self.services[name] = service
    
    async def predict(self, service_name: str, input_data: Dict) -> Dict:
        """Route prediction to appropriate service."""
        if service_name not in self.services:
            raise ValueError(f"Service {service_name} not found")
        
        return await self.services[service_name].predict(input_data)
    
    def list_services(self) -> List[Dict]:
        """List all available services."""
        return [
            {"name": name, "info": service.get_model_info()}
            for name, service in self.services.items()
        ]

# FastAPI implementation
app = FastAPI(title="Unified ML Gateway")
gateway = MLGateway()

@app.on_event("startup")
async def startup():
    # Register services
    gateway.register_service("openai", OpenAIService(api_key="..."))
    gateway.register_service("sentiment", HuggingFaceService("distilbert-base-uncased"))
    gateway.register_service("custom", CustomModelService("model.joblib"))

@app.post("/predict/{service_name}")
async def unified_predict(service_name: str, input_data: Dict):
    return await gateway.predict(service_name, input_data)

@app.get("/services")
async def list_services():
    return gateway.list_services()
```

**Benefits:**
- Single entry point for all ML services
- Consistent interface
- Easy to add new services
- Centralized monitoring and logging
- Rate limiting and caching at gateway level

---

## 7. DevOps & Infrastructure

### Q7.1: Explain your approach to containerization and orchestration for ML applications using Docker and Kubernetes.

**Answer:**

**Docker for ML Applications:**

```dockerfile
# Dockerfile for ML API
FROM python:3.9-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=3s \
    CMD curl -f http://localhost:8000/health || exit 1

# Run application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Multi-stage Build for Optimization:**
```dockerfile
# Stage 1: Build
FROM python:3.9 as builder

WORKDIR /app
COPY requirements.txt .
RUN pip install --user -r requirements.txt

# Stage 2: Runtime
FROM python:3.9-slim

COPY --from=builder /root/.local /root/.local
COPY . /app
WORKDIR /app

ENV PATH=/root/.local/bin:$PATH

CMD ["uvicorn", "main:app", "--host", "0.0.0.0"]
```

**Kubernetes Deployment:**

```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ml-model-api
  labels:
    app: ml-model
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ml-model
  template:
    metadata:
      labels:
        app: ml-model
    spec:
      containers:
      - name: ml-api
        image: ml-model:v1.0.0
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "512Mi"
            cpu: "500m"
          limits:
            memory: "1Gi"
            cpu: "1000m"
        env:
        - name: MODEL_PATH
          value: "/models/model.joblib"
        - name: LOG_LEVEL
          value: "INFO"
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
        volumeMounts:
        - name: model-storage
          mountPath: /models
      volumes:
      - name: model-storage
        persistentVolumeClaim:
          claimName: model-pvc
---
# service.yaml
apiVersion: v1
kind: Service
metadata:
  name: ml-model-service
spec:
  selector:
    app: ml-model
  ports:
    - protocol: TCP
      port: 80
      targetPort: 8000
  type: LoadBalancer
---
# hpa.yaml - Horizontal Pod Autoscaler
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: ml-model-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: ml-model-api
  minReplicas: 3
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
---
# configmap.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: ml-model-config
data:
  config.yaml: |
    model:
      version: "1.0.0"
      threshold: 0.5
    logging:
      level: "INFO"
---
# persistent-volume.yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: model-pvc
spec:
  accessModes:
    - ReadWriteMany
  resources:
    requests:
      storage: 10Gi
  storageClassName: standard
```

### Q7.2: How do you implement CI/CD pipelines for ML projects?

**Answer:**

**GitHub Actions CI/CD Pipeline:**

```yaml
# .github/workflows/ml-pipeline.yml
name: ML Model CI/CD

on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]

env:
  PYTHON_VERSION: '3.9'
  AWS_REGION: 'us-east-1'

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: ${{ env.PYTHON_VERSION }}
      
      - name: Cache dependencies
        uses: actions/cache@v3
        with:
          path: ~/.cache/pip
          key: ${{ runner.os }}-pip-${{ hashFiles('**/requirements.txt') }}
      
      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
          pip install pytest pytest-cov flake8 black mypy
      
      - name: Lint with flake8
        run: |
          flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
          flake8 . --count --exit-zero --max-complexity=10 --max-line-length=127
      
      - name: Format check with black
        run: black --check .
      
      - name: Type check with mypy
        run: mypy src/
      
      - name: Run unit tests
        run: |
          pytest tests/ --cov=src --cov-report=xml --cov-report=html
      
      - name: Upload coverage
        uses: codecov/codecov-action@v3
        with:
          file: ./coverage.xml
  
  train-model:
    needs: test
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: ${{ env.PYTHON_VERSION }}
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      
      - name: Train model
        run: |
          python scripts/train.py --config config/training.yaml
      
      - name: Evaluate model
        run: |
          python scripts/evaluate.py --model-path models/model.joblib
      
      - name: Upload model artifact
        uses: actions/upload-artifact@v3
        with:
          name: trained-model
          path: models/
  
  build-and-push:
    needs: train-model
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
      - uses: actions/checkout@v3
      
      - name: Download model
        uses: actions/download-artifact@v3
        with:
          name: trained-model
          path: models/
      
      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v2
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: ${{ env.AWS_REGION }}
      
      - name: Login to Amazon ECR
        id: login-ecr
        uses: aws-actions/amazon-ecr-login@v1
      
      - name: Build and push Docker image
        env:
          ECR_REGISTRY: ${{ steps.login-ecr.outputs.registry }}
          IMAGE_TAG: ${{ github.sha }}
        run: |
          docker build -t $ECR_REGISTRY/ml-model:$IMAGE_TAG .
          docker tag $ECR_REGISTRY/ml-model:$IMAGE_TAG $ECR_REGISTRY/ml-model:latest
          docker push $ECR_REGISTRY/ml-model:$IMAGE_TAG
          docker push $ECR_REGISTRY/ml-model:latest
  
  deploy-staging:
    needs: build-and-push
    runs-on: ubuntu-latest
    environment: staging
    steps:
      - uses: actions/checkout@v3
      
      - name: Configure kubectl
        uses: aws-actions/configure-aws-credentials@v2
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: ${{ env.AWS_REGION }}
      
      - name: Update kubeconfig
        run: |
          aws eks update-kubeconfig --name ml-cluster --region ${{ env.AWS_REGION }}
      
      - name: Deploy to staging
        run: |
          kubectl set image deployment/ml-model-api ml-api=${{ steps.login-ecr.outputs.registry }}/ml-model:${{ github.sha }} -n staging
          kubectl rollout status deployment/ml-model-api -n staging
      
      - name: Run integration tests
        run: |
          python tests/integration/test_api.py --env=staging
  
  deploy-production:
    needs: deploy-staging
    runs-on: ubuntu-latest
    environment: production
    steps:
      - uses: actions/checkout@v3
      
      - name: Configure kubectl
        uses: aws-actions/configure-aws-credentials@v2
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: ${{ env.AWS_REGION }}
      
      - name: Update kubeconfig
        run: |
          aws eks update-kubeconfig --name ml-cluster --region ${{ env.AWS_REGION }}
      
      - name: Canary deployment
        run: |
          # Deploy canary with 10% traffic
          kubectl apply -f k8s/canary-deployment.yaml
          kubectl set image deployment/ml-model-api-canary ml-api=${{ steps.login-ecr.outputs.registry }}/ml-model:${{ github.sha }} -n production
          
          # Wait and monitor metrics
          sleep 300
          
          # If successful, promote to full deployment
          kubectl set image deployment/ml-model-api ml-api=${{ steps.login-ecr.outputs.registry }}/ml-model:${{ github.sha }} -n production
          kubectl rollout status deployment/ml-model-api -n production
          
          # Clean up canary
          kubectl delete -f k8s/canary-deployment.yaml
```

**Key CI/CD Practices:**
- Automated testing (unit, integration, model validation)
- Code quality checks (linting, formatting, type checking)
- Model versioning and artifact storage
- Containerization and registry management
- Progressive deployment (canary/blue-green)
- Automated rollback on failures
- Environment-specific configurations
- Security scanning for containers

---

## 8. Frontend Development (React.js & TypeScript)

### Q8.1: How would you integrate ML model predictions into a React application? Provide examples.

**Answer:**

**React + TypeScript ML Integration:**

```typescript
// src/types/model.ts
export interface PredictionRequest {
  features: number[][];
  returnProbabilities?: boolean;
}

export interface PredictionResponse {
  predictions: number[];
  probabilities?: number[][];
  timestamp: string;
  processingTimeMs: number;
}

export interface ModelInfo {
  modelType: string;
  version: string;
  featuresCount: number;
  status: string;
}

// src/services/mlApi.ts
import axios, { AxiosInstance } from 'axios';

class MLApiService {
  private client: AxiosInstance;

  constructor(baseURL: string, apiKey: string) {
    this.client = axios.create({
      baseURL,
      headers: {
        'Content-Type': 'application/json',
        'X-API-Key': apiKey,
      },
      timeout: 10000,
    });

    // Request interceptor
    this.client.interceptors.request.use(
      (config) => {
        console.log('Request:', config.method?.toUpperCase(), config.url);
        return config;
      },
      (error) => Promise.reject(error)
    );

    // Response interceptor
    this.client.interceptors.response.use(
      (response) => response,
      (error) => {
        console.error('API Error:', error.response?.data || error.message);
        return Promise.reject(error);
      }
    );
  }

  async predict(data: PredictionRequest): Promise<PredictionResponse> {
    const response = await this.client.post<PredictionResponse>('/predict', data);
    return response.data;
  }

  async getModelInfo(): Promise<ModelInfo> {
    const response = await this.client.get<ModelInfo>('/model/info');
    return response.data;
  }

  async healthCheck(): Promise<{ status: string }> {
    const response = await this.client.get('/health');
    return response.data;
  }
}

export const mlApi = new MLApiService(
  process.env.REACT_APP_API_URL || 'http://localhost:8000',
  process.env.REACT_APP_API_KEY || ''
);

// src/hooks/useMLPrediction.ts
import { useState, useCallback } from 'react';
import { mlApi } from '../services/mlApi';
import { PredictionRequest, PredictionResponse } from '../types/model';

export const useMLPrediction = () => {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  const predict = useCallback(async (request: PredictionRequest) => {
    setLoading(true);
    setError(null);

    try {
      const response = await mlApi.predict(request);
      setResult(response);
      return response;
    } catch (err: any) {
      const errorMessage = err.response?.data?.error || 'Prediction failed';
      setError(errorMessage);
      throw new Error(errorMessage);
    } finally {
      setLoading(false);
    }
  }, []);

  const reset = useCallback(() => {
    setResult(null);
    setError(null);
  }, []);

  return { predict, loading, error, result, reset };
};

// src/components/PredictionForm.tsx
import React, { useState } from 'react';
import { useMLPrediction } from '../hooks/useMLPrediction';

interface Feature {
  name: string;
  value: number;
}

const PredictionForm: React.FC = () => {
  const [features, setFeatures] = useState<Feature[]>([
    { name: 'Feature 1', value: 0 },
    { name: 'Feature 2', value: 0 },
    { name: 'Feature 3', value: 0 },
    { name: 'Feature 4', value: 0 },
  ]);

  const { predict, loading, error, result, reset } = useMLPrediction();

  const handleFeatureChange = (index: number, value: number) => {
    const newFeatures = [...features];
    newFeatures[index].value = value;
    setFeatures(newFeatures);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    
    const featureValues = features.map(f => f.value);
    
    try {
      await predict({
        features: [featureValues],
        returnProbabilities: true,
      });
    } catch (err) {
      // Error handled by hook
    }
  };

  const handleReset = () => {
    setFeatures(features.map(f => ({ ...f, value: 0 })));
    reset();
  };

  return (
    <div className="prediction-form">
      <h2>ML Model Prediction</h2>
      
      <form onSubmit={handleSubmit}>
        {features.map((feature, index) => (
          <div key={index} className="form-group">
            <label htmlFor={`feature-${index}`}>{feature.name}:</label>
            <input
              id={`feature-${index}`}
              type="number"
              step="0.1"
              value={feature.value}
              onChange={(e) => handleFeatureChange(index, parseFloat(e.target.value))}
              disabled={loading}
            />
          </div>
        ))}

        <div className="button-group">
          <button type="submit" disabled={loading}>
            {loading ? 'Predicting...' : 'Predict'}
          </button>
          <button type="button" onClick={handleReset} disabled={loading}>
            Reset
          </button>
        </div>
      </form>

      {error && (
        <div className="error-message">
          <strong>Error:</strong> {error}
        </div>
      )}

      {result && (
        <div className="prediction-result">
          <h3>Prediction Result</h3>
          <div className="result-content">
            <p><strong>Prediction:</strong> {result.predictions[0]}</p>
            {result.probabilities && (
              <div className="probabilities">
                <strong>Probabilities:</strong>
                <ul>
                  {result.probabilities[0].map((prob, idx) => (
                    <li key={idx}>
                      Class {idx}: {(prob * 100).toFixed(2)}%
                      <div 
                        className="probability-bar"
                        style={{ width: `${prob * 100}%` }}
                      />
                    </li>
                  ))}
                </ul>
              </div>
            )}
            <p className="processing-time">
              Processing time: {result.processingTimeMs.toFixed(2)}ms
            </p>
          </div>
        </div>
      )}
    </div>
  );
};

export default PredictionForm;

// src/components/ModelDashboard.tsx
import React, { useEffect, useState } from 'react';
import { mlApi } from '../services/mlApi';
import { ModelInfo } from '../types/model';

const ModelDashboard: React.FC = () => {
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [healthStatus, setHealthStatus] = useState<string>('checking...');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchModelData = async () => {
      try {
        const [info, health] = await Promise.all([
          mlApi.getModelInfo(),
          mlApi.healthCheck(),
        ]);
        
        setModelInfo(info);
        setHealthStatus(health.status);
      } catch (error) {
        console.error('Failed to fetch model data:', error);
        setHealthStatus('unhealthy');
      } finally {
        setLoading(false);
      }
    };

    fetchModelData();

    // Poll health every 30 seconds
    const interval = setInterval(async () => {
      try {
        const health = await mlApi.healthCheck();
        setHealthStatus(health.status);
      } catch (error) {
        setHealthStatus('unhealthy');
      }
    }, 30000);

    return () => clearInterval(interval);
  }, []);

  if (loading) {
    return <div>Loading model information...</div>;
  }

  return (
    <div className="model-dashboard">
      <h2>Model Dashboard</h2>
      
      <div className={`health-status ${healthStatus}`}>
        <strong>Status:</strong> {healthStatus}
      </div>

      {modelInfo && (
        <div className="model-info">
          <div className="info-item">
            <strong>Model Type:</strong> {modelInfo.modelType}
          </div>
          <div className="info-item">
            <strong>Version:</strong> {modelInfo.version}
          </div>
          <div className="info-item">
            <strong>Features:</strong> {modelInfo.featuresCount}
          </div>
          <div className="info-item">
            <strong>Status:</strong> {modelInfo.status}
          </div>
        </div>
      )}
    </div>
  );
};

export default ModelDashboard;

// src/App.tsx
import React from 'react';
import PredictionForm from './components/PredictionForm';
import ModelDashboard from './components/ModelDashboard';
import './App.css';

const App: React.FC = () => {
  return (
    <div className="App">
      <header className="App-header">
        <h1>ML Model Interface</h1>
      </header>
      
      <main className="App-main">
        <div className="container">
          <div className="dashboard-section">
            <ModelDashboard />
          </div>
          
          <div className="prediction-section">
            <PredictionForm />
          </div>
        </div>
      </main>
    </div>
  );
};

export default App;
```

**Best Practices:**
- Type safety with TypeScript
- Custom hooks for API integration
- Error handling and loading states
- Request/response interceptors
- Environment-based configuration
- Real-time status monitoring
- Responsive UI design

---

## 9. System Design & Architecture

### Q9.1: Design a scalable, production-ready ML system that handles millions of predictions per day.

**Answer:**

**High-Level Architecture:**

```
┌─────────────┐
│   Clients   │
└──────┬──────┘
       │
┌──────▼────────┐
│  CDN/CloudFront│
└──────┬────────┘
       │
┌──────▼────────┐
│  API Gateway  │ ← Rate Limiting, Auth
└──────┬────────┘
       │
┌──────▼────────┐
│ Load Balancer │
└──────┬────────┘
       │
   ┌───┴───┐
   │       │
┌──▼───┐ ┌─▼────┐
│ API  │ │ API  │  ← Multiple instances
│Service│ │Service│
└──┬───┘ └──┬───┘
   │        │
   └────┬───┘
        │
┌───────▼────────┐
│ Model Serving  │
│  (TF Serving/  │
│   TorchServe)  │
└───────┬────────┘
        │
┌───────▼────────┐
│  Model Store   │ ← S3/GCS
│  (Versioned)   │
└────────────────┘

    ┌─────────────┐
    │  Monitoring │
    │  (Prometheus│
    │  /Grafana)  │
    └─────────────┘

    ┌─────────────┐
    │  Logging    │
    │  (ELK/Cloud │
    │  Logging)   │
    └─────────────┘
```

**Key Design Decisions:**

1. **Caching Strategy:**
```python
import redis
from functools import lru_cache
import hashlib
import json

class PredictionCache:
    def __init__(self, redis_client: redis.Redis, ttl: int = 3600):
        self.redis = redis_client
        self.ttl = ttl
    
    def get_cache_key(self, features: list) -> str:
        """Generate cache key from features."""
        feature_str = json.dumps(features, sort_keys=True)
        return hashlib.md5(feature_str.encode()).hexdigest()
    
    async def get_prediction(self, features: list):
        """Get cached prediction."""
        key = self.get_cache_key(features)
        cached = self.redis.get(key)
        if cached:
            return json.loads(cached)
        return None
    
    async def cache_prediction(self, features: list, prediction: dict):
        """Cache prediction result."""
        key = self.get_cache_key(features)
        self.redis.setex(key, self.ttl, json.dumps(prediction))
```

2. **Request Batching:**
```python
import asyncio
from typing import List, Dict
import numpy as np

class BatchProcessor:
    def __init__(self, model, batch_size: int = 32, wait_time: float = 0.1):
        self.model = model
        self.batch_size = batch_size
        self.wait_time = wait_time
        self.queue = asyncio.Queue()
        self.running = False
    
    async def start(self):
        """Start batch processing loop."""
        self.running = True
        while self.running:
            batch_data = []
            batch_futures = []
            
            # Collect requests for batch
            deadline = asyncio.get_event_loop().time() + self.wait_time
            
            while len(batch_data) < self.batch_size:
                timeout = deadline - asyncio.get_event_loop().time()
                if timeout <= 0:
                    break
                
                try:
                    data, future = await asyncio.wait_for(
                        self.queue.get(), 
                        timeout=timeout
                    )
                    batch_data.append(data)
                    batch_futures.append(future)
                except asyncio.TimeoutError:
                    break
            
            # Process batch
            if batch_data:
                features = np.array(batch_data)
                predictions = self.model.predict(features)
                
                # Send results back
                for future, prediction in zip(batch_futures, predictions):
                    future.set_result(prediction)
    
    async def predict(self, features: List[float]) -> float:
        """Add prediction request to queue."""
        future = asyncio.get_event_loop().create_future()
        await self.queue.put((features, future))
        return await future
```

3. **Circuit Breaker Pattern:**
```python
from enum import Enum
import time
from typing import Callable, Any

class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, 
                 timeout: int = 60, 
                 success_threshold: int = 2):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.success_threshold = success_threshold
        
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED
    
    def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute function with circuit breaker protection."""
        
        if self.state == CircuitState.OPEN:
            if time.time() - self.last_failure_time > self.timeout:
                self.state = CircuitState.HALF_OPEN
                self.success_count = 0
            else:
                raise Exception("Circuit breaker is OPEN")
        
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise e
    
    def _on_success(self):
        """Handle successful call."""
        self.failure_count = 0
        
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= self.success_threshold:
                self.state = CircuitState.CLOSED
    
    def _on_failure(self):
        """Handle failed call."""
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
```

4. **Database Schema for Audit:**
```sql
-- Predictions audit table
CREATE TABLE predictions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_id VARCHAR(100) NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    input_features JSONB NOT NULL,
    prediction JSONB NOT NULL,
    confidence FLOAT,
    processing_time_ms FLOAT,
    user_id VARCHAR(100),
    created_at TIMESTAMP DEFAULT NOW(),
    
    -- Indexes for common queries
    INDEX idx_created_at (created_at),
    INDEX idx_model_version (model_id, model_version),
    INDEX idx_user_id (user_id)
);

-- Partitioning by date for performance
CREATE TABLE predictions_2024_01 PARTITION OF predictions
    FOR VALUES FROM ('2024-01-01') TO ('2024-02-01');
```

**Scalability Considerations:**
- **Horizontal Scaling**: Multiple API instances behind load balancer
- **Caching**: Redis for frequently requested predictions
- **Async Processing**: Queue-based for batch jobs (SQS, RabbitMQ)
- **Database**: Read replicas, sharding, partitioning
- **CDN**: For static assets and cached responses
- **Auto-scaling**: Based on CPU, memory, request rate
- **Rate Limiting**: Prevent abuse and ensure fair usage

---

## 10. Leadership & Collaboration

### Q10.1: How do you mentor junior developers and BDOs on technical aspects of ML projects?

**Answer:**

**Mentoring Approach:**

1. **For Junior Developers:**

**Technical Knowledge Transfer:**
- **Code Reviews**: Provide constructive feedback with explanations
  ```python
  # Bad: Just pointing out issues
  # Comment: "This is wrong"
  
  # Good: Explaining why and how to improve
  # Comment: "Using a list comprehension here would be more Pythonic and efficient:
  # predictions = [model.predict(x) for x in data]
  # This is faster because list comprehensions are optimized at the C level."
  ```

- **Pair Programming**: Work together on complex problems
- **Documentation**: Create internal wikis and guides
- **Learning Path**: Structured roadmap for skill development
  ```markdown
  Week 1-2: Python fundamentals
  Week 3-4: ML basics (sklearn, pandas, numpy)
  Week 5-6: Deep learning (TensorFlow/PyTorch)
  Week 7-8: MLOps and deployment
  ```

- **Project-based Learning**: Assign progressively complex tasks
  - Start: Data preprocessing script
  - Intermediate: Feature engineering pipeline
  - Advanced: End-to-end model deployment

2. **For BDOs (Business Development Officers):**

**Technical Concepts Simplified:**
- **Translate technical to business value**
  ```
  Technical: "We use gradient boosting with hyperparameter optimization"
  Business: "Our system learns from data to make predictions with 95% accuracy,
             reducing manual review time by 60%"
  ```

- **Demo Sessions**: Show working prototypes
- **Use Case Discussions**: Real-world applications
- **ROI Calculations**: Help quantify technical solutions
- **Technical Feasibility Assessment**: Guide on what's possible

**Communication Framework:**
```python
class TechnicalProposal:
    """Template for explaining ML solutions to non-technical stakeholders."""
    
    def __init__(self, problem: str, solution: str):
        self.problem = problem
        self.solution = solution
    
    def business_summary(self) -> str:
        """High-level business impact."""
        return f"""
        Problem: {self.problem}
        Solution: {self.solution}
        Expected ROI: X% cost reduction / Y% efficiency gain
        Timeline: Z weeks
        """
    
    def technical_summary(self) -> str:
        """Technical approach for dev team."""
        return """
        - Data requirements
        - Model architecture
        - Infrastructure needs
        - Integration points
        """
    
    def risks_and_mitigation(self) -> str:
        """Transparent about challenges."""
        return """
        - Risk 1: Mitigation strategy
        - Risk 2: Mitigation strategy
        """
```

### Q10.2: How do you handle technical decision-making in a team environment?

**Answer:**

**Decision-Making Framework:**

1. **Gather Requirements:**
   - Stakeholder needs
   - Technical constraints
   - Business goals
   - Timeline and budget

2. **Research and Prototype:**
   - Proof of concept
   - Benchmarking alternatives
   - Cost-benefit analysis

3. **Collaborative Discussion:**
   - Architecture review meetings
   - RFC (Request for Comments) documents
   ```markdown
   # RFC: Choosing Between TensorFlow and PyTorch
   
   ## Context
   Need to select framework for new computer vision project
   
   ## Options
   1. TensorFlow
   2. PyTorch
   
   ## Analysis
   | Criteria | TensorFlow | PyTorch |
   |----------|-----------|---------|
   | Production deployment | ++ | + |
   | Research flexibility | + | ++ |
   | Team expertise | + | ++ |
   | Community support | ++ | ++ |
   
   ## Recommendation
   PyTorch for this project because:
   - Team has more experience
   - Research-first approach
   - Can use TorchServe for deployment
   
   ## Decision
   [To be filled after team discussion]
   ```

4. **Documentation:**
   - ADR (Architecture Decision Records)
   - Rationale for choices
   - Trade-offs considered

5. **Consensus Building:**
   - Address concerns
   - Seek input from all levels
   - Make data-driven decisions

**Example: Tool Selection Decision:**
```python
class TechnologyEvaluation:
    """Framework for evaluating technology choices."""
    
    def __init__(self, options: List[str], criteria: List[str]):
        self.options = options
        self.criteria = criteria
        self.scores = {}
    
    def score_option(self, option: str, criterion: str, score: int):
        """Score an option on a criterion (1-5)."""
        if option not in self.scores:
            self.scores[option] = {}
        self.scores[option][criterion] = score
    
    def calculate_weighted_scores(self, weights: Dict[str, float]) -> Dict:
        """Calculate weighted scores for each option."""
        final_scores = {}
        
        for option in self.options:
            total = sum(
                self.scores[option][criterion] * weights.get(criterion, 1.0)
                for criterion in self.criteria
            )
            final_scores[option] = total
        
        return final_scores
    
    def recommend(self) -> str:
        """Recommend best option."""
        scores = self.calculate_weighted_scores({
            'performance': 2.0,
            'ease_of_use': 1.5,
            'cost': 1.0,
            'community': 1.0
        })
        
        return max(scores, key=scores.get)

# Usage
eval = TechnologyEvaluation(
    options=['TensorFlow', 'PyTorch', 'JAX'],
    criteria=['performance', 'ease_of_use', 'cost', 'community']
)

eval.score_option('TensorFlow', 'performance', 4)
eval.score_option('TensorFlow', 'ease_of_use', 3)
# ... more scoring

recommendation = eval.recommend()
print(f"Recommended: {recommendation}")
```

**Collaboration Best Practices:**
- **Regular Stand-ups**: Daily sync for blockers
- **Sprint Planning**: Clear goals and ownership
- **Code Reviews**: Knowledge sharing and quality
- **Tech Talks**: Internal presentations
- **Retrospectives**: Continuous improvement
- **Documentation**: Keep everyone aligned
- **Slack/Teams**: Async communication
- **Confluence/Notion**: Knowledge base

---

## Behavioral & Situational Questions

### Q10.3: Tell me about a time when you had to debug a complex production issue in an ML system.

**Answer Structure (STAR Method):**

**Situation:**
"In my previous role, we had a fraud detection model in production serving 50K predictions/day. One day, we noticed accuracy dropped from 94% to 78% over 48 hours, causing false positives to spike."

**Task:**
"As the senior ML engineer, I was responsible for identifying the root cause and implementing a fix without taking the system offline."

**Action:**
1. **Immediate Response:**
   - Rolled back to previous model version to stabilize system
   - Set up enhanced monitoring and logging

2. **Investigation:**
   ```python
   # Analyzed prediction distribution
   # Compared input features with training data
   # Detected data drift in key features
   
   # Found: A data pipeline change modified feature scaling
   ```

3. **Root Cause:**
   - Upstream service changed API response format
   - Our feature extractor wasn't handling new format
   - Features were being imputed with wrong values

4. **Fix:**
   - Updated feature extraction logic
   - Added input validation checks
   - Implemented data drift monitoring
   - Set up alerts for feature distribution changes

5. **Prevention:**
   - Added integration tests for data pipeline
   - Implemented schema validation
   - Created monitoring dashboard for feature distributions

**Result:**
- Restored accuracy to 94% within 4 hours
- Prevented similar issues with new monitoring
- Created runbook for production incidents
- Reduced MTTR (Mean Time To Recover) by 60%

### Q10.4: How do you stay updated with the latest developments in AI/ML?

**Answer:**

**Learning Resources:**

1. **Research Papers:**
   - ArXiv daily digest
   - Papers With Code
   - Google Scholar alerts
   - Conference proceedings (NeurIPS, ICML, CVPR)

2. **Online Courses:**
   - Coursera, Udacity, Fast.ai
   - DeepLearning.AI specializations
   - University courses (Stanford CS229, MIT 6.S191)

3. **Books:**
   - "Deep Learning" by Goodfellow, Bengio, Courville
   - "Hands-On Machine Learning" by Aurélien Géron
   - "Designing Machine Learning Systems" by Chip Huyen

4. **Community:**
   - Reddit (r/MachineLearning)
   - Twitter/X (ML researchers, practitioners)
   - LinkedIn posts and articles
   - Local ML meetups

5. **Blogs and Newsletters:**
   - Google AI Blog
   - OpenAI Blog
   - Distill.pub
   - The Batch by DeepLearning.AI

6. **Hands-on Practice:**
   - Kaggle competitions
   - Personal projects
   - Contributing to open-source
   - Replicating papers

7. **Conferences & Webinars:**
   - Attend/watch ML conferences
   - Company tech talks
   - Online workshops

**Practical Application:**
"I dedicate 5-10 hours/week for learning:
- Morning: 30 mins reading papers/articles
- Evening: 1-2 hours on hands-on projects
- Weekend: Deeper dive into new techniques
- Monthly: Implement one new paper/technique"

---

## Technical Problem-Solving

### Q10.5: Given a dataset with 1 million samples, how would you approach building and deploying an ML model under tight time constraints?

**Answer:**

**Week 1: Rapid Prototyping (Days 1-7)**

```python
# Day 1-2: EDA and Baseline
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Quick EDA
def rapid_eda(df: pd.DataFrame):
    """Fast exploratory data analysis."""
    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nData types:\n", df.dtypes)
    print("\nBasic stats:\n", df.describe())
    
    # Check for class imbalance
    if 'target' in df.columns:
        print("\nClass distribution:\n", df['target'].value_counts())

# Baseline model - always start simple
def train_baseline(X_train, y_train, X_test, y_test):
    """Quick baseline model."""
    model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    
    print(f"Train accuracy: {train_acc:.3f}")
    print(f"Test accuracy: {test_acc:.3f}")
    
    return model

# Day 3-5: Feature engineering and model improvement
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Quick feature engineering."""
    # Handle missing values
    df = df.fillna(df.median())
    
    # Create interaction features (top 3 important features)
    # df['feature_interaction'] = df['feature1'] * df['feature2']
    
    # Scaling
    scaler = StandardScaler()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    
    return df

# Day 6-7: Hyperparameter tuning (quick)
from sklearn.model_selection import RandomizedSearchCV

def quick_tuning(X_train, y_train):
    """Fast hyperparameter tuning."""
    param_distributions = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    }
    
    model = RandomForestClassifier(random_state=42, n_jobs=-1)
    
    # Use RandomizedSearchCV for speed (not GridSearchCV)
    search = RandomizedSearchCV(
        model, 
        param_distributions,
        n_iter=10,  # Limit iterations
        cv=3,  # Use 3-fold CV for speed
        n_jobs=-1,
        random_state=42
    )
    
    search.fit(X_train, y_train)
    return search.best_estimator_
```

**Week 2: Deployment (Days 8-14)**

```python
# Day 8-10: API Development (FastAPI for speed)
from fastapi import FastAPI
import joblib

app = FastAPI()
model = joblib.load('model.joblib')

@app.post("/predict")
async def predict(features: List[float]):
    prediction = model.predict([features])
    return {"prediction": int(prediction[0])}

# Day 11-12: Containerization
# Dockerfile
"""
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0"]
"""

# Day 13: Deploy to cloud (use managed services for speed)
# AWS: Deploy to Lambda or ECS Fargate
# GCP: Deploy to Cloud Run
# Both provide quick deployment with auto-scaling

# Day 14: Basic monitoring
from prometheus_client import Counter, Histogram

prediction_counter = Counter('predictions_total', 'Total predictions')
prediction_latency = Histogram('prediction_duration_seconds', 'Prediction latency')

@app.post("/predict")
async def predict(features: List[float]):
    with prediction_latency.time():
        prediction = model.predict([features])
        prediction_counter.inc()
    return {"prediction": int(prediction[0])}
```

**Prioritization Under Time Constraints:**

1. **Must Have:**
   - Working model (even if simple)
   - API endpoint
   - Basic deployment
   - Monitoring (errors, latency)

2. **Should Have:**
   - Model versioning
   - Logging
   - Basic tests

3. **Nice to Have:**
   - Advanced features
   - Extensive hyperparameter tuning
   - A/B testing infrastructure
   - Comprehensive documentation

**Trade-offs:**
- Simpler model (Random Forest) over complex (Deep Learning) for faster iteration
- Managed services over custom infrastructure for speed
- Limited hyperparameter search to save time
- Basic monitoring now, comprehensive later
- Accept 90% accuracy if 95% takes too long

**Post-Launch:**
- Collect feedback
- Iterate on model improvement
- Add advanced features
- Improve infrastructure

---

## Final Tips for Interview Success

### Technical Interview Preparation:
1. **Hands-on Practice**: Build real projects, not just tutorials
2. **System Design**: Practice designing end-to-end ML systems
3. **Code Quality**: Write clean, production-ready code
4. **Communication**: Explain complex concepts simply
5. **Problem-Solving**: Walk through your thought process

### During the Interview:
1. **Clarify Requirements**: Ask questions before diving in
2. **Think Aloud**: Share your reasoning
3. **Trade-offs**: Discuss pros and cons
4. **Adapt**: Be flexible if interviewer redirects
5. **Be Honest**: Say "I don't know" when appropriate, then explain how you'd find the answer

### Key Technologies to Emphasize:
- **Python**: Advanced features, async programming
- **ML Frameworks**: TensorFlow, PyTorch, Scikit-learn
- **APIs**: FastAPI, Flask, Django REST Framework
- **Cloud**: AWS (SageMaker, Lambda, ECS), GCP (Vertex AI, Cloud Run)
- **DevOps**: Docker, Kubernetes, CI/CD
- **MLOps**: MLflow, DVC, model monitoring
- **Databases**: PostgreSQL, MongoDB, Redis
- **Frontend**: React.js, TypeScript (bonus)

### Questions to Ask Interviewer:
1. What does the ML infrastructure look like?
2. How do you handle model deployment and monitoring?
3. What's the team structure?
4. What are the biggest technical challenges?
5. How do you measure success for ML projects?
6. What's the typical project lifecycle?
7. What tools and technologies does the team use?

Good luck with your interview! 🚀
