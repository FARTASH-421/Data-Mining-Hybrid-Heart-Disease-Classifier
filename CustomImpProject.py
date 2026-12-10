# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.decomposition import PCA
import sys

# %%
def evaluate_model(model_name, y_true, y_pred):
    print(f"\n--- Model Evaluation: {model_name} ---")

    accuracy = np.mean(y_true == y_pred)
    print(f"Accuracy: {accuracy:.4f}")

    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    confusion_mat = np.array([[tn, fp], [fn, tp]])
    print("\nConfusion Matrix:")
    print(confusion_mat)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    print(f"Precision: {precision:.4f}")

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"Recall: {recall:.4f}")

    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    print(f"F1-Score: {f1:.4f}")

# %%
class CustomStandardScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = np.array(X, dtype=float)
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_[self.scale_ == 0] = 1.0

    def transform(self, X):
        X = np.array(X, dtype=float)
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

# %%
class CustomKMeans:
    def __init__(self, n_clusters=8, max_iter=300, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None

    def _initialize_centroids(self, X):
        np.random.seed(self.random_state)
        indices = np.random.choice(len(X), self.n_clusters, replace=False)
        self.centroids = X[indices].astype(float)

    def _assign_to_clusters(self, X):
        distances = np.sqrt(((X[:, np.newaxis] - self.centroids)**2).sum(axis=2))
        return np.argmin(distances, axis=1)

    def _update_centroids(self, X, labels):
        new_centroids = np.zeros_like(self.centroids, dtype=float)
        for i in range(self.n_clusters):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                new_centroids[i] = np.mean(cluster_points, axis=0)
            else:
                new_centroids[i] = X[np.random.choice(len(X))]
        return new_centroids

    def fit(self, X):
        X = np.array(X, dtype=float)
        self._initialize_centroids(X)

        for _ in range(self.max_iter):
            old_centroids = self.centroids.copy()
            labels = self._assign_to_clusters(X)
            self.centroids = self._update_centroids(X, labels)

            if np.allclose(self.centroids, old_centroids, atol=1e-6):
                break

        self.labels_ = self._assign_to_clusters(X)
        self.inertia_ = self._calculate_inertia(X, self.labels_)

    def predict(self, X):
        X = np.array(X, dtype=float)
        if self.centroids is None:
            raise RuntimeError("K-Means not fitted. Call fit() first.")
        return self._assign_to_clusters(X)

    def _calculate_inertia(self, X, labels):
        inertia_val = 0
        for i in range(self.n_clusters):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                inertia_val += np.sum(np.sum((cluster_points - self.centroids[i])**2, axis=1))
        return inertia_val

# %%
class Node:
    def __init__(self, feature_idx=None, threshold=None, left=None, right=None, value=None):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

class CustomDecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def _gini_impurity(self, y):
        if len(y) == 0:
            return 0
        counts = np.bincount(y.astype(int))
        probabilities = counts / len(y)
        gini = 1 - np.sum(probabilities**2)
        return gini

    def _find_best_split(self, X, y):
        best_gini = float('inf')
        best_split = None

        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split:
            return None

        for feature_idx in range(n_features):
            if not np.issubdtype(X[:, feature_idx].dtype, np.number):
                continue

            thresholds = np.unique(X[:, feature_idx])
            for threshold in thresholds:
                left_indices = X[:, feature_idx] <= threshold
                right_indices = ~left_indices

                y_left, y_right = y[left_indices], y[right_indices]

                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                gini_left = self._gini_impurity(y_left)
                gini_right = self._gini_impurity(y_right)

                weighted_gini = (len(y_left) / n_samples) * gini_left + \
                                (len(y_right) / n_samples) * gini_right

                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_split = (feature_idx, threshold)
        return best_split

    def _build_tree(self, X, y, depth=0):
        if len(np.unique(y)) == 1:
            return Node(value=y[0])
        if self.max_depth is not None and depth >= self.max_depth:
            return Node(value=Counter(y).most_common(1)[0][0])
        if len(X) < self.min_samples_split:
            return Node(value=Counter(y).most_common(1)[0][0])

        best_split_result = self._find_best_split(X, y)

        if best_split_result is None:
            return Node(value=Counter(y).most_common(1)[0][0])

        feature_idx, threshold = best_split_result

        left_indices = X[:, feature_idx] <= threshold
        right_indices = ~left_indices

        if len(X[left_indices]) == 0 or len(X[right_indices]) == 0:
            return Node(value=Counter(y).most_common(1)[0][0])

        left_child = self._build_tree(X[left_indices], y[left_indices], depth + 1)
        right_child = self._build_tree(X[right_indices], y[right_indices], depth + 1)

        return Node(feature_idx=feature_idx, threshold=threshold, left=left_child, right=right_child)

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=int)
        self.tree = self._build_tree(X, y)

    def _predict_single(self, x, node):
        if node.value is not None:
            return node.value

        if node.feature_idx >= len(x) or not np.issubdtype(type(x[node.feature_idx]), np.number):
            pass

        if x[node.feature_idx] <= node.threshold:
            return self._predict_single(x, node.left)
        else:
            return self._predict_single(x, node.right)

    def predict(self, X):
        X = np.array(X, dtype=float)
        if self.tree is None:
            raise RuntimeError("Decision Tree not fitted. Call fit() first.")
        return np.array([self._predict_single(x, self.tree) for x in X])

# %%
class CustomSVM:
    def __init__(self, learning_rate=0.00001, lambda_param=0.0001, n_iterations=10000):
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iterations):
            for idx, x_i in enumerate(X):
                y_i = y[idx]

                condition = y_i * (np.dot(x_i, self.weights) + self.bias)

                if condition < 1:
                    self.weights -= self.learning_rate * (self.weights - self.lambda_param * y_i * x_i)
                    self.bias -= self.learning_rate * (self.lambda_param * y_i)
                else:
                    self.weights -= self.learning_rate * self.weights

    def predict(self, X):
        X = np.array(X, dtype=float)
        if self.weights is None or self.bias is None:
            raise RuntimeError("SVM not fitted. Call fit() first.")

        linear_model = np.dot(X, self.weights) + self.bias
        return np.where(linear_model >= 0, 1, 0)

# %%
print("--- Step 1: Data Preparation and Preprocessing ---")

try:
    df = pd.read_csv('heart.csv')
    print("Data successfully loaded from 'heart.csv'.")
except FileNotFoundError:
    print("Error: 'heart.csv' file not found. Please ensure the file is in the correct directory.")
    sys.exit(1) # Exit the program if the file is not found

df = df.replace('?', np.nan)
for col in ['ca', 'thal']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

df.dropna(inplace=True)
print(f"Number of rows after dropping NaN values: {df.shape[0]}")

X = df.drop('target', axis=1)
y = df['target']
print(f"Dimensions of feature set (X): {X.shape}")
print(f"Dimensions of target variable (y): {y.shape}")

numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
if 'ca' in X.columns and pd.api.types.is_numeric_dtype(X['ca']):
    numerical_cols.append('ca')
if 'thal' in X.columns and pd.api.types.is_numeric_dtype(X['thal']):
    numerical_cols.append('thal')

numerical_cols = [col for col in numerical_cols if col in X.columns] # Final check for existing columns

# Use CustomStandardScaler for numerical feature standardization
scaler = CustomStandardScaler()
# Initialize X_scaled_df before using it
X_scaled_df = X.copy()
# Corrected: Apply scaling to the DataFrame directly
X_scaled_df[numerical_cols] = scaler.fit_transform(X[numerical_cols].values)


# Convert the scaled DataFrame to a NumPy array for KMeans
X_scaled_np_for_kmeans = X_scaled_df.values

# Define y_np here (the NumPy array version of your target variable)
y_np = y.values # This line defines 'y_np'

print("Numerical data (selected columns) has been standardized using CustomStandardScaler.")
print("Sample of standardized data:")
print(X_scaled_df.head())

# %%
print("\n--- Step 2: Clustering ---")

inertia = []
num_samples_for_kmeans = X_scaled_np_for_kmeans.shape[0]
if num_samples_for_kmeans == 0:
    print("Error: No data available for clustering after preprocessing. Skipping clustering and classification.")
    K_range = range(1, 1) # Empty range if no samples
else:
    # K will go from 1 up to min(number of samples, 10)
    K_range = range(1, min(num_samples_for_kmeans + 1, 11))

for k in K_range:
    kmeans = CustomKMeans(n_clusters=k, random_state=421)
    kmeans.fit(X_scaled_np_for_kmeans)
    inertia.append(kmeans.inertia_)

# --- Logic to find optimal k using Elbow Method (Distance from line) ---
# This heuristic finds the point on the curve furthest from the line connecting the first and last points.
optimal_k = 1 # Default to 1 if no clear elbow or only one cluster possible
if len(K_range) > 1:
    points = np.array(list(zip(K_range, inertia)))

    # Line connecting the first and last points
    p1 = points[0]
    p2 = points[-1]

    # Calculate distances from all points to the line
    # Line equation: Ax + By + C = 0
    # A = y2 - y1
    # B = x1 - x2
    # C = -A*x1 - B*y1
    A = p2[1] - p1[1]
    B = p1[0] - p2[0]
    C = -A * p1[0] - B * p1[1]

    distances = np.abs(A * points[:, 0] + B * points[:, 1] + C) / np.sqrt(A**2 + B**2)

    # The elbow point is the one with the maximum distance
    optimal_k_index = np.argmax(distances)
    optimal_k = K_range[optimal_k_index]
    print(f"Automatically determined optimal k from Elbow Method: {optimal_k}")
else:
    print("Not enough data points to determine optimal k using Elbow Method. Defaulting to k=1.")


# --- Elbow Method Plot with auto-determined k ---
plt.figure(figsize=(8, 6))
plt.plot(K_range, inertia, marker='o', linestyle='-', color='purple')
plt.title('Elbow Method for Optimal k Determination', fontsize=16, fontweight='bold', color='#333333')
plt.xlabel('Number of Clusters (k)', fontsize=14, color='#555555')
plt.ylabel('Inertia', fontsize=14, color='#555555')
plt.xticks(K_range)
plt.grid(True, linestyle='--', alpha=0.7)

# Highlight the auto-determined optimal k
if optimal_k in K_range:
    auto_elbow_inertia_actual = inertia[K_range.index(optimal_k)]
    plt.annotate(f'Auto-determined Elbow Point (k={optimal_k})',
                 xy=(optimal_k, auto_elbow_inertia_actual),
                 xytext=(optimal_k + 0.5, auto_elbow_inertia_actual + (max(inertia) - min(inertia)) * 0.1),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=8),
                 fontsize=12, color='red', fontweight='bold')
    plt.scatter(optimal_k, auto_elbow_inertia_actual, color='red', s=150, zorder=5)

plt.show()
print(f"Elbow Method graph plotted. Optimal k is automatically determined as {optimal_k}.")
print("Note on clustering visualization: The PCA plot below is a projection of high-dimensional data. Clusters that appear overlapping might be well-separated in the full feature space.")


kmeans = CustomKMeans(n_clusters=optimal_k, random_state=42)
kmeans.fit(X_scaled_np_for_kmeans)
cluster_labels = kmeans.labels_
print(f"CustomKMeans with {optimal_k} clusters executed on standardized data.")
print(f"Cluster labels generated.")

# 2D Visualization of Clusters using PCA (kept as requested)
# Apply PCA to reduce dimensions to 2 for visualization
pca = PCA(n_components=2)
principal_components = pca.fit_transform(X_scaled_df.values) # Use X_scaled_df values for PCA

# Create a DataFrame for plotting principal components
pca_df = pd.DataFrame(data=principal_components, columns=['Principal Component 1', 'Principal Component 2'])
pca_df['cluster_label'] = cluster_labels # Add cluster labels to the PCA DataFrame

plt.figure(figsize=(8, 6))
sns.scatterplot(
    x='Principal Component 1',
    y='Principal Component 2',
    hue='cluster_label',
    palette='viridis',
    data=pca_df,
    s=100,
    alpha=0.8
)
plt.title(f'Clusters of Patients (k={optimal_k}) - PCA 2D Projection', fontsize=14, fontweight='bold')
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.2f}% variance)', fontsize=12)
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.2f}% variance)', fontsize=12)
plt.legend(title='Cluster')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()
print(f"2D plot of clusters on the first two Principal Components shown. These components capture the most variance in your data, potentially showing better cluster separation.")

# Section to describe clusters by their mean features
print("\n--- Cluster Characteristics (Mean Feature Values for Each Cluster) ---")
# Create a DataFrame that includes both the scaled features and the cluster labels
X_clustered_df = X_scaled_df.copy()
X_clustered_df['cluster_label'] = cluster_labels

# Calculate the mean of each feature for each cluster
cluster_means = X_clustered_df.groupby('cluster_label').mean()
print("Mean values of features for each cluster (on scaled data):")
print(cluster_means)
print("\nInterpretation of Clusters:")
print("A value close to 0 indicates the feature is near the average for the entire dataset.")
print("A positive value indicates the feature is above the average.")
print("A negative value indicates the feature is below the average.")
print("Larger absolute values (positive or negative) indicate stronger deviations from the overall average.")


# %%
print("\n--- Step 3: Feature Engineering ---")

X_new = X.copy()
X_new['cluster_label'] = cluster_labels
print("The 'cluster_label' column has been added as a new feature to the dataset.")
print("Sample of new data with clustering feature (first 5 rows):")
print(X_new.head())

X_new_np = X_new.values

# %%
print("\n--- Step 4: Classification ---")

def custom_train_test_split(X, y, test_size=0.2, random_state=None, stratify=None):
    if random_state:
        np.random.seed(random_state)

    n_samples = X.shape[0]
    test_samples = int(n_samples * test_size)

    if stratify is not None:
        unique_classes = np.unique(stratify)
        train_indices = []
        test_indices = []

        for cls in unique_classes:
            cls_indices = np.where(stratify == cls)[0]
            np.random.shuffle(cls_indices)

            n_cls_test = int(len(cls_indices) * test_size)
            test_cls_indices = cls_indices[:n_cls_test]
            train_cls_indices = cls_indices[n_cls_test:]

            test_indices.extend(test_cls_indices)
            train_indices.extend(train_cls_indices)

        np.random.shuffle(train_indices)
        np.random.shuffle(test_indices)

        # Removed trailing commas to ensure X_train and X_test are arrays, not tuples
        X_train = X[train_indices]
        X_test = X[test_indices]
        y_train = y[train_indices]
        y_test = y[test_indices]

    else:
        indices = np.arange(n_samples)
        np.random.shuffle(indices)
        test_indices = indices[:test_samples]
        train_indices = indices[test_samples:]

        # Removed trailing commas to ensure X_train and X_test are arrays, not tuples
        X_train = X[train_indices]
        y_train = y[train_indices]
        X_test = X[test_indices]
        y_test = y[test_indices]

    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = custom_train_test_split(X_new_np, y_np, test_size=0.2, random_state=42, stratify=y_np)
print(f"Data split into 80/20 training and testing sets.")
print(f"X_train dimensions: {X_train.shape}, y_train dimensions: {y_train.shape}")
print(f"X_test dimensions: {X_test.shape}, y_test dimensions: {y_test.shape}")

scaler_final = CustomStandardScaler()
X_train_scaled_final = scaler_final.fit_transform(X_train)
X_test_scaled_final = scaler_final.transform(X_test)
print("X_train and X_test have been scaled for final classification models.")


print("\nTraining and evaluating various classification models:")

model_dt = CustomDecisionTree(max_depth=5, min_samples_split=5)
model_dt.fit(X_train_scaled_final, y_train)
y_pred_dt = model_dt.predict(X_test_scaled_final)
evaluate_model("Custom Decision Tree", y_test, y_pred_dt)

model_svm = CustomSVM(learning_rate=0.00001, lambda_param=0.0001, n_iterations=10000)
y_train_svm = np.where(y_train == 0, -1, 1)
y_test_svm = np.where(y_test == 0, -1, 1)

model_svm.fit(X_train_scaled_final, y_train_svm)
y_pred_svm = model_svm.predict(X_test_scaled_final)
evaluate_model("Custom SVM", y_test, y_pred_svm)

print("\n--- Heart Disease Detection Project with Hybrid Approach (Custom Implementations) Completed Successfully ---")
