# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import sys # Import the sys module to exit the program

# Import scikit-learn libraries for standard implementations
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA

# %%
def evaluate_model(model_name, y_true, y_pred):
    print(f"\n--- Model Evaluation: {model_name} ---")

    accuracy = np.mean(y_true == y_pred)
    print(f"Accuracy: {accuracy:.4f}")

    # Calculate confusion matrix components
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    confusion_mat = np.array([[tn, fp], [fn, tp]])
    print("\nConfusion Matrix:")
    print(confusion_mat)

    # Calculate Precision, Recall, F1-Score
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    print(f"Precision: {precision:.4f}")

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"Recall: {recall:.4f}")

    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    print(f"F1-Score: {f1:.4f}")

# CustomStandardScaler, CustomKMeans, CustomLogisticRegression, CustomDecisionTree, CustomRandomForestClassifier, CustomSVM classes are removed as per request to use library functions.

# %%
print("--- Step 1: Data Preparation and Preprocessing ---")

try:
    df = pd.read_csv('heart.csv')
    print("Data successfully loaded from 'heart.csv'.")
except FileNotFoundError:
    print("Error: 'heart.csv' file not found. Please ensure the file is in the correct directory.")
    sys.exit(1) # Exit the program if the file is not found

# Replace '?' with NaN and convert relevant columns to numeric
df = df.replace('?', np.nan)
for col in ['ca', 'thal']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop rows with any NaN values
df.dropna(inplace=True)
print(f"Number of rows after dropping NaN values: {df.shape[0]}")

# Separate features (X) and target variable (y)
X = df.drop('target', axis=1)
y = df['target']
print(f"Dimensions of feature set (X): {X.shape}")
print(f"Dimensions of target variable (y): {y.shape}")

# Identify numerical columns for scaling
numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
if 'ca' in X.columns and pd.api.types.is_numeric_dtype(X['ca']):
    numerical_cols.append('ca')
if 'thal' in X.columns and pd.api.types.is_numeric_dtype(X['thal']):
    numerical_cols.append('thal')

numerical_cols = [col for col in numerical_cols if col in X.columns] # Final check for existing columns

# Use StandardScaler from sklearn for numerical feature standardization
scaler = StandardScaler()
X_scaled_df = X.copy() # Create a copy to store scaled numerical columns
X_scaled_df[numerical_cols] = scaler.fit_transform(X[numerical_cols])

# Convert the scaled DataFrame to a NumPy array for KMeans
X_scaled_np_for_kmeans = X_scaled_df.values

# Define y_np here (the NumPy array version of your target variable)
y_np = y.values # This line defines 'y_np'

print("Numerical data (selected columns) has been standardized using StandardScaler from scikit-learn.")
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
    # Use KMeans from scikit-learn
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto') # n_init='auto' for modern sklearn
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
plt.figure(figsize=(8, 6)) # Changed figsize to 8, 6 as requested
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


# Final KMeans run with optimal_k
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init='auto')
kmeans.fit(X_scaled_np_for_kmeans)
cluster_labels = kmeans.labels_
print(f"KMeans from scikit-learn with {optimal_k} clusters executed on standardized data.")
print(f"Cluster labels generated.")

# 2D Visualization of Clusters using PCA (kept as requested)
# Apply PCA to reduce dimensions to 2 for visualization
pca = PCA(n_components=2)
principal_components = pca.fit_transform(X_scaled_df.values) # Use X_scaled_df values for PCA

# Create a DataFrame for plotting principal components
pca_df = pd.DataFrame(data=principal_components, columns=['Principal Component 1', 'Principal Component 2'])
pca_df['cluster_label'] = cluster_labels # Add cluster labels to the PCA DataFrame

plt.figure(figsize=(10, 7))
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

# Use train_test_split from scikit-learn
X_train, X_test, y_train, y_test = train_test_split(X_new_np, y_np, test_size=0.2, random_state=42, stratify=y_np)
print(f"Data split into 80/20 training and testing sets using scikit-learn's train_test_split.")
print(f"X_train dimensions: {X_train.shape}, y_train dimensions: {y_train.shape}")
print(f"X_test dimensions: {X_test.shape}, y_test dimensions: {y_test.shape}")

scaler_final = StandardScaler()
X_train_scaled_final = scaler_final.fit_transform(X_train)
X_test_scaled_final = scaler_final.transform(X_test)
print("X_train and X_test have been scaled for final classification models using StandardScaler.")


print("\nTraining and evaluating various classification models:")

model_dt = DecisionTreeClassifier(max_depth=5, min_samples_split=5, random_state=42)
model_dt.fit(X_train_scaled_final, y_train)
y_pred_dt = model_dt.predict(X_test_scaled_final)
evaluate_model("Decision Tree (Scikit-learn)", y_test, y_pred_dt)

model_svm = SVC(kernel='linear', C=1.0, random_state=42) # Using a linear kernel for direct comparison
model_svm.fit(X_train_scaled_final, y_train)
y_pred_svm = model_svm.predict(X_test_scaled_final)
evaluate_model("SVM (Scikit-learn)", y_test, y_pred_svm)

print("\n--- Heart Disease Detection Project with Hybrid Approach (Scikit-learn Implementations) Completed Successfully ---")
print("Optimal k for clustering was automatically determined using the Elbow Method heuristic.")
print("Note: Scikit-learn implementations are highly optimized and generally provide better performance and stability than custom implementations.")
