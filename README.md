# A Hybrid Machine Learning Approach for Heart Disease Prediction: Integrating Unsupervised Clustering and Supervised Classification

## 📝 Abstract
This project presents a novel hybrid machine learning pipeline designed for the prediction of heart disease. The core objective is to investigate whether the integration of unsupervised structural data patterns (via K-Means clustering) can enhance the performance of supervised classification models. 

A distinguishing feature of this research is the **"from-scratch" implementation** of core machine learning algorithms. Rather than relying on high-level APIs such as `scikit-learn`, algorithms including K-Means, Decision Trees (using Gini impurity), Support Vector Machines (via Gradient Descent), and Standard Scaling were custom-built using `NumPy` and `Pandas`. This approach ensures a deep, mathematical understanding of the underlying optimization and decision-making processes.

## 👥 Authors
*   **Abdul Qadir Fartash** (Student ID: 99243100)
*   **Qasim Yusufi**
*   *Department of Computer Engineering, Shahid Beheshti University*

## 📊 Dataset
*   **Source:** `heart.csv`
*   **Features:** 13 clinical attributes (e.g., Age, Resting Blood Pressure, Cholesterol, Max Heart Rate, ST Depression).
*   **Samples:** 1,025 valid instances (after handling missing/null values).
*   **Target Variable:** Binary classification indicating the presence (1) or absence (0) of heart disease.

## 🧠 Methodology

The project follows a rigorous five-stage experimental design:

### 1. Data Preprocessing
*   Handling missing values and converting categorical features to numerical formats.
*   Feature scaling using a custom-built `CustomStandardScaler` (Z-score normalization) to ensure zero mean and unit variance, preventing scale-sensitive algorithms (like K-Means and SVM) from being biased by larger feature values.

### 2. Baseline Classification
*   A custom `custom_train_test_split` function was designed to perform stratified 80/20 train-test splitting, ensuring balanced class distributions.
*   Baseline performance was evaluated using the `CustomDecisionTree` and `CustomSVM`.

### 3. Unsupervised Clustering
*   Implemented a `CustomKMeans` algorithm using Euclidean distance.
*   The **Elbow Method** was utilized to determine the optimal number of clusters (\(k=3\)).
*   Dimensionality reduction via PCA (Principal Component Analysis) was applied strictly for 2D visualization of the cluster distributions.

### 4. Feature Engineering (The Hybrid Approach)
*   The cluster labels (0, 1, 2) were extracted and appended to the original dataset as a new engineered feature. This provides the supervised models with implicit structural information about the patient cohorts.

### 5. Final Evaluation
*   The Decision Tree and SVM models were retrained on the augmented dataset to quantify the impact of the hybrid approach.

## ⚙️ Custom Implementations (From Scratch)
The core algorithmic logic is encapsulated in custom Python classes:
*   `CustomStandardScaler`: Includes `fit`, `transform`, and `fit_transform` methods.
*   `CustomKMeans`: Includes centroid initialization, cluster assignment, centroid updating, and inertia calculation.
*   `CustomDecisionTree`: Recursive tree building using Gini impurity, `find_best_split`, and tree traversal for predictions.
*   `CustomSVM`: Linear SVM optimized via Gradient Descent with L2 regularization.

## 📈 Experimental Results

The integration of clustering features yielded a dramatic improvement in the performance of the Decision Tree model, validating the hybrid hypothesis. 

| Model | Metric | Baseline (Before Clustering) | Hybrid (After Clustering) | Improvement |
| :--- | :--- | :---: | :---: | :---: |
| **Decision Tree** | Accuracy | 80.88% | **95.59%** | 🚀 **+14.71%** |
| | Precision | 83.00% | **94.00%** | +11.00% |
| | Recall | 79.00% | **97.00%** | +18.00% |
| | F1-Score | 81.00% | **96.00%** | +15.00% |
| **SVM** | Accuracy | 65.00% | 67.00% | +2.00% |
| | Precision | 100.00% | 93.00% | -7.00% |
| | Recall | 31.00% | 38.00% | +7.00% |
| | F1-Score | 48.00% | 54.00% | +6.00% |

*Analysis:* The Decision Tree heavily benefited from the non-linear decision boundaries provided by the cluster labels. The SVM showed minor improvements, likely due to the limitations of a linear kernel in capturing complex, non-linear cluster structures.

## 📂 Project Structure
*   `main.py` / `Project.ipynb`: The main executable script/notebook.
*   `heart.csv`: The dataset file.
*   `README.md`: Project documentation.

## 🚀 How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com/FARTASH-421/Data-Mining-Hybrid-Heart-Disease-Classifier.git

