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










   <!DOCTYPE html>
<html lang="fa" dir="rtl">

<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Heart Disease Prediction / تحلیل پروژه تشخیص بیماری قلبی</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;700&family=Inter:wght@400;700&display=swap"
        rel="stylesheet">
    <style>
        body {
            font-family: 'Vazirmatn', 'Inter', sans-serif;
            transition: all 0.3s ease;
        }

        .chart-container {
            position: relative;
            width: 100%;
            max-width: 600px;
            margin-left: auto;
            margin-right: auto;
            height: 300px;
            max-height: 400px;
        }

        @media (min-width: 768px) {
            .chart-container {
                height: 350px;
            }
        }
    </style>
</head>

<body class="bg-stone-50 text-stone-800">

    <header class="bg-white shadow-md relative">
        <div class="max-w-7xl mx-auto py-6 px-4 sm:px-6 lg:px-8 flex flex-col items-center">
            <!-- Language Switcher -->
            <div class="absolute top-4 right-4 flex gap-2 bg-stone-100 p-1 rounded-lg shadow-sm">
                <button id="lang-fa" onclick="setLanguage('fa')"
                    class="px-4 py-1 rounded-md text-sm font-bold bg-teal-600 text-white transition">فارسی</button>
                <button id="lang-en" onclick="setLanguage('en')"
                    class="px-4 py-1 rounded-md text-sm font-bold text-stone-600 hover:bg-stone-200 transition">English</button>
            </div>

            <h1 id="main-title" class="text-3xl font-bold text-teal-800 text-center mt-6">پروژه تشخیص بیماری قلبی</h1>
            <p id="sub-title" class="text-center text-stone-600 mt-2">تحلیل نتایج با رویکرد ترکیبی خوشه‌بندی و طبقه‌بندی
            </p>
        </div>
    </header>

    <main class="max-w-7xl mx-auto py-12 px-4 sm:px-6 lg:px-8">

        <!-- Introduction Section -->
        <section id="intro" class="mb-16">
            <h2 id="intro-title" class="text-2xl font-bold text-teal-700 mb-4 text-center">مقدمه و هدف</h2>
            <div class="bg-white p-6 rounded-lg shadow-lg text-center">
                <p id="intro-text" class="text-lg leading-relaxed">
                    این پروژه با هدف پیش‌بینی وجود یا عدم وجود بیماری قلبی در بیماران، بر اساس مجموعه‌ای از ویژگی‌های
                    پزشکی و بالینی انجام می‌شود. رویکرد مورد استفاده در این پروژه، یک روش دو مرحله‌ای است که ابتدا با
                    استفاده از تکنیک‌های یادگیری بدون نظارت (خوشه‌بندی) الگوهای پنهان در داده‌ها را کشف کرده و سپس از
                    این الگوها به عنوان یک ویژگی جدید برای بهبود عملکرد مدل یادگیری با نظارت (طبقه‌بندی) استفاده می‌کند.
                </p>
            </div>
        </section>

        <!-- Process Section -->
        <section id="process" class="mb-16">
            <h2 id="process-title" class="text-2xl font-bold text-teal-700 mb-6 text-center">مراحل اجرایی پروژه</h2>
            <div class="flex flex-col md:flex-row items-center justify-center gap-4">
                <div class="flex items-center flex-col md:flex-row gap-4">
                    <div
                        class="bg-white p-4 rounded-lg shadow-lg text-center w-48 h-24 flex items-center justify-center">
                        <span id="step-1">۱. پیش‌پردازش داده</span>
                    </div>
                    <div
                        class="text-4xl text-amber-500 mx-4 transform md:rotate-0 rotate-90 rtl:rotate-180 ltr:rotate-0 hidden md:block">
                        →</div>
                </div>
                <div class="flex items-center flex-col md:flex-row gap-4">
                    <div
                        class="bg-white p-4 rounded-lg shadow-lg text-center w-48 h-24 flex items-center justify-center">
                        <span id="step-2">۲. خوشه‌بندی (K-Means)</span>
                    </div>
                    <div
                        class="text-4xl text-amber-500 mx-4 transform md:rotate-0 rotate-90 rtl:rotate-180 ltr:rotate-0 hidden md:block">
                        →</div>
                </div>
                <div class="flex items-center flex-col md:flex-row gap-4">
                    <div
                        class="bg-white p-4 rounded-lg shadow-lg text-center w-48 h-24 flex items-center justify-center">
                        <span id="step-3">۳. مهندسی ویژگی</span>
                    </div>
                    <div
                        class="text-4xl text-amber-500 mx-4 transform md:rotate-0 rotate-90 rtl:rotate-180 ltr:rotate-0 hidden md:block">
                        →</div>
                </div>
                <div class="flex items-center flex-col md:flex-row gap-4">
                    <div
                        class="bg-white p-4 rounded-lg shadow-lg text-center w-48 h-24 flex items-center justify-center">
                        <span id="step-4">۴. طبقه‌بندی</span>
                    </div>
                </div>
            </div>
        </section>

        <!-- Clustering Section -->
        <section id="clustering" class="mb-16">
            <h2 id="cluster-title" class="text-2xl font-bold text-teal-700 mb-6 text-center">تحلیل خوشه‌بندی</h2>
            <div class="grid grid-cols-1 lg:grid-cols-2 gap-8">
                <div class="bg-white p-6 rounded-lg shadow-lg">
                    <h3 id="elbow-title" class="text-xl font-bold mb-4 text-center">نمودار آرنج برای یافتن K بهینه</h3>
                    <p id="elbow-desc" class="text-stone-600 mb-4 text-center">این نمودار برای یافتن تعداد بهینه خوشه‌ها
                        (k) استفاده می‌شود. نقطه "آرنج" که در آن شیب نمودار به شدت کاهش می‌یابد، به عنوان k بهینه انتخاب
                        شد که در این تحلیل برابر با ۳ است.</p>
                    <div class="chart-container h-80 md:h-96">
                        <canvas id="elbowChart"></canvas>
                    </div>
                </div>
                <div class="bg-white p-6 rounded-lg shadow-lg">
                    <h3 id="radar-title" class="text-xl font-bold mb-4 text-center">مقایسه ویژگی‌های خوشه‌ها</h3>
                    <p id="radar-desc" class="text-stone-600 mb-4 text-center">نمودار راداری زیر، میانگین ویژگی‌های
                        مقیاس‌بندی شده برای هر خوشه را مقایسه می‌کند. این نمودار به ما کمک می‌کند تا "شخصیت" هر گروه از
                        بیماران را درک کنیم.</p>
                    <div class="chart-container h-80 md:h-96">
                        <canvas id="clusterRadarChart"></canvas>
                    </div>
                </div>
            </div>
        </section>

        <!-- Classification Section -->
        <section id="classification">
            <h2 id="class-title" class="text-2xl font-bold text-teal-700 mb-6 text-center">نتایج طبقه‌بندی</h2>
            <div class="text-center mb-8">
                <p id="class-desc" class="text-lg">برای مشاهده نتایج هر مدل، روی دکمه مربوطه کلیک کنید.</p>
                <div class="mt-4 flex justify-center gap-4">
                    <button id="btn-dt"
                        class="model-btn bg-teal-600 text-white px-6 py-2 rounded-lg shadow-md hover:bg-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-500 focus:ring-opacity-50 transition">درخت
                        تصمیم</button>
                    <button id="btn-svm"
                        class="model-btn bg-white text-teal-600 px-6 py-2 rounded-lg shadow-md hover:bg-stone-100 focus:outline-none focus:ring-2 focus:ring-teal-500 focus:ring-opacity-50 transition">SVM</button>
                </div>
            </div>

            <div class="bg-white p-6 rounded-lg shadow-lg">
                <h3 id="model-title" class="text-xl font-bold mb-6 text-center">نتایج مدل: درخت تصمیم</h3>

                <div class="grid grid-cols-2 md:grid-cols-4 gap-4 text-center mb-8">
                    <div class="bg-stone-100 p-4 rounded-lg">
                        <p id="lbl-accuracy" class="text-stone-600 text-sm">دقت (Accuracy)</p>
                        <p id="metric-accuracy" class="text-2xl font-bold text-teal-800"></p>
                    </div>
                    <div class="bg-stone-100 p-4 rounded-lg">
                        <p id="lbl-precision" class="text-stone-600 text-sm">صحت (Precision)</p>
                        <p id="metric-precision" class="text-2xl font-bold text-teal-800"></p>
                    </div>
                    <div class="bg-stone-100 p-4 rounded-lg">
                        <p id="lbl-recall" class="text-stone-600 text-sm">بازیابی (Recall)</p>
                        <p id="metric-recall" class="text-2xl font-bold text-teal-800"></p>
                    </div>
                    <div class="bg-stone-100 p-4 rounded-lg">
                        <p id="lbl-f1" class="text-stone-600 text-sm">امتیاز F1</p>
                        <p id="metric-f1" class="text-2xl font-bold text-teal-800"></p>
                    </div>
                </div>

                <div class="max-w-md mx-auto">
                    <h4 id="cm-title" class="text-lg font-bold mb-4 text-center">ماتریس درهم‌ریختگی (Confusion Matrix)
                    </h4>
                    <div class="grid grid-cols-3 text-center text-sm">
                        <div></div>
                        <div id="cm-col-1" class="font-bold p-2 border-b-2 border-stone-300">پیش‌بینی: سالم</div>
                        <div id="cm-col-2" class="font-bold p-2 border-b-2 border-stone-300">پیش‌بینی: بیمار</div>

                        <div id="cm-row-1"
                            class="font-bold p-2 border-l-2 border-stone-300 flex items-center justify-center">واقعی:
                            سالم</div>
                        <div id="cm-tn"
                            class="p-4 bg-green-100 text-green-800 text-2xl font-bold rounded-tl-lg rtl:rounded-tr-lg">
                        </div>
                        <div id="cm-fp"
                            class="p-4 bg-red-100 text-red-800 text-2xl font-bold rounded-tr-lg rtl:rounded-tl-lg">
                        </div>

                        <div id="cm-row-2"
                            class="font-bold p-2 border-l-2 border-stone-300 flex items-center justify-center">واقعی:
                            بیمار</div>
                        <div id="cm-fn"
                            class="p-4 bg-red-100 text-red-800 text-2xl font-bold rounded-bl-lg rtl:rounded-br-lg">
                        </div>
                        <div id="cm-tp"
                            class="p-4 bg-green-100 text-green-800 text-2xl font-bold rounded-br-lg rtl:rounded-bl-lg">
                        </div>
                    </div>
                    <p id="cm-footnote" class="text-xs text-stone-500 mt-2 text-center">TN: سالم واقعی، FP: مثبت کاذب،
                        FN: منفی کاذب، TP: بیمار واقعی</p>
                </div>
            </div>
        </section>

    </main>

    <footer class="bg-white mt-16">
        <div class="max-w-7xl mx-auto py-4 px-4 sm:px-6 lg:px-8 text-center text-stone-500">
            <p id="footer-text">این اپلیکیشن بر اساس گزارش پروژه تشخیص بیماری قلبی ایجاد شده است.</p>
        </div>
    </footer>

    <script>
        // --- Translation Dictionary ---
        const translations = {
            fa: {
                title: "پروژه تشخیص بیماری قلبی",
                subtitle: "تحلیل نتایج با رویکرد ترکیبی خوشه‌بندی و طبقه‌بندی",
                introTitle: "مقدمه و هدف",
                introText: "این پروژه با هدف پیش‌بینی وجود یا عدم وجود بیماری قلبی در بیماران، بر اساس مجموعه‌ای از ویژگی‌های پزشکی و بالینی انجام می‌شود. رویکرد مورد استفاده در این پروژه، یک روش دو مرحله‌ای است که ابتدا با استفاده از تکنیک‌های یادگیری بدون نظارت (خوشه‌بندی) الگوهای پنهان در داده‌ها را کشف کرده و سپس از این الگوها به عنوان یک ویژگی جدید برای بهبود عملکرد مدل یادگیری با نظارت (طبقه‌بندی) استفاده می‌کند.",
                processTitle: "مراحل اجرایی پروژه",
                step1: "۱. پیش‌پردازش داده",
                step2: "۲. خوشه‌بندی (K-Means)",
                step3: "۳. مهندسی ویژگی",
                step4: "۴. طبقه‌بندی",
                clusterTitle: "تحلیل خوشه‌بندی",
                elbowTitle: "نمودار آرنج برای یافتن K بهینه",
                elbowDesc: "این نمودار برای یافتن تعداد بهینه خوشه‌ها (k) استفاده می‌شود. نقطه \"آرنج\" که در آن شیب نمودار به شدت کاهش می‌یابد، به عنوان k بهینه انتخاب شد که در این تحلیل برابر با ۳ است.",
                elbowX: "تعداد خوشه‌ها (k)",
                elbowY: "اینرسی",
                elbowLabel: "اینرسی (Inertia)",
                radarTitle: "مقایسه ویژگی‌های خوشه‌ها",
                radarDesc: "نمودار راداری زیر، میانگین ویژگی‌های مقیاس‌بندی شده برای هر خوشه را مقایسه می‌کند. این نمودار به ما کمک می‌کند تا \"شخصیت\" هر گروه از بیماران را درک کنیم.",
                cluster0: "خوشه ۰", cluster1: "خوشه ۱", cluster2: "خوشه ۲",
                classTitle: "نتایج طبقه‌بندی",
                classDesc: "برای مشاهده نتایج هر مدل، روی دکمه مربوطه کلیک کنید.",
                btnDT: "درخت تصمیم",
                btnSVM: "SVM",
                modelDT: "نتایج مدل: درخت تصمیم",
                modelSVM: "نتایج مدل: SVM",
                lblAcc: "دقت (Accuracy)",
                lblPrec: "صحت (Precision)",
                lblRec: "بازیابی (Recall)",
                lblF1: "امتیاز F1",
                cmTitle: "ماتریس درهم‌ریختگی (Confusion Matrix)",
                cmCol1: "پیش‌بینی: سالم",
                cmCol2: "پیش‌بینی: بیمار",
                cmRow1: "واقعی: سالم",
                cmRow2: "واقعی: بیمار",
                cmFoot: "TN: سالم واقعی، FP: مثبت کاذب، FN: منفی کاذب، TP: بیمار واقعی",
                footer: "این اپلیکیشن بر اساس گزارش پروژه تشخیص بیماری قلبی ایجاد شده است.",
                features: ['سن', 'جنسیت', 'نوع درد', 'فشار خون', 'کلسترول', 'قند خون', 'نوار قلب', 'ضربان قلب', 'آنژین', 'افت ST', 'شیب ST', 'عروق اصلی', 'تالاسمی']
            },
            en: {
                title: "Heart Disease Prediction Project",
                subtitle: "Result Analysis with Combined Clustering and Classification Approach",
                introTitle: "Introduction and Objective",
                introText: "This project aims to predict the presence or absence of heart disease in patients based on a set of medical and clinical features. The approach used is a two-step method that first discovers hidden patterns in the data using unsupervised learning techniques (clustering), and then uses these patterns as a new feature to improve the performance of the supervised learning model (classification).",
                processTitle: "Project Execution Steps",
                step1: "1. Data Preprocessing",
                step2: "2. Clustering (K-Means)",
                step3: "3. Feature Engineering",
                step4: "4. Classification",
                clusterTitle: "Clustering Analysis",
                elbowTitle: "Elbow Plot to Find Optimal K",
                elbowDesc: "This plot is used to find the optimal number of clusters (k). The 'elbow' point, where the slope of the plot sharply decreases, was selected as the optimal k, which is 3 in this analysis.",
                elbowX: "Number of Clusters (k)",
                elbowY: "Inertia",
                elbowLabel: "Inertia",
                radarTitle: "Comparison of Cluster Features",
                radarDesc: "The radar chart below compares the scaled feature means for each cluster. This chart helps us understand the 'personality' of each patient group.",
                cluster0: "Cluster 0", cluster1: "Cluster 1", cluster2: "Cluster 2",
                classTitle: "Classification Results",
                classDesc: "Click the respective button to view the results of each model.",
                btnDT: "Decision Tree",
                btnSVM: "SVM",
                modelDT: "Model Results: Decision Tree",
                modelSVM: "Model Results: SVM",
                lblAcc: "Accuracy",
                lblPrec: "Precision",
                lblRec: "Recall",
                lblF1: "F1 Score",
                cmTitle: "Confusion Matrix",
                cmCol1: "Predicted: Healthy",
                cmCol2: "Predicted: Sick",
                cmRow1: "Actual: Healthy",
                cmRow2: "Actual: Sick",
                cmFoot: "TN: True Negative, FP: False Positive, FN: False Negative, TP: True Positive",
                footer: "This application is based on the Heart Disease Prediction project report.",
                features: ['Age', 'Sex', 'CP Type', 'Resting BP', 'Chol', 'Fasting BS', 'Resting ECG', 'Max HR', 'Exercise Angina', 'ST Depression', 'ST Slope', 'Major Vessels', 'Thalassemia']
            }
        };

        // --- Raw Data ---
        const data = {
            elbow: {
                k: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                inertia: [13325, 10222, 9174, 8431, 7860, 7443, 7069, 6744, 6470, 6224]
            },
            clusters: {
                means: [
                    [-0.78, 0.73, 1.18, -0.42, -0.26, 0.06, 0.68, 0.67, 0.16, -0.48, 1.63, -0.48, -0.07], // Cluster 0
                    [0.69, 0.55, 1.38, 0.44, 0.06, 0.25, 0.41, -0.10, 0.24, -0.19, 1.46, -0.06, -0.73], // Cluster 1
                    [0.42, 0.78, 0.23, 0.15, 0.30, 0.17, 0.44, -0.79, 0.66, 0.82, 1.00, 0.70, 0.76]  // Cluster 2
                ]
            },
            classification: {
                decisionTree: {
                    accuracy: 0.9020,
                    precision: 0.8696,
                    recall: 0.9524,
                    f1: 0.9091,
                    confusionMatrix: { tn: 84, fp: 15, fn: 5, tp: 100 }
                },
                svm: {
                    accuracy: 0.7010,
                    precision: 1.0000,
                    recall: 0.4190,
                    f1: 0.5906,
                    confusionMatrix: { tn: 99, fp: 0, fn: 61, tp: 44 }
                }
            }
        };

        // --- Global Variables ---
        let currentLang = 'fa';
        let currentModel = 'decisionTree';
        let elbowChartInstance = null;
        let radarChartInstance = null;

        // --- Language Handling ---
        function setLanguage(lang) {
            currentLang = lang;
            document.documentElement.lang = lang;
            document.documentElement.dir = lang === 'fa' ? 'rtl' : 'ltr';

            // Update Font Family based on language
            document.body.style.fontFamily = lang === 'fa' ? "'Vazirmatn', 'Inter', sans-serif" : "'Inter', 'Vazirmatn', sans-serif";

            // Toggle active states on language buttons
            const btnFa = document.getElementById('lang-fa');
            const btnEn = document.getElementById('lang-en');
            if (lang === 'fa') {
                btnFa.className = "px-4 py-1 rounded-md text-sm font-bold bg-teal-600 text-white transition";
                btnEn.className = "px-4 py-1 rounded-md text-sm font-bold text-stone-600 hover:bg-stone-200 transition";
            } else {
                btnEn.className = "px-4 py-1 rounded-md text-sm font-bold bg-teal-600 text-white transition";
                btnFa.className = "px-4 py-1 rounded-md text-sm font-bold text-stone-600 hover:bg-stone-200 transition";
            }

            // Update all texts
            const t = translations[lang];
            document.getElementById('main-title').textContent = t.title;
            document.getElementById('sub-title').textContent = t.subtitle;

            document.getElementById('intro-title').textContent = t.introTitle;
            document.getElementById('intro-text').textContent = t.introText;

            document.getElementById('process-title').textContent = t.processTitle;
            document.getElementById('step-1').textContent = t.step1;
            document.getElementById('step-2').textContent = t.step2;
            document.getElementById('step-3').textContent = t.step3;
            document.getElementById('step-4').textContent = t.step4;

            document.getElementById('cluster-title').textContent = t.clusterTitle;
            document.getElementById('elbow-title').textContent = t.elbowTitle;
            document.getElementById('elbow-desc').textContent = t.elbowDesc;

            document.getElementById('radar-title').textContent = t.radarTitle;
            document.getElementById('radar-desc').textContent = t.radarDesc;

            document.getElementById('class-title').textContent = t.classTitle;
            document.getElementById('class-desc').textContent = t.classDesc;
            document.getElementById('btn-dt').textContent = t.btnDT;
            document.getElementById('btn-svm').textContent = t.btnSVM;

            document.getElementById('lbl-accuracy').textContent = t.lblAcc;
            document.getElementById('lbl-precision').textContent = t.lblPrec;
            document.getElementById('lbl-recall').textContent = t.lblRec;
            document.getElementById('lbl-f1').textContent = t.lblF1;

            document.getElementById('cm-title').textContent = t.cmTitle;
            document.getElementById('cm-col-1').textContent = t.cmCol1;
            document.getElementById('cm-col-2').textContent = t.cmCol2;
            document.getElementById('cm-row-1').textContent = t.cmRow1;
            document.getElementById('cm-row-2').textContent = t.cmRow2;
            document.getElementById('cm-footnote').textContent = t.cmFoot;

            document.getElementById('footer-text').textContent = t.footer;

            // Update charts and current model view
            renderCharts();
            updateDisplay(currentModel);
        }

        // --- Chart Rendering ---
        function renderCharts() {
            const t = translations[currentLang];

            // Destroy old instances if they exist
            if (elbowChartInstance) elbowChartInstance.destroy();
            if (radarChartInstance) radarChartInstance.destroy();

            // 1. Elbow Chart
            const elbowCtx = document.getElementById('elbowChart').getContext('2d');
            elbowChartInstance = new Chart(elbowCtx, {
                type: 'line',
                data: {
                    labels: data.elbow.k,
                    datasets: [{
                        label: t.elbowLabel,
                        data: data.elbow.inertia,
                        borderColor: 'rgb(13, 148, 136)',
                        backgroundColor: 'rgba(13, 148, 136, 0.1)',
                        tension: 0.1,
                        fill: true,
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: { title: { display: true, text: t.elbowX, font: { family: currentLang === 'fa' ? 'Vazirmatn' : 'Inter' } } },
                        y: { title: { display: true, text: t.elbowY, font: { family: currentLang === 'fa' ? 'Vazirmatn' : 'Inter' } } }
                    },
                    plugins: { legend: { labels: { font: { family: currentLang === 'fa' ? 'Vazirmatn' : 'Inter' } } } }
                }
            });

            // 2. Radar Chart
            const radarCtx = document.getElementById('clusterRadarChart').getContext('2d');
            radarChartInstance = new Chart(radarCtx, {
                type: 'radar',
                data: {
                    labels: t.features,
                    datasets: [
                        {
                            label: t.cluster0,
                            data: data.clusters.means[0],
                            borderColor: 'rgba(75, 192, 192, 1)',
                            backgroundColor: 'rgba(75, 192, 192, 0.2)',
                        },
                        {
                            label: t.cluster1,
                            data: data.clusters.means[1],
                            borderColor: 'rgba(255, 159, 64, 1)',
                            backgroundColor: 'rgba(255, 159, 64, 0.2)',
                        },
                        {
                            label: t.cluster2,
                            data: data.clusters.means[2],
                            borderColor: 'rgba(153, 102, 255, 1)',
                            backgroundColor: 'rgba(153, 102, 255, 0.2)',
                        }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        r: {
                            angleLines: { color: 'rgba(0, 0, 0, 0.1)' },
                            grid: { color: 'rgba(0, 0, 0, 0.1)' },
                            pointLabels: { font: { size: 10, family: currentLang === 'fa' ? 'Vazirmatn' : 'Inter' } },
                            ticks: { backdropColor: 'rgba(255, 255, 255, 0.75)', font: { family: currentLang === 'fa' ? 'Vazirmatn' : 'Inter' } }
                        }
                    },
                    plugins: { legend: { labels: { font: { family: currentLang === 'fa' ? 'Vazirmatn' : 'Inter' } } } }
                }
            });
        }

        // --- Classification Data Display ---
        const modelTitle = document.getElementById('model-title');
        const metricAccuracy = document.getElementById('metric-accuracy');
        const metricPrecision = document.getElementById('metric-precision');
        const metricRecall = document.getElementById('metric-recall');
        const metricF1 = document.getElementById('metric-f1');
        const cmTn = document.getElementById('cm-tn');
        const cmFp = document.getElementById('cm-fp');
        const cmFn = document.getElementById('cm-fn');
        const cmTp = document.getElementById('cm-tp');
        const btnDt = document.getElementById('btn-dt');
        const btnSvm = document.getElementById('btn-svm');

        function updateDisplay(modelKey) {
            currentModel = modelKey;
            const modelData = data.classification[modelKey];
            const t = translations[currentLang];

            modelTitle.textContent = modelKey === 'decisionTree' ? t.modelDT : t.modelSVM;
            metricAccuracy.textContent = modelData.accuracy.toFixed(4);
            metricPrecision.textContent = modelData.precision.toFixed(4);
            metricRecall.textContent = modelData.recall.toFixed(4);
            metricF1.textContent = modelData.f1.toFixed(4);
            cmTn.textContent = modelData.confusionMatrix.tn;
            cmFp.textContent = modelData.confusionMatrix.fp;
            cmFn.textContent = modelData.confusionMatrix.fn;
            cmTp.textContent = modelData.confusionMatrix.tp;

            if (modelKey === 'decisionTree') {
                btnDt.classList.add('bg-teal-600', 'text-white');
                btnDt.classList.remove('bg-white', 'text-teal-600');
                btnSvm.classList.add('bg-white', 'text-teal-600');
                btnSvm.classList.remove('bg-teal-600', 'text-white');
            } else {
                btnSvm.classList.add('bg-teal-600', 'text-white');
                btnSvm.classList.remove('bg-white', 'text-teal-600');
                btnDt.classList.add('bg-white', 'text-teal-600');
                btnDt.classList.remove('bg-teal-600', 'text-white');
            }
        }

        // --- Initialization ---
        document.addEventListener('DOMContentLoaded', () => {
            btnDt.addEventListener('click', () => updateDisplay('decisionTree'));
            btnSvm.addEventListener('click', () => updateDisplay('svm'));

            // Initialize with Persian
            setLanguage('fa');
        });
    </script>

</body>

</html>
