# 🤖 AI for Fair Recruitment – Machine Learning Project

## 📌 Project Overview
This project focuses on building an **AI-based Fair Recruitment System** that helps organizations make unbiased and data-driven hiring decisions.  
The goal is to **reduce human bias, improve transparency, and provide equal opportunity** to all candidates.

The system evaluates candidates using multiple performance-based features (skills, test scores, experience, etc.) and predicts the hiring decision fairly.

---

## 🧠 Key Features
- ✔️ Machine Learning model for unbiased candidate selection  
- ✔️ Tested multiple classification models  
- ✔️ **K-Nearest Neighbors (KNN)** selected as the best model  
- ✔️ Cleaned, balanced, and preprocessed dataset  
- ✔️ Fairness ensured by low correlation of demographic features  
- ✔️ Deployed using **Flask**  
- ✔️ Visualizations included (heatmap, boxplots)  

---

## 📂 Technologies Used
- Python  
- Pandas, NumPy  
- Scikit-Learn  
- Matplotlib, Seaborn  
- Flask  
- Jupyter Notebook  

---

## 📊 Dataset Features
The dataset includes:
- Candidate demographics  
- Skills and test scores  
- Experience and qualification  
- Expected salary  
- Interview performance  
- Final hiring decision  

Bias-sensitive fields like **Gender, Age, Location** show near-zero correlation with Hiring Decision → ensuring fairness.

---

## 🔍 Model Development Process

### 1️⃣ Data Preprocessing
- Handling missing values  
- Removing duplicates  
- Encoding categorical variables  
- Scaling numerical features  
- Handling class imbalance using **SMOTE**

### 2️⃣ Model Testing
Tested multiple ML models including:
- Logistic Regression  
- Decision Tree  
- Random Forest  
- SVM  
- Naive Bayes  
- **K-Nearest Neighbors (best performing model)**  

### 3️⃣ Evaluation Metrics
- Accuracy  
- Precision  
- Recall  
- F1-Score  
- Confusion Matrix  

KNN performed best with stable accuracy and minimal overfitting.

---

## 🚀 Deployment
A simple **Flask web application** was created to:
- Input candidate data  
- Predict hiring decision  
- Provide a clean and user-friendly interface  

---

## 📈 Visualizations
The notebook includes:
- Correlation Heatmap  
- Boxplots of features  
- Distribution plots  

These help understand fairness, feature distribution, and model behavior.

---

## 🎯 Conclusion
This project proves that **AI can support fair, unbiased, and transparent hiring** by focusing on skill-based features rather than demographic attributes.  

The result is a **more ethical and efficient recruitment system**.

