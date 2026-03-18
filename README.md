# Parkinson's Disease Detection using Machine Learning

##  Project Overview

This project focuses on detecting Parkinson’s disease using machine learning algorithms based on biomedical voice measurements. The goal is to classify whether a person is affected by Parkinson’s disease or not.

The dataset contains multiple voice-related features that help identify patterns associated with the disease.

---

##  Dataset Information

* The dataset includes biomedical voice measurements.
* Each row represents a patient.
* Features include various frequency and amplitude-based attributes.
* The target variable is:

  * **1 → Parkinson’s Disease**
  * **0 → Healthy**

---

##  Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Seaborn
* Matplotlib

---

##  Machine Learning Models Used

The following models were implemented and compared:

* Support Vector Machine (SVM)
* Random Forest Classifier
* Gradient Boosting Classifier

---

##  Project Workflow

1. **Data Loading**

   * Loaded dataset using Pandas

2. **Data Exploration**

   * Checked dataset shape, structure, and missing values
   * Used `.head()`, `.info()`, `.describe()`

3. **Data Preprocessing**

   * Removed unnecessary columns
   * Separated features (X) and target (Y)

4. **Train-Test Split**

   * Split dataset into training and testing sets

5. **Feature Scaling**

   * Applied StandardScaler for normalization

6. **Model Training**

   * Trained SVM, Random Forest, and Gradient Boosting models

7. **Model Evaluation**

   * Evaluated models using:

     * Accuracy
     * F1 Score
     * Confusion Matrix

8. **Visualization**

   * Used heatmaps to visualize confusion matrices

9. **Comparative Analysis**

   * Compared models across different test sizes
   * Selected the best-performing model

---

## 📈 Results

| Model             | Accuracy | F1 Score |
| ----------------- | -------- | -------- |
| SVM               | 0.89     | 0.82     |
| Random Forest     | 0.88     | 0.77     |
| Gradient Boosting | **0.91** | **0.81** |

✅ **Gradient Boosting performed the best overall**

---

## 📊 Confusion Matrix Visualization

Confusion matrices were visualized using seaborn heatmaps to better understand model performance.

---

##  How to Run the Project

### Step 1: Install dependencies

```
pip install -r requirements.txt
```

### Step 2: Run the project

```
python main.py
```

---

##  Key Learnings

* Understanding of machine learning workflow
* Hands-on experience with multiple ML algorithms
* Importance of evaluation metrics beyond accuracy
* Model comparison and selection
* Data preprocessing and feature scaling

---

##  Future Improvements

* Hyperparameter tuning
* Use of advanced models like XGBoost
* Deployment using Streamlit or Flask

---

## 👤 Author

Mashal Khan

---

##  Conclusion

This project demonstrates the use of machine learning techniques to solve a real-world healthcare problem and highlights the importance of comparing multiple models to achieve the best performance.
