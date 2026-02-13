# ML Assignment 2 — Classification Models

## Problem Statement

The objective is to build, evaluate, and compare **six machine learning classification models** on a single dataset, and deploy the results as an interactive **Streamlit web application**.

The models are trained on the **Breast Cancer Wisconsin (Diagnostic)** dataset and evaluated using six standard metrics: Accuracy, AUC, Precision, Recall, F1 Score, and Matthews Correlation Coefficient (MCC).

---

## Dataset Description

| Property | Value |
|---|---|
| **Name** | Breast Cancer Wisconsin (Diagnostic) |
| **Source** | [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)) |
| **Instances** | 569 |
| **Features** | 30 (all numeric — real-valued) |
| **Target** | Binary — Malignant (0) / Benign (1) |
| **Class Distribution** | Malignant: 212 (37.3%) · Benign: 357 (62.7%) |
| **Missing Values** | None |

**Features** are computed from a digitised image of a fine-needle aspirate (FNA) of a breast mass. They describe characteristics of the cell nuclei present in the image. Ten real-valued features are computed for each cell nucleus:

1. Radius  2. Texture  3. Perimeter  4. Area  5. Smoothness  6. Compactness  7. Concavity  8. Concave Points  9. Symmetry  10. Fractal Dimension

For each of the 10 features, the **mean**, **standard error**, and **worst (largest)** values are recorded, yielding **30 features** in total.

---

## Models Used

All six models were trained on an 80 / 20 stratified train-test split with `StandardScaler` feature standardisation.

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9123 | 0.9157 | 0.9559 | 0.9028 | 0.9286 | 0.8174 |
| KNN | 0.9561 | 0.9788 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| Naive Bayes | 0.9298 | 0.9868 | 0.9444 | 0.9444 | 0.9444 | 0.8492 |
| Random Forest (Ensemble) | 0.9561 | 0.9932 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| XGBoost (Ensemble) | 0.9561 | 0.9907 | 0.9467 | 0.9861 | 0.9660 | 0.9058 |

### Model Performance Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Achieves the **highest accuracy (98.25%)** and the **best AUC (0.9954)** among all models. Its precision and recall are perfectly balanced at 0.9861, resulting in the top MCC of 0.9623. This demonstrates that a well-regularised linear model is highly effective on this dataset, likely because the decision boundary between malignant and benign classes is approximately linear in the standardised feature space. |
| Decision Tree | Records the **lowest accuracy (91.23%)** and AUC (0.9157) of all six models. It shows higher precision (0.9559) but considerably lower recall (0.9028), meaning it misses more actual benign cases. The single-tree structure is prone to overfitting on training data and struggles to generalise, as reflected in the lowest MCC (0.8174). |
| KNN | Performs well with 95.61% accuracy and strong AUC (0.9788). Its recall of 0.9722 is among the highest, indicating it correctly identifies most benign cases. KNN benefits from the standardised feature space and the relatively compact cluster structure of this dataset. However, it is sensitive to the choice of *k* and the distance metric, and is computationally expensive at inference time compared to parametric models. |
| Naive Bayes | Achieves a moderate accuracy of 92.98% but a surprisingly high AUC of 0.9868, suggesting its probability estimates rank instances well even when the hard predictions are less accurate. The equal precision and recall (0.9444) indicate a balanced but lower-performing decision boundary. The conditional independence assumption is partially violated in this dataset (many features are derived from the same measurements), which explains the gap between ranking quality and classification accuracy. |
| Random Forest (Ensemble) | Matches KNN in accuracy (95.61%) and achieves a higher AUC (0.9932) by aggregating 200 decision trees to reduce variance. Precision (0.9589) and recall (0.9722) are well balanced. The ensemble approach successfully corrects the overfitting problem seen in the individual Decision Tree, demonstrating the power of bagging. Feature importance analysis from Random Forest can also provide interpretability. |
| XGBoost (Ensemble) | Also achieves 95.61% accuracy with the **highest recall (0.9861)** of any model, meaning it misses the fewest actual benign cases. Its AUC (0.9907) is the second-highest overall. Precision is slightly lower (0.9467) because it trades a small number of false positives for better sensitivity. XGBoost's gradient-boosted trees correct errors iteratively, making it robust on this dataset. Its overall MCC (0.9058) is competitive with the other top models. |

---

## Repository Structure

```
ML_Assignment-2/
│── app.py                    # Streamlit web application
│── requirements.txt          # Python dependencies
│── README.md                 # This file
│── model/
│   │── train_models.py       # Model training script
│   │── metrics.json          # Saved evaluation metrics
│   │── logistic_regression.pkl
│   │── decision_tree.pkl
│   │── k-nearest_neighbors.pkl
│   │── naive_bayes_gaussian.pkl
│   │── random_forest.pkl
│   │── xgboost.pkl
│   │── scaler.pkl
│   └── test_data.csv         # Sample test data for upload
```

---

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Run the training script
python model/train_models.py

# 3. Launch the Streamlit app
streamlit run app.py
```

---

## Streamlit App Features

| Feature | Description |
|---|---|
| **Dataset Overview** | View feature statistics, class distribution, and sample data |
| **Model Comparison** | Side-by-side metrics table and grouped bar chart for all 6 models |
| **Model Details** | Select any model to see its confusion matrix and classification report |
| **CSV Upload & Predict** | Upload custom test data (CSV) and get real-time predictions |

---

## Live App

🔗 **Streamlit App**: *https://ml-assignment-2025aa05610.streamlit.app/*

---

## Technologies Used

- Python 3.10+
- Streamlit
- Scikit-learn
- XGBoost
- Pandas, NumPy
- Matplotlib, Seaborn

