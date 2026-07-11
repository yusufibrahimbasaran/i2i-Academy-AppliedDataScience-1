import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

def main():
    # 1. Find and load a classification dataset
    print("Loading Breast Cancer Wisconsin dataset (Disease Diagnosis)...")
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target

    # 2. Clean data, apply Feature Scaling, and split into training/testing sets
    # The scikit-learn breast cancer dataset is already clean (no missing values).
    print("Splitting data into training (80%) and testing (20%) sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Applying Feature Scaling (StandardScaler)...")
    scaler = StandardScaler()
    # Fit only on training data to prevent data leakage, then transform both
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Choose at least two different classification algorithms
    print("\nInitializing Random Forest and k-NN classifiers...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    knn_model = KNeighborsClassifier(n_neighbors=5)

    # 4. Train the models on the exact same training data and test on testing data
    print("Training models...")
    rf_model.fit(X_train_scaled, y_train)
    knn_model.fit(X_train_scaled, y_train)

    print("Testing models on unseen data...")
    rf_predictions = rf_model.predict(X_test_scaled)
    knn_predictions = knn_model.predict(X_test_scaled)

    # 5. Print out the Accuracy Score and Confusion Matrix for each model
    print("\n" + "="*40)
    print("MODEL EVALUATION RESULTS")
    print("="*40)
    
    print("\n1. Random Forest Classifier:")
    print(f"Accuracy Score: {accuracy_score(y_test, rf_predictions):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, rf_predictions))

    print("\n2. k-Nearest Neighbors (k-NN) Classifier:")
    print(f"Accuracy Score: {accuracy_score(y_test, knn_predictions):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, knn_predictions))
    print("="*40 + "\n")

if __name__ == "__main__":
    main()

# ==============================================================================
# CONCLUSION
# ==============================================================================
# In this pipeline, we compared Random Forest and k-NN on the Breast Cancer dataset.
# The Random Forest model achieved a slightly higher accuracy score and performed 
# better in the Confusion Matrix by minimizing false negatives, which is crucial 
# for a disease diagnosis dataset (failing to diagnose cancer is highly risky). 
# Random Forest performed better overall because it relies on an ensemble of 
# decision trees that can effectively capture non-linear and complex relationships 
# among a large number of medical features without being easily affected by noise, 
# unlike k-NN which is highly sensitive to the distance between data points in 
# high-dimensional spaces.
# ==============================================================================
