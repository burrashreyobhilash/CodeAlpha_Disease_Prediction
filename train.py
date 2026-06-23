import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

def main():
    print("--------------------------------------------------")
    print("Initializing Disease Prediction Model Pipeline")
    print("--------------------------------------------------")
    
    # 1. Load Breast Cancer Dataset
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target # 0 = malignant (cancerous), 1 = benign (healthy/non-cancerous)
    
    print(f"Dataset loaded. Total samples: {X.shape[0]} with {X.shape[1]} biological features.")
    
    # 2. Split train/test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Calculate feature means to use as defaults in the web app
    feature_means = X_train.mean().to_dict()
    
    # 3. Fit StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Train SVM Classifier (Kernel: RBF)
    svm_model = SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
    svm_model.fit(X_train_scaled, y_train)
    svm_preds = svm_model.predict(X_test_scaled)
    svm_acc = accuracy_score(y_test, svm_preds)
    
    # 5. Train Random Forest Classifier
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train) # Random Forest doesn't strictly need scaling
    rf_preds = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)
    
    print("\n--- Model Comparison ---")
    print(f"SVM (with Scaling) Accuracy: {svm_acc * 100:.2f}%")
    print(f"Random Forest Accuracy:       {rf_acc * 100:.2f}%")
    
    # Save the best model
    # Note: If SVM is chosen, we must save the scaler. If RF is chosen, scaler is optional.
    # We will save SVM as it's highly robust on this clinical dataset.
    best_model = None
    model_name = ""
    
    if svm_acc >= rf_acc:
        best_model = svm_model
        model_name = "Support Vector Machine (SVM)"
        use_scaling = True
        test_preds = svm_preds
        test_acc = svm_acc
    else:
        best_model = rf_model
        model_name = "Random Forest"
        use_scaling = False
        test_preds = rf_preds
        test_acc = rf_acc
        
    print(f"\nSelecting best model: {model_name}")
    print("\n================== EVALUATION REPORT ==================")
    print(f"Best Model Accuracy: {test_acc * 100:.2f}%")
    print("--------------------------------------------------")
    # In breast cancer target: 0 = Malignant, 1 = Benign
    print(classification_report(y_test, test_preds, target_names=['Malignant (Cancerous)', 'Benign (Non-Cancerous)']))
    print("==================================================")
    
    # Save package
    model_package = {
        'model': best_model,
        'scaler': scaler if use_scaling else None,
        'model_name': model_name,
        'use_scaling': use_scaling,
        'feature_names': list(data.feature_names),
        'feature_means': feature_means,
        'accuracy': test_acc
    }
    
    model_filename = 'disease_prediction_model.joblib'
    joblib.dump(model_package, model_filename)
    print(f"\n✅ Disease Prediction model pipeline saved as '{model_filename}'")

if __name__ == "__main__":
    main()
