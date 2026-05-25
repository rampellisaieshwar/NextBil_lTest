import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Add the project root to python path to import src
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from src.model import InvoiceClassifier

def main():
    print("=" * 60)
    print("                 Invoice Classifier Training Script")
    print("=" * 60)
    
    data_path = os.path.join(project_root, "data", "sample_data.csv")
    model_path = os.path.join(project_root, "models", "invoice_classifier.joblib")
    
    if not os.path.exists(data_path):
        print(f"Error: Sample data file not found at: {data_path}")
        sys.exit(1)
        
    # Load dataset
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} samples from {data_path}")
    print("\nCategory distribution:")
    print(df['category'].value_counts())
    print("-" * 60)
    
    # Split into train and test sets to evaluate performance
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'].tolist(),
        df['category'].tolist(),
        test_size=0.2,
        random_state=42,
        stratify=df['category'].tolist()
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Testing set size:  {len(X_test)}")
    print("\nTraining validation model...")
    
    # Initialize and train classifier
    classifier = InvoiceClassifier()
    classifier.train(X_train, y_train)
    
    # Predict and evaluate
    y_pred = classifier.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nValidation Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("-" * 60)
    
    # Retrain on the ENTIRE dataset for production deployment
    print("Retraining model on full dataset for production...")
    full_classifier = InvoiceClassifier()
    full_classifier.train(df['text'].tolist(), df['category'].tolist())
    
    # Save the model
    print(f"Saving model to {model_path}...")
    full_classifier.save(model_path)
    print("\nTraining completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
