import os
import sys
import pytest

# Add the project root to python path to import src
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from src.preprocessing import clean_text
from src.model import InvoiceClassifier

def test_clean_text():
    # Test lowercasing
    assert clean_text("AWS CLOUD BILL") == "aws cloud bill"
    # Test special characters removal (keep alphanumeric, space, hyphens, and slashes)
    assert clean_text("Blue Dart courier, charges & fees!") == "blue dart courier charges fees"
    # Test multiple spaces
    assert clean_text("  extra   spaces  here  ") == "extra spaces here"
    # Test numeric values and slashes/dashes
    assert clean_text("Invoice #1234/XYZ - Delivery") == "invoice 1234/xyz - delivery"
    # Test non-string input
    assert clean_text(None) == ""

def test_model_training_and_prediction(tmp_path):
    texts = [
        "AWS monthly cloud hosting bill",
        "Google Cloud Platform GCP infrastructure hosting",
        "Blue Dart courier charges for warehouse delivery",
        "FedEx international shipping fees",
        "Printer paper and ink cartridges",
        "Office stationery, pens, and notebooks"
    ]
    labels = [
        "Cloud/Software",
        "Cloud/Software",
        "Logistics",
        "Logistics",
        "Office Supplies",
        "Office Supplies"
    ]
    
    # Train model
    classifier = InvoiceClassifier()
    classifier.train(texts, labels)
    
    # Predict
    test_texts = [
        "AWS cloud hosting",
        "DHL shipping charges",
        "stationery and pens for office"
    ]
    predictions = classifier.predict(test_texts)
    
    assert len(predictions) == 3
    assert predictions[0] == "Cloud/Software"
    assert predictions[1] == "Logistics"
    assert predictions[2] == "Office Supplies"
    
    # Probabilities / confidence score
    probs = classifier.predict_proba(test_texts)
    assert len(probs) == 3
    for p in probs:
        assert set(p.keys()) == {"Cloud/Software", "Logistics", "Office Supplies"}
        assert sum(p.values()) == pytest.approx(1.0)
        
    # Save and load model
    model_file = os.path.join(tmp_path, "test_model.joblib")
    classifier.save(model_file)
    assert os.path.exists(model_file)
    
    loaded_classifier = InvoiceClassifier.load(model_file)
    loaded_predictions = loaded_classifier.predict(test_texts)
    assert loaded_predictions == predictions
