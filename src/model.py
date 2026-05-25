import os
import joblib
from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.preprocessing import clean_text

class InvoiceClassifier:
    """
    A text classification model for invoice expense categories.
    Combines TF-IDF vectorization with a Logistic Regression classifier.
    """
    def __init__(self):
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True
            )),
            ('clf', LogisticRegression(
                C=1.0,
                class_weight='balanced',
                random_state=42,
                max_iter=1000
            ))
        ])
        self.classes_ = None

    def train(self, texts: List[str], labels: List[str]) -> None:
        """
        Preprocesses and fits the model pipeline to the training data.
        """
        cleaned_texts = [clean_text(t) for t in texts]
        self.pipeline.fit(cleaned_texts, labels)
        self.classes_ = self.pipeline.named_steps['clf'].classes_

    def predict(self, texts: List[str]) -> List[str]:
        """
        Predicts the category for a list of input texts.
        """
        cleaned_texts = [clean_text(t) for t in texts]
        return list(self.pipeline.predict(cleaned_texts))

    def predict_proba(self, texts: List[str]) -> List[Dict[str, float]]:
        """
        Returns prediction probabilities (confidence scores) for each category.
        """
        cleaned_texts = [clean_text(t) for t in texts]
        probs = self.pipeline.predict_proba(cleaned_texts)
        classes = self.pipeline.named_steps['clf'].classes_
        
        results = []
        for prob in probs:
            # Map each class name to its probability
            class_probs = {str(clf_name): float(p) for clf_name, p in zip(classes, prob)}
            results.append(class_probs)
        return results

    def save(self, filepath: str) -> None:
        """
        Serializes the trained pipeline model using joblib.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.pipeline, filepath)

    @classmethod
    def load(cls, filepath: str) -> 'InvoiceClassifier':
        """
        Loads a serialized model pipeline.
        """
        classifier = cls()
        classifier.pipeline = joblib.load(filepath)
        classifier.classes_ = classifier.pipeline.named_steps['clf'].classes_
        return classifier
