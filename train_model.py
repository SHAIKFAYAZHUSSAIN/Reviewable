import pandas as pd
import numpy as np
import pickle
import json
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove special characters and numbers (optional, keeping some might help CG detection)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_heuristic_features(df):
    """
    Extract features that might help identify 'Suspicious Human' (Incentivized) reviews.
    Even though these are not part of the supervised CG/OR training, they will be used for the heuristic flag.
    """
    # 1. Subjective/Linguistic patterns
    df['text_len'] = df['text_'].str.len()
    df['word_count'] = df['text_'].str.split().str.len()
    
    # 2. Key phrases often found in incentivized reviews
    incentivized_keywords = [
        'honest review', 'biased', 'unbiased', 'discounted price', 
        'free sample', 'received this product', 'in exchange for', 
        'promotion', 'complimentary', 'sent me this'
    ]
    
    pattern = '|'.join(incentivized_keywords)
    df['has_incentive_keywords'] = df['text_'].str.lower().str.contains(pattern).astype(int)
    
    # 3. Rating Extremeness
    df['is_extreme_rating'] = df['rating'].apply(lambda x: 1 if x == 5.0 or x == 1.0 else 0)
    
    return df

def train_model(file_path):
    print("Loading data...")
    df = pd.read_csv(file_path)
    
    # Remove rows with empty text
    df = df.dropna(subset=['text_'])
    
    print("Extracting heuristic features...")
    df = extract_heuristic_features(df)
    
    print("Preprocessing text...")
    df['cleaned_text'] = df['text_'].apply(clean_text)
    
    # Stratified split based on label (CG vs OR)
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df['cleaned_text'], df['label'], test_size=0.2, stratify=df['label'], random_state=42
    )
    
    print("Training CG vs OR Classifier...")
    # Pipeline: TF-IDF -> Logistic Regression
    # N-grams (1, 2) can help capture phrases
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words='english')),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))
    ])
    
    pipeline.fit(X_train_text, y_train)
    
    print("Evaluating model...")
    y_pred = pipeline.predict(X_test_text)
    
    report = classification_report(y_test, y_pred, output_dict=True)
    f1 = f1_score(y_test, y_pred, pos_label='CG') # CG is the focus
    precision = precision_score(y_test, y_pred, pos_label='CG')
    recall = recall_score(y_test, y_pred, pos_label='CG')
    
    print(f"F1 Score (CG): {f1:.4f}")
    print(f"Precision (CG): {precision:.4f}")
    print(f"Recall (CG): {recall:.4f}")
    
    # Save the model
    with open('model.pkl', 'wb') as f:
        pickle.dump(pipeline, f)
    
    # Save metrics
    metrics = {
        'f1_score_cg': f1,
        'precision_cg': precision,
        'recall_cg': recall,
        'full_report': report
    }
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print("Model and metrics saved.")
    return pipeline

if __name__ == "__main__":
    train_model(r'c:\Users\sfaya\Documents\Anti\fake reviews dataset.csv')
