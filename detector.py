import pickle
import re
import pandas as pd
import numpy as np

class ReviewDetector:
    def __init__(self, model_path='model.pkl'):
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        self.incentivized_keywords = [
            'honest review', 'biased', 'unbiased', 'discounted price', 
            'free sample', 'received this product', 'in exchange for', 
            'promotion', 'complimentary', 'sent me this', 'disclosure',
            'sample provided', 'tester'
        ]
        self.incentive_pattern = re.compile('|'.join(self.incentivized_keywords), re.IGNORECASE)

    def _clean_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def predict(self, text, rating=5.0):
        """
        Analyzes a review text and rating.
        Returns a dict with classification, confidence, and flags.
        """
        cleaned = self._clean_text(text)
        
        # 1. Supervised CG vs OR prediction
        prob = self.model.predict_proba([cleaned])[0]
        cg_idx = list(self.model.classes_).index('CG')
        cg_prob = prob[cg_idx]
        
        is_synthetic = cg_prob > 0.5
        
        # 2. Advanced Heuristics
        # Incentive check
        has_incentive_keywords = bool(self.incentive_pattern.search(text))
        
        # Repetition check (simple word ratio)
        words = text.lower().split()
        unique_words = set(words)
        repetition_ratio = 1.0 - (len(unique_words) / len(words)) if len(words) > 5 else 0
        
        # Caps ratio
        caps_ratio = sum(1 for c in text if c.isupper()) / len(text) if len(text) > 0 else 0
        
        # URL detection
        has_url = bool(re.search(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text))
        
        # 3. Decision Logic for "Suspicious Human"
        # Even if not flagged as Synthetic, high repetition or caps or URLs make it suspicious
        metadata_fraud_risk = False
        if repetition_ratio > 0.5 or caps_ratio > 0.5 or has_url:
            metadata_fraud_risk = True

        is_suspicious_human = (not is_synthetic) and (has_incentive_keywords or metadata_fraud_risk)
        
        # Final Category and Score
        if is_synthetic:
            category = "Synthetic (CG)"
            confidence = cg_prob
            label = "Fraudulent"
        elif is_suspicious_human:
            category = "Suspicious Human"
            # Boost confidence if multiple risk factors match
            risk_factors = sum([has_incentive_keywords, repetition_ratio > 0.5, caps_ratio > 0.5, has_url])
            confidence = min(0.7 + (0.1 * risk_factors), 0.95)
            label = "Suspicious"
        else:
            category = "Genuine"
            confidence = 1 - cg_prob
            label = "Genuine"
            
        return {
            "category": category,
            "label": label,
            "confidence": float(confidence),
            "synthetic_score": float(cg_prob),
            "is_incentivized": has_incentive_keywords,
            "repetition_ratio": float(repetition_ratio),
            "caps_ratio": float(caps_ratio),
            "has_url": has_url,
            "text": text
        }

    def analyze_batch(self, df):
        """
        Analyzes a dataframe of reviews.
        df must have 'text_' and 'rating' columns.
        """
        results = []
        for _, row in df.iterrows():
            res = self.predict(row['text_'], row['rating'])
            results.append(res)
        
        res_df = pd.DataFrame(results)
        return res_df

if __name__ == "__main__":
    detector = ReviewDetector()
    sample = "I received this product for free in exchange for an honest review. It works great!"
    print(detector.predict(sample))
    
    sample2 = "Love this! Well made, sturdy, and very comfortable."
    print(detector.predict(sample2))
