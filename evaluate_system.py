import json
import pandas as pd
from detector import ReviewDetector
from chatbot import ReviewChatbot
import pickle
from sklearn.metrics import classification_report, confusion_matrix

def run_evaluation():
    print("=== Phase 1: Model Metrics Verification ===")
    with open('metrics.json', 'r') as f:
        metrics = json.load(f)
    print(f"CG Detection F1-Score: {metrics['f1_score_cg']:.4f}")
    print(f"CG Detection Precision: {metrics['precision_cg']:.4f}")
    if metrics['f1_score_cg'] >= 0.80:
        print("[PASS] F1-Score requirement met.")
    else:
        print("[FAIL] F1-Score requirement NOT met.")

    print("\n=== Phase 2: Edge Case Testing ===")
    detector = ReviewDetector()
    
    test_cases = [
        {
            "name": "Classic CG-like (Repetitive)",
            "text": "I love this product. I love the look and feel of this pillow. Very pretty.",
            "rating": 5.0,
            "expected_label": "Fraudulent" # Likely CG in this dataset
        },
        {
            "name": "Natural Human Review",
            "text": "The fabric is a bit rougher than I expected, but it fits the chair perfectly and the color is exactly as shown in the photos.",
            "rating": 4.0,
            "expected_label": "Genuine"
        },
        {
            "name": "Incentivized Human Review",
            "text": "I received this discounted product in exchange for my honest review. The packaging was good and it works well.",
            "rating": 5.0,
            "expected_label": "Suspicious" # Should be flag as Suspicious Human
        },
        {
            "name": "Short/Low Confidence Review",
            "text": "Good.",
            "rating": 5.0,
            "expected_label": "Genuine" # Might be low confidence
        }
    ]

    for case in test_cases:
        res = detector.predict(case['text'], case['rating'])
        print(f"Test Case: {case['name']}")
        print(f"  Result Category: {res['category']}")
        print(f"  Result Label: {res['label']}")
        print(f"  Confidence: {res['confidence']:.2f}")

    print("\n=== Phase 3: Chatbot Retrieval Testing ===")
    bot = ReviewChatbot()
    queries = ["pillow", "kitchen quality", "broken"]
    for q in queries:
        print(f"Query: '{q}'")
        response = bot.ask(q)
        print(f"Bot Response (Snippet):\n{response[:200]}...\n")

    print("\n=== Phase 4: Corrected Rating Logic Verification ===")
    with open('dashboard_data.json', 'r') as f:
        db_data = json.load(f)
    stats = db_data['stats']
    print(f"Original Avg Rating: {stats['original_avg_rating']}")
    print(f"Corrected Avg Rating: {stats['corrected_avg_rating']}")
    if stats['corrected_avg_rating'] != "N/A":
        diff = stats['original_avg_rating'] - stats['corrected_avg_rating']
        print(f"Rating Shift: {diff:.2f}")

if __name__ == "__main__":
    run_evaluation()
