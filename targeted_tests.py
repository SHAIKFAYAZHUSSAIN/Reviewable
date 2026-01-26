from detector import ReviewDetector
from chatbot import ReviewChatbot
import pandas as pd

def run_targeted_tests():
    detector = ReviewDetector()
    bot = ReviewChatbot()

    print("--- Targeted Detection Tests ---")
    fake_reviews = [
        # Synthetic-like
        ("Repetitive Bot", "Product is good. Product is good. Product is good. I like product.", 5.0),
        # Incentivized
        ("Disclosure", "Great item! I received this at a discount for my honest review.", 5.0),
        # Subtle manipulation (Highly positive, short)
        ("Suspicious Positive", "BEST EVER! MUST BUY! I love it so much. 5 stars.", 5.0),
        # Gibberish/Spam
        ("Spam", "Buy cheap watches at www.fake-site.com !!! Best deals 2024.", 1.0),
        # Genuine
        ("Genuine Detail", "The box arrived slightly dented, but the interior padding protected the ceramic bowl perfectly. The glaze has a slight imperfection on the bottom rim, but it's not visible when in use.", 4.0)
    ]

    for name, text, rating in fake_reviews:
        res = detector.predict(text, rating)
        print(f"[{name}]")
        print(f"  Text: {text[:50]}...")
        print(f"  Label: {res['label']} ({res['category']}) Confidence: {res['confidence']:.2f}")

    print("\n--- Chatbot Error Check ---")
    # Test a query that might return empty or weird data
    queries = ["nonexistentproduct", "", "!!!", "free sample"]
    for q in queries:
        resp = bot.ask(q)
        print(f"Query: '{q}' -> Response length: {len(resp)}")

if __name__ == "__main__":
    run_targeted_tests()
