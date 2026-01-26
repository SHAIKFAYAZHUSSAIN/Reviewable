from detector import ReviewDetector
detector = ReviewDetector()
test_cases = [
    ("CG-like", "I love this product. I love the look and feel of this pillow. Very pretty.", 5.0),
    ("Human", "The fabric is rough, but it fits perfectly.", 4.0),
    ("Incentivized", "I received this for free in exchange for an honest review.", 5.0),
    ("Short", "Good.", 5.0)
]
for name, text, rating in test_cases:
    res = detector.predict(text, rating)
    print(f"{name}: {res['category']} | {res['label']} | {res['confidence']:.2f}")
