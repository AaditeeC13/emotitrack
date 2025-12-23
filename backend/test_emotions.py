from emotion_classifier import EmotionClassifier

# Initialize the classifier
print("Loading model...")
classifier = EmotionClassifier()
print("Model loaded!\n")

# Test with your own entries
my_entries = [
    "I had an amazing day today!",
    "Feeling really stressed about my B.Tech project",
    "Just a normal day, nothing special",
    "I hope tomorrow turns out good. It's all so dark",
    # Add your own here!
]

for entry in my_entries:
    print(f"Entry: {entry}")
    result = classifier.predict_emotion(entry)
    print(f"  → Emotion: {result['emotion']}")
    print(f"  → Confidence: {result['confidence']:.1%}")
    print(f"  → Intensity: {result['intensity']}")
    print()