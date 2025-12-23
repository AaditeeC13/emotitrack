# emotion_classifier.py
# Core ML model for emotion detection from journal entries

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, List
import numpy as np

class EmotionClassifier:
    """
    Emotion detection model using DistilBERT fine-tuned on GoEmotions dataset
    Detects 7 emotions: joy, sadness, anger, fear, surprise, disgust, neutral
    """
    
    def __init__(self, model_name: str = "j-hartmann/emotion-english-distilroberta-base"):
        """
        Initialize the emotion classifier
        
        Args:
            model_name: Hugging Face model identifier
        """
        print("Loading emotion detection model...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        # Emotion labels
        self.emotions = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
        print(f"Model loaded successfully on {self.device}")
    
    def predict_emotion(self, text: str) -> Dict:
        """
        Predict emotion from text with confidence scores
        
        Args:
            text: Journal entry text
            
        Returns:
            Dictionary with emotion, confidence, and all probabilities
        """
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
            probabilities = probabilities.cpu().numpy()[0]
        
        # Get top emotion
        top_emotion_idx = np.argmax(probabilities)
        top_emotion = self.emotions[top_emotion_idx]
        confidence = float(probabilities[top_emotion_idx])
        
        # Create probability distribution
        emotion_scores = {
            emotion: float(prob) 
            for emotion, prob in zip(self.emotions, probabilities)
        }
        
        return {
            'emotion': top_emotion,
            'confidence': confidence,
            'all_emotions': emotion_scores,
            'is_negative': top_emotion in ['anger', 'disgust', 'fear', 'sadness'],
            'intensity': self._calculate_intensity(confidence)
        }
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Predict emotions for multiple texts
        
        Args:
            texts: List of journal entries
            
        Returns:
            List of emotion predictions
        """
        return [self.predict_emotion(text) for text in texts]
    
    def _calculate_intensity(self, confidence: float) -> str:
        """Calculate emotion intensity based on confidence"""
        if confidence >= 0.8:
            return "high"
        elif confidence >= 0.6:
            return "medium"
        else:
            return "low"
    
    def get_mood_trend(self, emotions: List[str], window: int = 7) -> Dict:
        """
        Analyze mood trend over time
        
        Args:
            emotions: List of detected emotions over time
            window: Number of days to analyze
            
        Returns:
            Trend analysis with insights
        """
        recent_emotions = emotions[-window:]
        
        # Count negative emotions
        negative_count = sum(
            1 for e in recent_emotions 
            if e in ['anger', 'disgust', 'fear', 'sadness']
        )
        
        negative_ratio = negative_count / len(recent_emotions) if recent_emotions else 0
        
        # Determine trend
        if negative_ratio >= 0.7:
            trend = "concerning"
            message = "We've noticed you've been experiencing difficult emotions frequently. Consider reaching out to a mental health professional."
        elif negative_ratio >= 0.5:
            trend = "declining"
            message = "Your mood has been lower than usual. Self-care activities might help."
        elif negative_ratio <= 0.3:
            trend = "positive"
            message = "Your emotional wellbeing seems stable. Keep up the good work!"
        else:
            trend = "neutral"
            message = "Your mood appears balanced with natural ups and downs."
        
        return {
            'trend': trend,
            'negative_ratio': negative_ratio,
            'message': message,
            'suggestion': self._get_suggestion(trend)
        }
    
    def _get_suggestion(self, trend: str) -> str:
        """Get personalized suggestion based on trend"""
        suggestions = {
            'concerning': "Consider: talking to a counselor, practicing daily meditation, or reaching out to trusted friends.",
            'declining': "Try: journaling more frequently, exercise, spending time in nature, or engaging in hobbies you enjoy.",
            'neutral': "Maintain: your current self-care routine and stay mindful of your emotions.",
            'positive': "Keep: doing what's working! Share your strategies with others who might benefit."
        }
        return suggestions.get(trend, "Stay mindful of your emotional wellbeing.")


# Example usage and testing
if __name__ == "__main__":
    # Initialize classifier
    classifier = EmotionClassifier()
    
    # Test cases
    test_entries = [
        "I'm so happy today! Got a job offer and celebrated with friends.",
        "Feeling really anxious about my exams tomorrow. Can't stop worrying.",
        "Everything feels pointless. I don't want to do anything anymore.",
        "Just a normal day. Nothing special happened."
    ]
    
    print("\n" + "="*60)
    print("EMOTION DETECTION DEMO")
    print("="*60)
    
    for i, entry in enumerate(test_entries, 1):
        print(f"\nEntry {i}: {entry[:50]}...")
        result = classifier.predict_emotion(entry)
        print(f"Emotion: {result['emotion'].upper()}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Intensity: {result['intensity']}")
        print(f"Negative emotion: {result['is_negative']}")
        print("\nAll emotion scores:")
        for emotion, score in sorted(result['all_emotions'].items(), 
                                     key=lambda x: x[1], reverse=True):
            print(f"  {emotion}: {score:.2%}")
    
    # Test mood trend
    print("\n" + "="*60)
    print("MOOD TREND ANALYSIS")
    print("="*60)
    
    sample_emotions = ['joy', 'joy', 'sadness', 'fear', 'sadness', 'anger', 'sadness']
    trend = classifier.get_mood_trend(sample_emotions)
    print(f"\nTrend: {trend['trend'].upper()}")
    print(f"Negative emotion ratio: {trend['negative_ratio']:.2%}")
    print(f"Message: {trend['message']}")
    print(f"Suggestion: {trend['suggestion']}")