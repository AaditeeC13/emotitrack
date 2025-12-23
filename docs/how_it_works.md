# How EmotiTrack's AI Works

## Step-by-Step Process:

1. **User writes journal entry**
   Example: "I'm feeling anxious about exams"

2. **Tokenization**
   Text → Numbers: [101, 2003, 4302, 10144, ...]

3. **Model Processing**
   Numbers → AI layers → Emotion probabilities

4. **Output**
   {
     'emotion': 'fear',
     'confidence': 0.87,
     'all_emotions': {'fear': 0.87, 'sadness': 0.08, ...}
   }

## The Model: DistilBERT

- **Type**: Transformer-based neural network
- **Training**: Fine-tuned on 58,000 emotion-labeled texts
- **Emotions**: anger, disgust, fear, joy, neutral, sadness, surprise
- **Accuracy**: ~85-90% on test data

## Why It Works:

The model learned patterns like:
- "anxious" → usually indicates fear/stress
- "amazing day" → usually indicates joy
- Context matters: "I'm dying" (laughing) vs "I'm dying" (serious)