# 🧠 EmotiTrack - AI-Powered Mental Wellness Analyzer

**An intelligent journal app that analyzes your emotions using state-of-the-art NLP**

![Python](https://img.shields.io/badge/Python-3.11-blue)
![ML](https://img.shields.io/badge/ML-NLP-green)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

## 📌 Overview

EmotiTrack uses a fine-tuned DistilBERT model to detect emotions from journal entries and provides personalized mental wellness insights.

## 🎯 Features (Week 1)

- ✅ Emotion detection (7 emotions)
- ✅ Confidence scoring
- ✅ User authentication
- ✅ Journal entry storage
- 🚧 Mood trend analysis (coming Week 3)
- 🚧 Frontend interface (coming Week 4)

## 🧪 Tech Stack

- **ML**: Transformers (DistilBERT), PyTorch
- **Backend**: Flask, SQLAlchemy
- **Database**: SQLite
- **Auth**: JWT

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- 1GB+ free space

### Installation

\`\`\`bash
# Clone repository
git clone https://github.com/yourusername/emotitrack.git
cd emotitrack

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
cd backend
pip install -r requirements.txt

# Run the API
python app.py
\`\`\`

API will be available at: `http://localhost:5000`

## 📊 Model Performance

- **Model**: j-hartmann/emotion-english-distilroberta-base
- **Emotions**: anger, disgust, fear, joy, neutral, sadness, surprise
- **Accuracy**: ~85-90%
- **Response Time**: <500ms

## 🧪 Testing

\`\`\`bash
# Test emotion classifier
python emotion_classifier.py

# Test with your own text
python test_emotions.py
\`\`\`

## 📖 API Endpoints

### Authentication
- `POST /api/auth/signup` - Create account
- `POST /api/auth/login` - Login

### Journal
- `POST /api/journal/entries` - Create entry (requires auth)
- `GET /api/journal/entries` - Get all entries (requires auth)

### Analytics
- `GET /api/mood/trend` - Get mood trend analysis (requires auth)

## 🎓 Learning Journey

This project was built as part of my B.Tech AIML curriculum to demonstrate:
- Practical NLP application
- Full-stack ML development
- Production-ready code structure

## 📝 Week 1 Accomplishments

- [x] Set up development environment
- [x] Implemented emotion detection model
- [x] Built RESTful API with Flask
- [x] Integrated ML model with backend
- [x] Created authentication system
- [x] Tested with real data

## 🚧 Roadmap

**Week 2**: Enhanced ML models
**Week 3**: Mood trend analysis
**Week 4**: React frontend
**Week 5**: Advanced features
**Week 6**: Deployment

## 👨‍💻 Author

**[Aaditee C]**
- B.Tech in AI & ML
<!-- - [LinkedIn](your-linkedin) -->
- [Email](aaditeec04@gmail.com)

## 📄 License

<!-- - MIT License - see LICENSE file -->

---

⭐ **Star this repo if you found it helpful!**
