# app.py
# Flask backend API for EmotiTrack

from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime, timedelta
import jwt
from functools import wraps
import os
from werkzeug.security import generate_password_hash, check_password_hash

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///emotitrack.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Enable CORS for frontend
CORS(app)

# Initialize database
db = SQLAlchemy(app)

# Import emotion classifier (your ML model)
from emotion_classifier import EmotionClassifier
classifier = EmotionClassifier()

# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    entries = db.relationship('JournalEntry', backref='user', lazy=True)

class JournalEntry(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    text = db.Column(db.Text, nullable=False)
    emotion = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    intensity = db.Column(db.String(20))
    is_negative = db.Column(db.Boolean)
    emotion_scores = db.Column(db.JSON)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class MoodTrend(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    trend = db.Column(db.String(50))
    negative_ratio = db.Column(db.Float)
    message = db.Column(db.Text)
    suggestion = db.Column(db.Text)
    analysis_date = db.Column(db.DateTime, default=datetime.utcnow)

# Create tables
with app.app_context():
    db.create_all()

# Authentication decorator
def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get('Authorization')
        
        if not token:
            return jsonify({'error': 'Token is missing'}), 401
        
        try:
            token = token.split()[1]  # Remove 'Bearer ' prefix
            data = jwt.decode(token, app.config['SECRET_KEY'], algorithms=['HS256'])
            current_user = User.query.get(data['user_id'])
        except:
            return jsonify({'error': 'Token is invalid'}), 401
        
        return f(current_user, *args, **kwargs)
    
    return decorated

# Routes

@app.route('/api/health', methods=['GET'])
def health_check():
    """Check if API is running"""
    return jsonify({
        'status': 'healthy',
        'message': 'EmotiTrack API is running'
    })

@app.route('/api/auth/signup', methods=['POST'])
def signup():
    """Register a new user"""
    data = request.get_json()
    
    # Validate input
    if not all(k in data for k in ['username', 'email', 'password']):
        return jsonify({'error': 'Missing required fields'}), 400
    
    # Check if user exists
    if User.query.filter_by(email=data['email']).first():
        return jsonify({'error': 'Email already registered'}), 400
    
    if User.query.filter_by(username=data['username']).first():
        return jsonify({'error': 'Username already taken'}), 400
    
    # Create new user
    user = User(
        username=data['username'],
        email=data['email'],
        password_hash=generate_password_hash(data['password'])
    )
    
    db.session.add(user)
    db.session.commit()
    
    # Generate token
    token = jwt.encode({
        'user_id': user.id,
        'exp': datetime.utcnow() + timedelta(days=30)
    }, app.config['SECRET_KEY'])
    
    return jsonify({
        'message': 'User created successfully',
        'token': token,
        'user': {
            'id': user.id,
            'username': user.username,
            'email': user.email
        }
    }), 201

@app.route('/api/auth/login', methods=['POST'])
def login():
    """Login user"""
    data = request.get_json()
    
    if not all(k in data for k in ['email', 'password']):
        return jsonify({'error': 'Missing email or password'}), 400
    
    user = User.query.filter_by(email=data['email']).first()
    
    if not user or not check_password_hash(user.password_hash, data['password']):
        return jsonify({'error': 'Invalid credentials'}), 401
    
    # Generate token
    token = jwt.encode({
        'user_id': user.id,
        'exp': datetime.utcnow() + timedelta(days=30)
    }, app.config['SECRET_KEY'])
    
    return jsonify({
        'message': 'Login successful',
        'token': token,
        'user': {
            'id': user.id,
            'username': user.username,
            'email': user.email
        }
    })

@app.route('/api/journal/entries', methods=['POST'])
@token_required
def create_entry(current_user):
    """Create a new journal entry and analyze emotion"""
    data = request.get_json()
    
    if 'text' not in data:
        return jsonify({'error': 'Entry text is required'}), 400
    
    # Analyze emotion using ML model
    result = classifier.predict_emotion(data['text'])
    
    # For demo purposes (replace with actual ML prediction):
    # result = {
    #     'emotion': 'joy',
    #     'confidence': 0.85,
    #     'intensity': 'high',
    #     'is_negative': False,
    #     'all_emotions': {'joy': 0.85, 'neutral': 0.10, 'sadness': 0.05}
    # }a
    
    # Create entry
    entry = JournalEntry(
        user_id=current_user.id,
        text=data['text'],
        emotion=result['emotion'],
        confidence=result['confidence'],
        intensity=result['intensity'],
        is_negative=result['is_negative'],
        emotion_scores=result['all_emotions']
    )
    
    db.session.add(entry)
    db.session.commit()
    
    return jsonify({
        'message': 'Entry created successfully',
        'entry': {
            'id': entry.id,
            'emotion': entry.emotion,
            'confidence': entry.confidence,
            'intensity': entry.intensity,
            'is_negative': entry.is_negative,
            'created_at': entry.created_at.isoformat()
        },
        'analysis': result
    }), 201

@app.route('/api/journal/entries', methods=['GET'])
@token_required
def get_entries(current_user):
    """Get all entries for current user"""
    entries = JournalEntry.query.filter_by(user_id=current_user.id)\
                                 .order_by(JournalEntry.created_at.desc())\
                                 .all()
    
    return jsonify({
        'entries': [{
            'id': e.id,
            'text': e.text,
            'emotion': e.emotion,
            'confidence': e.confidence,
            'intensity': e.intensity,
            'is_negative': e.is_negative,
            'created_at': e.created_at.isoformat()
        } for e in entries]
    })

@app.route('/api/mood/trend', methods=['GET'])
@token_required
def get_mood_trend(current_user):
    """Analyze user's mood trend"""
    # Get last 7 days of entries
    seven_days_ago = datetime.utcnow() - timedelta(days=7)
    entries = JournalEntry.query.filter(
        JournalEntry.user_id == current_user.id,
        JournalEntry.created_at >= seven_days_ago
    ).all()
    
    if not entries:
        return jsonify({
            'message': 'Not enough data for trend analysis',
            'entries_count': 0
        })
    
    # Analyze trend
    emotions = [e.emotion for e in entries]
    # Uncomment when you have the model:
    # trend = classifier.get_mood_trend(emotions)
    
    # Demo trend (replace with actual analysis):
    negative_count = sum(1 for e in emotions if e in ['anger', 'sadness', 'fear', 'disgust'])
    negative_ratio = negative_count / len(emotions)
    
    trend = {
        'trend': 'neutral',
        'negative_ratio': negative_ratio,
        'message': 'Your mood appears balanced',
        'suggestion': 'Keep maintaining your current routine'
    }
    
    # Save trend analysis
    trend_record = MoodTrend(
        user_id=current_user.id,
        trend=trend['trend'],
        negative_ratio=trend['negative_ratio'],
        message=trend['message'],
        suggestion=trend['suggestion']
    )
    
    db.session.add(trend_record)
    db.session.commit()
    
    return jsonify({
        'trend': trend,
        'entries_analyzed': len(entries),
        'time_period': '7 days'
    })

@app.route('/api/stats/dashboard', methods=['GET'])
@token_required
def get_dashboard_stats(current_user):
    """Get statistics for user dashboard"""
    total_entries = JournalEntry.query.filter_by(user_id=current_user.id).count()
    
    # Emotion distribution
    entries = JournalEntry.query.filter_by(user_id=current_user.id).all()
    emotion_counts = {}
    for entry in entries:
        emotion_counts[entry.emotion] = emotion_counts.get(entry.emotion, 0) + 1
    
    # Recent trend
    recent_entries = JournalEntry.query.filter_by(user_id=current_user.id)\
                                       .order_by(JournalEntry.created_at.desc())\
                                       .limit(7).all()
    
    recent_negative = sum(1 for e in recent_entries if e.is_negative)
    
    return jsonify({
        'total_entries': total_entries,
        'emotion_distribution': emotion_counts,
        'recent_entries_count': len(recent_entries),
        'recent_negative_count': recent_negative,
        'account_created': current_user.created_at.isoformat()
    })

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)