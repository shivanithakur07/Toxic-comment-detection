#!/usr/bin/env python3
"""
Multilingual Toxicity Detection System
Clean, simple, and effective
"""

import pandas as pd
import streamlit as st
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import emoji
from datetime import datetime

class ToxicityDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.toxic_words = self.load_toxic_words()
        self.is_trained = False
        
    def load_toxic_words(self):
        """Load toxic words from lexicon files"""
        toxic_words = set()
        
        files_to_load = [
            "data/hate_lexicon.txt",
            "data/hinglish_toxic_words.txt", 
            "data/user_toxic_words.txt"
        ]
        
        for file_path in files_to_load:
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            word = line.split('|')[0] if '|' in line else line
                            toxic_words.add(word.lower())
        
        return toxic_words
    
    def add_toxic_word(self, word):
        """Add a new toxic word"""
        word = word.lower().strip()
        if word and word not in self.toxic_words:
            self.toxic_words.add(word)
            os.makedirs("data", exist_ok=True)
            with open("data/user_toxic_words.txt", "a", encoding='utf-8') as f:
                f.write(f"{word}\n")
            return True
        return False
    
    def add_training_example(self, text, is_toxic):
        """Add a new training example"""
        feedback_file = "data/user_feedback.csv"
        
        # Create file if it doesn't exist
        if not os.path.exists(feedback_file):
            df_new = pd.DataFrame(columns=['text', 'hate_label', 'timestamp'])
        else:
            df_new = pd.read_csv(feedback_file)
        
        # Add new example
        new_row = {
            'text': text,
            'hate_label': 1 if is_toxic else 0,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        df_new = pd.concat([df_new, pd.DataFrame([new_row])], ignore_index=True)
        df_new.to_csv(feedback_file, index=False)
        return True
    
    def clean_text(self, text):
        """Clean text for processing"""
        # Convert emojis to text
        text = emoji.demojize(text)
        # Remove URLs, mentions, hashtags
        text = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', text)
        # Remove special characters but keep spaces
        text = re.sub(r'[^\w\s]', ' ', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text.lower()
    
    def load_data(self):
        """Load training data including user feedback"""
        datasets = []
        
        data_files = [
            "data/combined_hate_speech_dataset.csv",
            "data/synthetic_hinglish_data.csv",
            "data/english_toxic_data.csv",
            "data/user_feedback.csv"  # Include user feedback
        ]
        
        for file_path in data_files:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                if 'text' in df.columns and 'hate_label' in df.columns:
                    datasets.append(df[['text', 'hate_label']])
        
        if datasets:
            df = pd.concat(datasets, ignore_index=True)
            df['clean_text'] = df['text'].apply(self.clean_text)
            return df
        return None
    
    def train(self):
        """Train the model"""
        df = self.load_data()
        if df is None:
            return False
        
        X = df['clean_text']
        y = df['hate_label']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        self.model.fit(X_train_vec, y_train)
        
        y_pred = self.model.predict(X_test_vec)
        accuracy = accuracy_score(y_test, y_pred)
        
        self.is_trained = True
        self.save_model()
        
        return accuracy, len(df)
    
    def predict(self, text):
        """Predict toxicity"""
        if not self.is_trained:
            self.load_model()
        
        clean_text = self.clean_text(text)
        
        # ML prediction
        if self.is_trained:
            text_vec = self.vectorizer.transform([clean_text])
            ml_prob = self.model.predict_proba(text_vec)[0][1]
        else:
            ml_prob = 0.5
        
        # Rule-based scoring
        rule_score = 0.0
        found_words = []
        
        # High severity terms
        high_severity = ['nigga', 'nigger', 'fuck', 'motherfucker', 'bitch', 'asshole', 
                        'chutiya', 'madarchod', 'bhenchod', 'mkc', 'bkl', 'bkc', 'mlc', 
                        'bhkl', 'bsdk', 'tmkb', 'teri_maa', 'gaand', 'lund', 'randi']
        
        # Multi-word phrases
        phrases = ['teri maa ki chut', 'maa ki chut', 'bhen ka loda']
        
        for phrase in phrases:
            if phrase in clean_text:
                rule_score += 0.8
                found_words.append(phrase.replace(' ', '_'))
        
        for term in high_severity:
            if term in clean_text:
                rule_score += 0.6
                if term not in found_words:
                    found_words.append(term)
        
        for word in self.toxic_words:
            if word in clean_text and word not in found_words:
                rule_score += 0.3
                found_words.append(word)
        
        rule_score = min(rule_score, 1.0)
        
        # Combine scores
        if rule_score > 0.5:
            final_score = min(0.7 * rule_score + 0.3 * ml_prob, 1.0)
        else:
            final_score = min((ml_prob + rule_score) / 2, 1.0)
        
        # Decision
        if final_score > 0.6:
            decision = "Toxic"
            color = "🔴"
        elif final_score > 0.3:
            decision = "Review"
            color = "🟡"
        else:
            decision = "Safe"
            color = "🟢"
        
        return {
            "decision": decision,
            "color": color,
            "score": final_score,
            "words": found_words
        }
    
    def save_model(self):
        """Save model"""
        os.makedirs("models", exist_ok=True)
        joblib.dump({'vectorizer': self.vectorizer, 'model': self.model}, "models/model.joblib")
    
    def load_model(self):
        """Load model"""
        try:
            if os.path.exists("models/model.joblib"):
                saved = joblib.load("models/model.joblib")
                self.vectorizer = saved['vectorizer']
                self.model = saved['model']
                self.is_trained = True
                return True
            return False
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

def main():
    st.set_page_config(page_title="Toxicity Detector", page_icon="🛡️")
    
    st.title("🛡️ Toxicity Detection System")
    st.write("Detects toxic content in English, Hindi, and Hinglish")
    
    # Initialize
    detector = ToxicityDetector()
    
    # Sidebar for training controls
    st.sidebar.header("🔧 Model Controls")
    
    # Manual training button
    if st.sidebar.button("🏋️ Train/Retrain Model"):
        with st.spinner("Training model with all data..."):
            result = detector.train()
            if result:
                accuracy, samples = result
                st.sidebar.success(f"✅ Model trained!")
                st.sidebar.info(f"📊 Accuracy: {accuracy:.1%}")
                st.sidebar.info(f"📈 Samples: {samples}")
    
    # Auto-train on first run
    if not detector.load_model():
        st.info("🏋️ Training model for first time...")
        with st.spinner("Initial training..."):
            result = detector.train()
            if result:
                accuracy, samples = result
                st.success(f"✅ Trained on {samples} samples (Accuracy: {accuracy:.1%})")
    else:
        st.success("✅ Model loaded successfully!")
    
    # Show statistics
    st.sidebar.info(f"📚 {len(detector.toxic_words)} toxic terms")
    
    # Check for user feedback data
    if os.path.exists("data/user_feedback.csv"):
        feedback_df = pd.read_csv("data/user_feedback.csv")
        st.sidebar.info(f"🎯 {len(feedback_df)} user examples")
    
    # Main interface
    st.header("📝 Analyze Text")
    
    # Input
    text = st.text_area("Enter text to analyze:", height=100)
    
    if st.button("🔍 Analyze", type="primary"):
        if text.strip():
            result = detector.predict(text)
            
            # Store result for feedback
            st.session_state.last_text = text
            st.session_state.last_result = result
            
            # Results
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"### {result['color']} {result['decision']}")
                st.metric("Toxicity Score", f"{result['score']:.1%}")
            
            with col2:
                if result['words']:
                    st.write("**Detected terms:**")
                    for word in result['words']:
                        st.code(word)
                else:
                    st.write("**No toxic terms detected**")
            
            # Action recommendation
            if result['decision'] == "Toxic":
                st.error("⚠️ Recommendation: Block this content")
            elif result['decision'] == "Review":
                st.warning("⚠️ Recommendation: Send for human review")
            else:
                st.success("✅ Recommendation: Content is safe to publish")
        else:
            st.warning("Please enter text to analyze")
    
    # Feedback section
    if hasattr(st.session_state, 'last_result'):
        st.header("🎯 Train the Model")
        st.write("Help improve the model by providing feedback:")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("✅ Prediction is Correct"):
                st.success("Thanks for confirming!")
        
        with col2:
            if st.button("❌ Should be TOXIC"):
                detector.add_training_example(st.session_state.last_text, True)
                st.success("✅ Added as toxic example! Click 'Train Model' to update.")
        
        with col3:
            if st.button("❌ Should be SAFE"):
                detector.add_training_example(st.session_state.last_text, False)
                st.success("✅ Added as safe example! Click 'Train Model' to update.")
    
    # Training section
    with st.expander("🧠 Add Training Examples"):
        st.write("Add your own training examples:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Add Toxic Example")
            toxic_text = st.text_area("Enter toxic text:", key="toxic_input")
            if st.button("Add as Toxic"):
                if toxic_text.strip():
                    detector.add_training_example(toxic_text, True)
                    st.success("✅ Toxic example added!")
        
        with col2:
            st.subheader("Add Safe Example")
            safe_text = st.text_area("Enter safe text:", key="safe_input")
            if st.button("Add as Safe"):
                if safe_text.strip():
                    detector.add_training_example(safe_text, False)
                    st.success("✅ Safe example added!")
        
        st.info("💡 After adding examples, click 'Train Model' in the sidebar to update the system.")
    
    # Word learning
    with st.expander("📚 Add New Toxic Words"):
        new_word = st.text_input("Enter new toxic word or phrase:")
        if st.button("Add Toxic Word"):
            if new_word.strip():
                if detector.add_toxic_word(new_word):
                    st.success(f"✅ Added: {new_word}")
                    # Reload words
                    detector.toxic_words = detector.load_toxic_words()
                else:
                    st.info("Word already exists or invalid")
    
    # Show training data statistics
    with st.expander("📊 Training Statistics"):
        if os.path.exists("data/user_feedback.csv"):
            feedback_df = pd.read_csv("data/user_feedback.csv")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total User Examples", len(feedback_df))
            
            with col2:
                toxic_count = feedback_df['hate_label'].sum()
                st.metric("Toxic Examples", toxic_count)
            
            with col3:
                safe_count = len(feedback_df) - toxic_count
                st.metric("Safe Examples", safe_count)
            
            # Show recent examples
            if len(feedback_df) > 0:
                st.subheader("Recent Training Examples:")
                recent_df = feedback_df.tail(5)[['text', 'hate_label', 'timestamp']]
                recent_df['Label'] = recent_df['hate_label'].map({1: 'Toxic', 0: 'Safe'})
                st.dataframe(recent_df[['text', 'Label', 'timestamp']], use_container_width=True)
        else:
            st.info("No user training examples yet. Add some above!")

if __name__ == "__main__":
    main()