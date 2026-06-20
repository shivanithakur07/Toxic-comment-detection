import pandas as pd
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import emoji
import unicodedata
from datetime import datetime

class ToxicityDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 3), min_df=2)
        self.model = RandomForestClassifier(
            n_estimators=300, 
            class_weight='balanced', 
            min_samples_split=5,
            max_depth=None,
            random_state=42
        )
        self.toxic_words = self.load_toxic_words()
        self.is_trained = False
        self.train() # Auto-train on init if data exists
    def load_toxic_words(self):
        """Load toxic words from lexicon files"""
        toxic_words = set()
        
        files_to_load = [
            "data/hate_lexicon.txt",
            "data/hinglish_toxic_words.txt", 
            "data/french_toxic_words.txt",
            "data/german_toxic_words.txt",
            "data/spanish_toxic_words.txt",
            "data/italian_toxic_words.txt",
            "data/portuguese_toxic_words.txt",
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
        # Normalize unicode (e.g., handle accents)
        text = str(text)
        text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8')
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
            "data/multilingual_synthetic_data.csv",
            "data/large_multilingual_dataset.csv",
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
            if not self.load_model():
                self.train()
        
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
        
        # High severity terms (Global)
        high_severity = [
            # English
            'nigga', 'nigger', 'fuck', 'motherfucker', 'bitch', 'asshole', 'faggot',
            # Hinglish
            'chutiya', 'madarchod', 'bhenchod', 'mkc', 'bkl', 'bkc', 'mlc', 
            'bhkl', 'bsdk', 'tmkb', 'teri_maa', 'gaand', 'lund', 'randi',
            # French
            'merde', 'putain', 'salope', 'enculé',
            # German
            'scheiße', 'hurensohn', 'arschloch',
            # Spanish
            'mierda', 'puta', 'cabrón', 'pendejo',
            # Italian
            'vaffanculo', 'stronzo',
            # Portuguese
            'porra', 'caralho'
        ]
        
        # Multi-word phrases
        phrases = ['teri maa ki chut', 'maa ki chut', 'bhen ka loda']
        
        # Global High Severity Enforcement
        has_high_severity = False
        for term in high_severity:
            # We also normalize high_severity terms for matching
            norm_term = unicodedata.normalize('NFKD', term).encode('ascii', 'ignore').decode('utf-8')
            if norm_term in clean_text:
                rule_score += 0.8
                has_high_severity = True
                if term not in found_words:
                    found_words.append(term)
        
        for word in self.toxic_words:
            norm_word = unicodedata.normalize('NFKD', word).encode('ascii', 'ignore').decode('utf-8')
            if norm_word in clean_text and norm_word not in found_words:
                rule_score += 0.3
                found_words.append(word)
        
        rule_score = min(rule_score, 1.0)
        
        # Combine scores
        if has_high_severity:
            # FORCE toxic if high severity found
            final_score = max(0.85, ml_prob) 
        elif rule_score > 0.4:
            final_score = min(0.75 * rule_score + 0.25 * ml_prob, 1.0)
        else:
            final_score = min((ml_prob + rule_score) / 2, 1.0)
        
        # Boost score slightly if any word found but score still low
        if rule_score > 0.1 and final_score < 0.4:
            final_score = min(final_score + 0.1, 1.0)
        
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
            "score": float(final_score),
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
    detector = ToxicityDetector()
    test_comments = [
        "This is a wonderful day!",
        "You are an idiot and a loser.",
        "chutiya ho kya tum?"
    ]
    for comment in test_comments:
        res = detector.predict(comment)
        print(f"Text: '{comment}' -> Decision: {res['decision']} (Score: {res['score']:.2f})")

if __name__ == "__main__":
    main()