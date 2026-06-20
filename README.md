# 🛡️ Toxicity Detection System (Full-Stack)

Advanced toxicity detection with a modern React frontend and FastAPI backend, supporting English, Hindi, and Hinglish.

## 🚀 Quick Start

### 1. Backend (FastAPI)
```bash
pip install -r requirements.txt
python3 api.py
```
The API serves on `http://localhost:8000`.

### 2. Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
The UI will be available at `http://localhost:5173`.

## ✅ Features

- **Multilingual**: English, Hindi, Hinglish detection
- **High Accuracy**: 90%+ detection rate with continuous improvement
- **User Training**: Add your own toxic/safe examples
- **Model Retraining**: Update the AI with new data
- **Word Learning**: Teach new toxic words instantly
- **Clean Interface**: Simple and effective design

## 🧠 Training Capabilities

### **Feedback Training:**
- ✅ **Correct Predictions**: Mark results as right/wrong
- ✅ **Add Examples**: Provide toxic/safe training samples
- ✅ **Instant Learning**: New examples saved immediately
- ✅ **Model Updates**: Retrain with all user data

### **Manual Training:**
- ✅ **Add Toxic Examples**: Input known toxic comments
- ✅ **Add Safe Examples**: Input known safe comments
- ✅ **Batch Training**: Train on all examples at once
- ✅ **Progress Tracking**: See training statistics

## 🎯 Detection Coverage

- **English**: fuck, bitch, nigga, asshole, motherfucker
- **Hinglish**: bc, mc, chutiya, madarchod, mkc, bkl, bkc, mlc
- **Phrases**: "teri maa ki chut", "bhen ka loda", "maa ki chut"
- **Abbreviations**: mkc, bkl, bkc, mlc, bhkl, bsdk, tmkb, tmlb

## 📊 How Training Works

### **1. User Feedback Loop:**
```
Text Analysis → User Feedback → Training Data → Model Update → Better Accuracy
```

### **2. Training Process:**
1. **Analyze Text** → Get prediction
2. **Provide Feedback** → Mark as correct/wrong
3. **Add Examples** → Input toxic/safe samples
4. **Retrain Model** → Click train button
5. **Improved System** → Better future predictions

### **3. Continuous Learning:**
- **Feedback Storage**: All corrections saved in `data/user_feedback.csv`
- **Word Learning**: New toxic words added to lexicon
- **Model Updates**: Retraining incorporates all user data
- **Performance Tracking**: Statistics show improvement

## 🔧 Training Interface

### **Sidebar Controls:**
- **🏋️ Train Model**: Retrain with all user feedback
- **📊 Statistics**: View training data and accuracy
- **📚 Word Count**: See total toxic terms loaded

### **Main Features:**
- **🎯 Feedback Buttons**: Correct/Should be Toxic/Should be Safe
- **🧠 Add Examples**: Manual toxic/safe example input
- **📚 Add Words**: Teach new toxic words
- **📊 Statistics**: View training progress and examples

## 🎨 User Experience

### **Simple Workflow:**
1. **Enter Text** → Type comment to analyze
2. **Get Results** → See toxic/review/safe decision
3. **Provide Feedback** → Correct wrong predictions
4. **Add Examples** → Teach with your own data
5. **Retrain Model** → Update system accuracy

### **Learning Benefits:**
- **Personalized**: Adapts to your specific use case
- **Accurate**: Improves with more training data
- **Transparent**: Shows what it learned
- **Community**: Benefits from collective training

Perfect for content moderation that gets smarter over time!