import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { motion, AnimatePresence } from 'framer-motion';
import { Shield, Search, CheckCircle, AlertTriangle, XCircle, Brain, BarChart3, Plus, MessageSquare } from 'lucide-react';

const API_BASE = 'http://localhost:8000';

function App() {
  const [text, setText] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [stats, setStats] = useState(null);
  const [activeTab, setActiveTab] = useState('analyze'); // analyze, train, stats

  useEffect(() => {
    fetchStats();
  }, []);

  const fetchStats = async () => {
    try {
      const response = await axios.get(`${API_BASE}/stats`);
      setStats(response.data);
    } catch (error) {
      console.error('Error fetching stats:', error);
    }
  };

  const handleAnalyze = async () => {
    if (!text.trim()) return;
    setLoading(true);
    try {
      const response = await axios.post(`${API_BASE}/predict`, { text });
      setResult(response.data);
      fetchStats();
    } catch (error) {
      console.error('Error analyzing text:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleFeedback = async (isCorrect, isToxic = null) => {
    try {
      await axios.post(`${API_BASE}/feedback`, { 
        text: text, 
        is_toxic: isToxic !== null ? isToxic : result.decision === 'Toxic'
      });
      alert('Feedback recorded! Thank you.');
      fetchStats();
    } catch (error) {
      console.error('Error recording feedback:', error);
    }
  };

  const getDecisionColor = (decision) => {
    switch (decision) {
      case 'Toxic': return 'var(--danger-color)';
      case 'Review': return 'var(--warning-color)';
      case 'Safe': return 'var(--success-color)';
      default: return 'var(--primary-color)';
    }
  };

  const getDecisionIcon = (decision) => {
    switch (decision) {
      case 'Toxic': return <XCircle size={24} />;
      case 'Review': return <AlertTriangle size={24} />;
      case 'Safe': return <CheckCircle size={24} />;
      default: return <Shield size={24} />;
    }
  };

  return (
    <div className="container">
      <header className="animate-in" style={{ textAlign: 'center', marginBottom: '4rem' }}>
        <motion.div 
          initial={{ scale: 0.8, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          transition={{ duration: 0.5 }}
          style={{ marginBottom: '1.5rem', display: 'flex', justifyContent: 'center' }}
        >
          <Shield size={64} color="var(--primary-color)" />
        </motion.div>
        <h1>Toxicity Detection System</h1>
        <p className="subtitle">Secure your platform with AI-powered moderation for 7+ global languages including English, Hindi, French, German, Spanish, and more.</p>
      </header>

      <main className="glass-card animate-in" style={{ animationDelay: '0.1s' }}>
        <div className="input-group">
          <textarea
            placeholder="Paste or type content here for analysis (Supports English, Hindi, Hinglish, French, German, Spanish, Italian, Portuguese)..."
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        </div>

        <div style={{ display: 'flex', gap: '1rem', justifyContent: 'center' }}>
          <button 
            className="btn btn-primary" 
            onClick={handleAnalyze}
            disabled={loading || !text.trim()}
          >
            {loading ? (
              <motion.div animate={{ rotate: 360 }} transition={{ repeat: Infinity, duration: 1 }}>
                <Brain size={20} />
              </motion.div>
            ) : <Search size={20} />}
            {loading ? 'Analyzing...' : 'Analyze Content'}
          </button>
        </div>

        <AnimatePresence>
          {result && (
            <motion.div 
              className="result-card"
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={{ opacity: 0, height: 0 }}
              transition={{ duration: 0.4 }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1.5rem' }}>
                <div className={`decision-badge decision-${result.decision.toLowerCase()}`}>
                  {getDecisionIcon(result.decision)}
                  {result.decision}
                </div>
                
                <div className="score-meter" style={{ flex: 1, minWidth: '200px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
                    <span>Toxicity Score</span>
                    <span style={{ color: getDecisionColor(result.decision), fontWeight: 700 }}>
                      {(result.score * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="score-bar">
                    <motion.div 
                      className="score-fill"
                      initial={{ width: 0 }}
                      animate={{ width: `${result.score * 100}%` }}
                      style={{ background: getDecisionColor(result.decision) }}
                    />
                  </div>
                </div>
              </div>

              {result.words && result.words.length > 0 && (
                <div>
                  <p style={{ color: 'var(--text-secondary)', marginBottom: '0.75rem', fontSize: '0.95rem' }}>Detected suspicious terms:</p>
                  <div className="word-list">
                    {result.words.map((word, i) => (
                      <span key={i} className="word-tag">{word}</span>
                    ))}
                  </div>
                </div>
              )}

              <div style={{ padding: '1.5rem', background: 'rgba(255,255,255,0.02)', borderRadius: '1rem', border: '1px solid var(--glass-border)' }}>
                <p style={{ fontWeight: 600, marginBottom: '1rem' }}>Help improve the model:</p>
                <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap' }}>
                  <button className="btn btn-secondary" onClick={() => handleFeedback(true)}>
                    <CheckCircle size={18} /> Prediction Correct
                  </button>
                  <button className="btn btn-secondary" onClick={() => handleFeedback(false, true)}>
                    <AlertTriangle size={18} /> Should be Toxic
                  </button>
                  <button className="btn btn-secondary" onClick={() => handleFeedback(false, false)}>
                    <Shield size={18} /> Should be Safe
                  </button>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      {stats && (
        <section className="stats-grid animate-in" style={{ animationDelay: '0.2s' }}>
          <div className="stat-item">
            <span className="stat-value">{stats.toxic_terms_count}</span>
            <span className="stat-label">Toxic Lexicon</span>
          </div>
          <div className="stat-item">
            <span className="stat-value">{stats.user_examples_count}</span>
            <span className="stat-label">User Samples</span>
          </div>
          <div className="stat-item">
            <span className="stat-value">{stats.toxic_examples_count}</span>
            <span className="stat-label">Toxic Count</span>
          </div>
          <div className="stat-item">
            <span className="stat-value">{stats.safe_examples_count}</span>
            <span className="stat-label">Safe Count</span>
          </div>
        </section>
      )}

      <footer style={{ marginTop: '5rem', textAlign: 'center', padding: '2rem', color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
        <p>© 2026 Toxicity Moderation Engine. Optimized for Accuracy and Aesthetics.</p>
      </footer>
    </div>
  );
}

export default App;
