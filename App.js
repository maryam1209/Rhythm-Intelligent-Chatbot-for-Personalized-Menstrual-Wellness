import React, { useState, useEffect, useRef } from 'react';
import './App.css';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

// ═══════════════════════════════════════════════════════════════════════════
// MAIN APP
// ═══════════════════════════════════════════════════════════════════════════
function App() {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const token = localStorage.getItem('token');
    if (token) {
      validateToken(token);
    }
  }, []);

  const validateToken = async (token) => {
    try {
      const res = await fetch(`${API_URL}/auth/me`, {
        headers: { Authorization: `Bearer ${token}` }
      });
      if (res.ok) {
        const data = await res.json();
        setUser(data);
      } else {
        localStorage.removeItem('token');
      }
    } catch (err) {
      console.error('Token validation failed:', err);
    }
  };

  const logout = () => {
    localStorage.removeItem('token');
    setUser(null);
  };

  if (!user) {
    return <AuthPage setUser={setUser} />;
  }

  return <MainApp user={user} logout={logout} />;
}

// ═══════════════════════════════════════════════════════════════════════════
// AUTH PAGE
// ═══════════════════════════════════════════════════════════════════════════
function AuthPage({ setUser }) {
  const [tab, setTab] = useState('signin');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  // Sign In
  const [signInData, setSignInData] = useState({ username: '', password: '' });

  const handleSignIn = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);

    try {
      const res = await fetch(`${API_URL}/auth/signin`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(signInData)
      });

      if (!res.ok) {
        const data = await res.json();
        throw new Error(data.detail || 'Sign in failed');
      }

      const { access_token, user: userData } = await res.json();
      localStorage.setItem('token', access_token);
      setUser(userData);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  // Sign Up
  const [signUpData, setSignUpData] = useState({
    username: '',
    password: '',
    passwordConfirm: ''
  });

  const handleSignUp = async (e) => {
    e.preventDefault();
    setError('');

    if (signUpData.password !== signUpData.passwordConfirm) {
      setError('Passwords do not match');
      return;
    }

    setLoading(true);

    try {
      const res = await fetch(`${API_URL}/auth/signup`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          username: signUpData.username,
          password: signUpData.password
        })
      });

      if (!res.ok) {
        const data = await res.json();
        throw new Error(data.detail || 'Sign up failed');
      }

      const { access_token, user: userData } = await res.json();
      localStorage.setItem('token', access_token);
      setUser(userData);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-container">
      <div className="auth-bg"></div>

      <div className="auth-card">
        <div className="auth-header">
          <h1>Rhythm</h1>
          <p>Menstrual Wellness Companion</p>
        </div>

        <div className="auth-tabs">
          <button
            className={`tab ${tab === 'signin' ? 'active' : ''}`}
            onClick={() => setTab('signin')}
          >
            Sign In
          </button>
          <button
            className={`tab ${tab === 'signup' ? 'active' : ''}`}
            onClick={() => setTab('signup')}
          >
            Create Account
          </button>
        </div>

        {error && <div className="alert alert-error">{error}</div>}

        {tab === 'signin' ? (
          <form onSubmit={handleSignIn} className="auth-form">
            <h3>Welcome back</h3>
            <input
              type="text"
              placeholder="Username"
              value={signInData.username}
              onChange={(e) => setSignInData({ ...signInData, username: e.target.value })}
              required
            />
            <input
              type="password"
              placeholder="Password"
              value={signInData.password}
              onChange={(e) => setSignInData({ ...signInData, password: e.target.value })}
              required
            />
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? 'Signing in...' : 'Sign In'}
            </button>
            <p className="auth-footer">Your data is encrypted with AES-256</p>
          </form>
        ) : (
          <form onSubmit={handleSignUp} className="auth-form">
            <h3>Begin your journey</h3>
            <input
              type="text"
              placeholder="Choose username"
              value={signUpData.username}
              onChange={(e) => setSignUpData({ ...signUpData, username: e.target.value })}
              required
            />
            <input
              type="password"
              placeholder="Create password"
              value={signUpData.password}
              onChange={(e) => setSignUpData({ ...signUpData, password: e.target.value })}
              required
            />
            <input
              type="password"
              placeholder="Confirm password"
              value={signUpData.passwordConfirm}
              onChange={(e) => setSignUpData({ ...signUpData, passwordConfirm: e.target.value })}
              required
            />
            <label className="checkbox">
              <input type="checkbox" required />
              <span>I'm 13 or older. I understand Rhythm provides wellness info, not medical advice.</span>
            </label>
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? 'Creating account...' : 'Create Account'}
            </button>
          </form>
        )}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════
// MAIN APP
// ═══════════════════════════════════════════════════════════════════════════
function MainApp({ user, logout }) {
  const [page, setPage] = useState('chat');
  const [showOnboard, setShowOnboard] = useState(!user.onboarded);

  if (showOnboard) {
    return <OnboardPage user={user} onComplete={() => setShowOnboard(false)} />;
  }

  return (
    <div className="main-app">
      <Navigation page={page} setPage={setPage} user={user} logout={logout} />

      <div className="main-content">
        {page === 'chat' && <ChatPage user={user} />}
        {page === 'insights' && <InsightsPage user={user} />}
        {page === 'eval' && <EvalPage user={user} />}
        {page === 'audit' && <AuditPage user={user} />}
        {page === 'settings' && <SettingsPage user={user} />}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════
// NAVIGATION
// ═══════════════════════════════════════════════════════════════════════════
function Navigation({ page, setPage, user, logout }) {
  return (
    <nav className="navbar">
      <div className="nav-left">
        <div className="logo">Rhythm</div>
        <div className="nav-buttons">
          <button className={`nav-btn ${page === 'chat' ? 'active' : ''}`} onClick={() => setPage('chat')}>Chat</button>
          <button className={`nav-btn ${page === 'insights' ? 'active' : ''}`} onClick={() => setPage('insights')}>Insights</button>
          <button className={`nav-btn ${page === 'eval' ? 'active' : ''}`} onClick={() => setPage('eval')}>Evaluation</button>
          <button className={`nav-btn ${page === 'audit' ? 'active' : ''}`} onClick={() => setPage('audit')}>Audit</button>
          <button className={`nav-btn ${page === 'settings' ? 'active' : ''}`} onClick={() => setPage('settings')}>Settings</button>
        </div>
      </div>

      <div className="nav-right">
        <div className="user-chip">
             <div className="avatar">{user.name?.[0].toUpperCase() || 'R'}</div>
             <div className="user-info">
              <span className="phase-dot"></span>
              {user.phase === 'Unknown' || user.phase === 'Setup Needed' ? (
               <span className="user-name" style={{ color: '#B94B6A' }}>⚠️ Setup needed</span>
    ) : (
             <span className="user-name">{user.phase}</span>
    )}
      </div>
   </div>
        <button className="nav-btn nav-signout" onClick={logout}>Sign out</button>
      </div>
    </nav>
  );
}

// ═══════════════════════════════════════════════════════════════════════════
// ONBOARDING PAGE - COMPLETELY UPDATED WITH BETTER UI
// ═══════════════════════════════════════════════════════════════════════════
function OnboardPage({ user, onComplete }) {
  const [loading, setLoading] = useState(false);
  const [irregularCycle, setIrregularCycle] = useState(false);
  const [formData, setFormData] = useState({
    name: user.name || '',
    age: user.age || 25,
    lastPeriod: user.last_period || new Date().toISOString().split('T')[0],
    cycleLength: user.cycle_length || 28,
    periodLength: user.period_length || 5
  });

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);

    try {
      const res = await fetch(`${API_URL}/user/profile`, {
        method: 'PUT',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${localStorage.getItem('token')}`
        },
        body: JSON.stringify({
          name: formData.name,
          age: formData.age,
          last_period: formData.lastPeriod,
          cycle_length: formData.cycleLength,
          period_length: formData.periodLength,
          irregular_cycle: irregularCycle,
          onboarded: true
        })
      });

      if (res.ok) {
        onComplete();
      }
    } catch (err) {
      console.error('Onboarding failed:', err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="onboard-container">
      <div className="onboard-card">
        <h1>Let's get started</h1>
        <p>Tell us about your cycle so we can personalize your experience</p>

        <form onSubmit={handleSubmit} className="onboard-form">
          {/* Name Field */}
          <div className="form-group">
            <label>YOUR NAME</label>
            <input
              type="text"
              placeholder="Enter your name"
              value={formData.name}
              onChange={(e) => setFormData({ ...formData, name: e.target.value })}
              required
            />
          </div>

          {/* Age Field */}
          <div className="form-group">
            <label>YOUR AGE</label>
            <input
              type="number"
              min="13"
              max="65"
              value={formData.age}
              onChange={(e) => setFormData({ ...formData, age: parseInt(e.target.value) || 25 })}
              className="age-input"
            />
          </div>

          {/* Last Period Date */}
          <div className="form-group">
            <label>WHEN DID YOUR LAST PERIOD START?</label>
            <input
              type="date"
              value={formData.lastPeriod}
              onChange={(e) => setFormData({ ...formData, lastPeriod: e.target.value })}
              className="date-input"
            />
          </div>

          {/* Cycle Length Slider - IMPROVED */}
          <div className="form-group">
            <div className="slider-header">
              <label>AVERAGE CYCLE LENGTH (DAYS)</label>
              <span className="slider-value">{formData.cycleLength} days</span>
            </div>
            <input
              type="range"
              min="21"
              max="60"
              step="1"
              value={formData.cycleLength}
              onChange={(e) => setFormData({ ...formData, cycleLength: parseInt(e.target.value) })}
              className="slider"
              disabled={irregularCycle}
            />
            <div className="slider-labels">
              <span>21 days</span>
              <span>40 days</span>
              <span>60+ days</span>
            </div>
            <p className="slider-hint">
              <span className="hint-icon">ⓘ</span> 
              Cycles vary widely. The average is 28 days, but 21-45 days is common.
            </p>
          </div>

          {/* Period Length Slider - IMPROVED */}
          <div className="form-group">
            <div className="slider-header">
              <label>AVERAGE PERIOD LENGTH (DAYS)</label>
              <span className="slider-value">{formData.periodLength} days</span>
            </div>
            <input
              type="range"
              min="2"
              max="15"
              step="1"
              value={formData.periodLength}
              onChange={(e) => setFormData({ ...formData, periodLength: parseInt(e.target.value) })}
              className="slider"
            />
            <div className="slider-labels">
              <span>2 days</span>
              <span>8 days</span>
              <span>15+ days</span>
            </div>
            <p className="slider-hint">
              <span className="hint-icon">ⓘ</span> 
              If bleeding exceeds 7 days regularly, consider discussing with a doctor.
            </p>
          </div>

          {/* Irregular Cycle Checkbox */}
          <div className="checkbox-group">
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={irregularCycle}
                onChange={(e) => setIrregularCycle(e.target.checked)}
              />
              <span>My cycles are irregular or I don't track my cycle</span>
            </label>
          </div>

          {/* Info Message for Irregular Cycles */}
          {irregularCycle && (
            <div className="info-message">
              <p>🌸 That's okay! I'll provide general guidance based on typical cycle patterns. You can update your information anytime in Settings.</p>
            </div>
          )}

          {/* Submit Button */}
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? 'Setting up...' : 'Complete Setup'}
          </button>
        </form>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════
// CHAT PAGE
// ═══════════════════════════════════════════════════════════════════════════
function ChatPage({ user }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const messagesEndRef = useRef(null);

  useEffect(() => {
    fetchMessages();
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const fetchMessages = async () => {
    try {
      const res = await fetch(`${API_URL}/messages`, {
        headers: { Authorization: `Bearer ${localStorage.getItem('token')}` }
      });
      if (res.ok) {
        const data = await res.json();
        setMessages(data);
      }
    } catch (err) {
      console.error('Failed to fetch messages:', err);
    }
  };

  const handleSendMessage = async (e) => {
    e.preventDefault();
    if (!input.trim()) return;

    const userMessage = { role: 'user', content: input };
    setMessages((prev) => [...prev, userMessage]);
    setInput('');
    setLoading(true);

    try {
      const res = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${localStorage.getItem('token')}`
        },
        body: JSON.stringify({ message: input })
      });

      if (res.ok) {
        const data = await res.json();
        setMessages((prev) => [...prev, { role: 'assistant', content: data.response }]);
      }
    } catch (err) {
      console.error('Failed to send message:', err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="chat-container">
      <div className="chat-header">
        <h2>Good to see you, {user.name}</h2>
        <p>{user.phase || 'Loading...'} Phase</p>
      </div>

      <div className="chat-messages">
        {messages.map((msg, idx) => (
          <div key={idx} className={`message ${msg.role}`}>
            {msg.role === 'assistant' && <div className="avatar">R</div>}
            <div className="message-content">{msg.content}</div>
          </div>
        ))}
        {loading && (
          <div className="message assistant">
            <div className="typing">
              <span></span>
              <span></span>
              <span></span>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      <form onSubmit={handleSendMessage} className="chat-input-form">
        <input
          type="text"
          placeholder="Tell Rhythm how you are feeling..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={loading}
        />
        <button type="submit" disabled={loading}>Send</button>
      </form>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════
// INSIGHTS PAGE
// ═══════════════════════════════════════════════════════════════════════════
function InsightsPage({ user }) {
  const [stats, setStats] = useState(null);

  useEffect(() => {
    fetchStats();
  }, []);

  const fetchStats = async () => {
    try {
      const res = await fetch(`${API_URL}/user/stats`, {
        headers: { Authorization: `Bearer ${localStorage.getItem('token')}` }
      });
      if (res.ok) {
        const data = await res.json();
        setStats(data);
      }
    } catch (err) {
      console.error('Failed to fetch stats:', err);
    }
  };

  if (!stats) return <div className="page">Loading...</div>;

  return (
    <div className="page">
      <h1>Insights</h1>
      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-value">{stats.cycle_day}</div>
          <div className="stat-label">Cycle Day</div>
        </div>
        <div className="stat-card">
          <div className="stat-value">{stats.days_until_period}</div>
          <div className="stat-label">Days to Period</div>
        </div>
        <div className="stat-card">
          <div className="stat-value">{stats.energy_level}</div>
          <div className="stat-label">Energy</div>
        </div>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════
// EVALUATION PAGE
// ═══════════════════════════════════════════════════════════════════════════
function EvalPage({ user }) {
  const [evalData, setEvalData] = useState(null);

  useEffect(() => {
    fetchEval();
  }, []);

  const fetchEval = async () => {
    try {
      const res = await fetch(`${API_URL}/evaluation`, {
        headers: { Authorization: `Bearer ${localStorage.getItem('token')}` }
      });
      if (res.ok) {
        const data = await res.json();
        setEvalData(data);
      }
    } catch (err) {
      console.error('Failed to fetch eval:', err);
    }
  };

  return (
    <div className="page">
      <h1>Evaluation</h1>
      {evalData ? (
        <div className="eval-content">
          <div className="metric-row">
            <div className="metric">Turns Evaluated: {evalData.total_turns || 0}</div>
            <div className="metric">Avg Empathy: {evalData.avg_empathy || 0}/100</div>
            <div className="metric">RAG Confidence: {evalData.avg_rag_confidence?.toFixed(2) || 0}</div>
          </div>
        </div>
      ) : (
        <p>Loading...</p>
      )}
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════
// AUDIT PAGE
// ═══════════════════════════════════════════════════════════════════════════
function AuditPage({ user }) {
  const [auditLog, setAuditLog] = useState([]);

  useEffect(() => {
    fetchAudit();
  }, []);

  const fetchAudit = async () => {
    try {
      const res = await fetch(`${API_URL}/audit`, {
        headers: { Authorization: `Bearer ${localStorage.getItem('token')}` }
      });
      if (res.ok) {
        const data = await res.json();
        setAuditLog(data);
      }
    } catch (err) {
      console.error('Failed to fetch audit:', err);
    }
  };

  return (
    <div className="page">
      <h1>Audit Log</h1>
      {auditLog.length > 0 ? (
        <div className="audit-table">
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>Event Type</th>
                <th>Details</th>
              </tr>
            </thead>
            <tbody>
              {auditLog.map((event, idx) => (
                <tr key={idx}>
                  <td>{new Date(event.timestamp).toLocaleString()}</td>
                  <td>{event.event_type}</td>
                  <td>{JSON.stringify(event.details)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p>No audit events recorded yet.</p>
      )}
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════
// SETTINGS PAGE - UPDATED WITH INCLUSIVE RANGES AND IMPROVED UI
// ═══════════════════════════════════════════════════════════════════════════
function SettingsPage({ user }) {
  const [formData, setFormData] = useState({
    lastPeriod: user.last_period || new Date().toISOString().split('T')[0],
    cycleLength: user.cycle_length || 28,
    periodLength: user.period_length || 5
  });
  const [irregularCycle, setIrregularCycle] = useState(user.irregular_cycle || false);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState('');

  const handleSave = async (e) => {
    e.preventDefault();
    setLoading(true);
    setMessage('');

    try {
      const res = await fetch(`${API_URL}/user/profile`, {
        method: 'PUT',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${localStorage.getItem('token')}`
        },
        body: JSON.stringify({
          last_period: formData.lastPeriod,
          cycle_length: formData.cycleLength,
          period_length: formData.periodLength,
          irregular_cycle: irregularCycle
        })
      });

      if (res.ok) {
        setMessage('Settings saved successfully!');
      } else {
        setMessage('Failed to save settings.');
      }
    } catch (err) {
      console.error('Failed to save settings:', err);
      setMessage('An error occurred.');
    } finally {
      setLoading(false);
      setTimeout(() => setMessage(''), 3000);
    }
  };

  return (
    <div className="page settings-page">
      <h1>Settings</h1>

      <div className="settings-card">
        <h3>Cycle Information</h3>
        <form onSubmit={handleSave}>
          {/* Last Period Date */}
          <div className="form-group">
            <label>LAST PERIOD START</label>
            <input
              type="date"
              value={formData.lastPeriod}
              onChange={(e) => setFormData({ ...formData, lastPeriod: e.target.value })}
              className="date-input"
            />
          </div>

          {/* Cycle Length Slider */}
          <div className="form-group">
            <div className="slider-header">
              <label>CYCLE LENGTH (DAYS)</label>
              <span className="slider-value">{formData.cycleLength} days</span>
            </div>
            <input
              type="range"
              min="21"
              max="60"
              step="1"
              value={formData.cycleLength}
              onChange={(e) => setFormData({ ...formData, cycleLength: parseInt(e.target.value) })}
              className="slider"
              disabled={irregularCycle}
            />
            <div className="slider-labels">
              <span>21 days</span>
              <span>40 days</span>
              <span>60+ days</span>
            </div>
          </div>

          {/* Period Length Slider */}
          <div className="form-group">
            <div className="slider-header">
              <label>PERIOD LENGTH (DAYS)</label>
              <span className="slider-value">{formData.periodLength} days</span>
            </div>
            <input
              type="range"
              min="2"
              max="15"
              step="1"
              value={formData.periodLength}
              onChange={(e) => setFormData({ ...formData, periodLength: parseInt(e.target.value) })}
              className="slider"
            />
            <div className="slider-labels">
              <span>2 days</span>
              <span>8 days</span>
              <span>15+ days</span>
            </div>
          </div>

          {/* Irregular Cycle Checkbox */}
          <div className="checkbox-group">
            <label className="checkbox-label">
              <input 
                type="checkbox" 
                checked={irregularCycle} 
                onChange={(e) => setIrregularCycle(e.target.checked)}
              />
              <span>My cycles are irregular</span>
            </label>
          </div>

          {message && <div className="alert alert-success">{message}</div>}

          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? 'Saving...' : 'Save Changes'}
          </button>
        </form>
      </div>

      <div className="settings-card">
        <h3>System Status</h3>
        <p>✓ Knowledge base: Ready</p>
        <p>✓ API key: Configured</p>
        <p>✓ Encryption: AES-256</p>
      </div>
    </div>
  );
}

export default App;