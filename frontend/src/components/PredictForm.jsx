import React, { useState } from 'react';
import './PredictForm.css';

const PredictForm = () => {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    
    if (!text.trim()) {
      setError('Please enter some text');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch('http://localhost:5000/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ text: text.trim() }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || 'Prediction failed');
      }

      setResult(data);
    } catch (err) {
      setError(err.message || 'Failed to connect to API. Make sure Flask server is running on port 5000.');
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    setText('');
    setResult(null);
    setError(null);
  };

  return (
    <div className="predict-form-container">
      <form onSubmit={handleSubmit} className="predict-form">
        <div className="form-group">
          <label htmlFor="text-input">Enter Text to Classify:</label>
          <textarea
            id="text-input"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Enter your text here... (e.g., 'Apple launches new iPhone with advanced features')"
            rows="6"
            className="text-input"
            disabled={loading}
          />
        </div>

        <div className="button-group">
          <button 
            type="submit" 
            className="btn btn-primary"
            disabled={loading || !text.trim()}
          >
            {loading ? 'Predicting...' : 'Predict'}
          </button>
          <button 
            type="button" 
            className="btn btn-secondary"
            onClick={handleClear}
            disabled={loading}
          >
            Clear
          </button>
        </div>
      </form>

      {error && (
        <div className="result-container error">
          <h3>Error</h3>
          <p>{error}</p>
        </div>
      )}

      {result && !error && (
        <div className="result-container success">
          <h3>Prediction Result</h3>
          <div className="result-main">
            <div className="predicted-class">
              <span className="label">Predicted Class:</span>
              <span className="value">{result.predicted_class}</span>
            </div>
            <div className="confidence">
              <span className="label">Confidence:</span>
              <span className="value">{(result.confidence * 100).toFixed(2)}%</span>
            </div>
          </div>
          
          <div className="probabilities">
            <h4>All Class Probabilities:</h4>
            <div className="prob-list">
              {Object.entries(result.probabilities)
                .sort((a, b) => b[1] - a[1])
                .map(([className, prob]) => (
                  <div 
                    key={className} 
                    className={`prob-item ${className === result.predicted_class ? 'highlight' : ''}`}
                  >
                    <span className="prob-class">{className}</span>
                    <div className="prob-bar-container">
                      <div 
                        className="prob-bar" 
                        style={{ width: `${prob * 100}%` }}
                      ></div>
                    </div>
                    <span className="prob-value">{(prob * 100).toFixed(2)}%</span>
                  </div>
                ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default PredictForm;

