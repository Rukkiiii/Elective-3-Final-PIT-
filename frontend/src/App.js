import React from 'react';
import './App.css';
import PredictForm from './components/PredictForm';

function App() {
  return (
    <div className="App">
      <header className="App-header">
        <h1>Text Classification System</h1>
        <p>Machine Learning Performance Innovative Task (PIT)</p>
      </header>
      <main className="App-main">
        <PredictForm />
      </main>
      <footer className="App-footer">
        <p>Powered by TF-IDF & Logistic Regression</p>
      </footer>
    </div>
  );
}

export default App;

