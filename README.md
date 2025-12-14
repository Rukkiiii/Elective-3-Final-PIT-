# Text Classification System

A complete end-to-end Text Classification system built with Machine Learning (TF-IDF + Logistic Regression), Flask API, and React frontend. This project is designed for an undergraduate Machine Learning Performance Innovative Task (PIT).

## Project Structure

```
Final PIT/
├── dataset/
│   └── test.csv                 # Dataset file
├── train_model.py               # ML model training script
├── app.py                       # Flask API backend
├── requirements.txt             # Python dependencies
├── frontend/                    # React frontend application
│   ├── package.json
│   ├── public/
│   │   └── index.html
│   └── src/
│       ├── index.js
│       ├── index.css
│       ├── App.js
│       ├── App.css
│       └── components/
│           ├── PredictForm.jsx
│           └── PredictForm.css
├── model.pkl                    # Trained model (generated after training)
├── vectorizer.pkl               # TF-IDF vectorizer (generated after training)
└── label_mapping.pkl            # Label mapping (generated after training)
```

## Features

- **Machine Learning Model**: TF-IDF feature extraction with Logistic Regression classifier
- **REST API**: Flask backend with CORS enabled for frontend communication
- **Web Interface**: Modern React frontend with clean UI
- **Real-time Prediction**: Get instant text classification results with confidence scores

## Prerequisites

- Python 3.8 or higher
- Node.js 14 or higher and npm
- pip (Python package manager)

## Installation & Setup

### Step 1: Install Python Dependencies

1. Open a terminal/command prompt in the project root directory
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   ```
3. Activate the virtual environment:
   - **Windows:**
     ```bash
     venv\Scripts\activate
     ```
   - **Mac/Linux:**
     ```bash
     source venv/bin/activate
     ```
4. Install Python packages:
   ```bash
   pip install -r requirements.txt
   ```

### Step 2: Train the Model

1. Make sure the `dataset/test.csv` file exists
2. Run the training script:
   ```bash
   python train_model.py
   ```
3. This will generate three files:
   - `model.pkl` - Trained Logistic Regression model
   - `vectorizer.pkl` - TF-IDF vectorizer
   - `label_mapping.pkl` - Label mapping dictionary

### Step 3: Install React Dependencies

1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
2. Install npm packages:
   ```bash
   npm install
   ```

## Running the Application

### Step 1: Start the Flask API (Backend)

1. Open a terminal in the project root directory
2. Activate your virtual environment (if not already activated)
3. Run the Flask server:
   ```bash
   python app.py
   ```
4. The API will start on `http://localhost:5000`
5. You should see: "Model loaded successfully!" and "Starting Flask server..."

### Step 2: Start the React Frontend

1. Open a **new terminal** window
2. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
3. Start the React development server:
   ```bash
   npm start
   ```
4. The frontend will automatically open in your browser at `http://localhost:3000`
5. If it doesn't open automatically, manually navigate to `http://localhost:3000`

## Usage

1. **Enter Text**: Type or paste the text you want to classify in the textarea
2. **Click Predict**: Click the "Predict" button to get the classification
3. **View Results**: 
   - See the predicted class (e.g., Business, Sports, World, Sci/Tech)
   - View the confidence score (probability)
   - See probabilities for all classes in a visual bar chart

## API Endpoints

### POST /predict
Predict the category of input text.

**Request:**
```json
{
  "text": "Apple launches new iPhone with advanced features"
}
```

**Response:**
```json
{
  "predicted_class": "Sci/Tech",
  "confidence": 0.9234,
  "probabilities": {
    "Business": 0.0234,
    "Sci/Tech": 0.9234,
    "Sports": 0.0123,
    "World": 0.0409
  }
}
```

### GET /health
Check API health and model status.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

## Model Details

- **Feature Extraction**: TF-IDF (Term Frequency-Inverse Document Frequency)
  - Max features: 5000
  - N-gram range: (1, 2) - unigrams and bigrams
  - Min document frequency: 2
  - Max document frequency: 95%

- **Classifier**: Logistic Regression
  - Solver: LBFGS
  - Max iterations: 1000
  - Regularization: C=1.0

- **Evaluation Metrics**: 
  - Accuracy
  - Classification Report (Precision, Recall, F1-score)

## Troubleshooting

### Flask API Issues

1. **"Model not loaded" error**
   - Make sure you've run `train_model.py` first
   - Check that `model.pkl`, `vectorizer.pkl`, and `label_mapping.pkl` exist in the root directory

2. **Port 5000 already in use**
   - Change the port in `app.py` (line: `app.run(..., port=5001)`)
   - Update the API URL in `PredictForm.jsx` to match the new port

### React Frontend Issues

1. **"Failed to connect to API" error**
   - Ensure Flask server is running on port 5000
   - Check that CORS is enabled in `app.py`
   - Verify the API URL in `PredictForm.jsx` matches your Flask server

2. **npm install fails**
   - Make sure Node.js and npm are installed
   - Try deleting `node_modules` and `package-lock.json`, then run `npm install` again

3. **Port 3000 already in use**
   - React will prompt you to use a different port
   - Or manually set port: `set PORT=3001 && npm start` (Windows) or `PORT=3001 npm start` (Mac/Linux)

## Dataset Format

The dataset (`test.csv`) should have the following columns:
- `Class Index`: Numeric class label (0-3)
- `Title`: Article title
- `Description`: Article description

The training script combines Title and Description into a single text column for classification.

## Class Labels

- **1**: World
- **2**: Sports
- **3**: Business
- **4**: Sci/Tech

## Development Notes

- The model is trained on the test.csv dataset
- Text preprocessing includes: lowercase conversion, special character removal, whitespace normalization
- The system uses 80/20 train-test split for evaluation
- All model files are saved using pickle for easy loading

## License

This project is created for educational purposes as part of a Machine Learning Performance Innovative Task (PIT).

## Author

Created for USTP 2025-2026 IT4R12 Elective 3 (Track 2) Final PIT

