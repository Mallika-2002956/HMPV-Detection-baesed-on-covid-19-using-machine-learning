import numpy as np
import pandas as pd
import os
from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Initialize Flask application
app = Flask(__name__)

# Ensure uploads directory exists
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def create_hmpv_dataset():
    """
    Create a synthetic HMPV dataset for model training
    """
    np.random.seed(42)
    n_samples = 1000
    
    # Create synthetic features with numeric encoding
    data = {
        'Breathing_Problem': np.random.choice([0, 1], n_samples),
        'Fever': np.random.choice([0, 1], n_samples),
        'Dry_Cough': np.random.choice([0, 1], n_samples),
        'Runny_Nose': np.random.choice([0, 1], n_samples),
        'Wheezing': np.random.choice([0, 1], n_samples),
        'Fatigue': np.random.choice([0, 1], n_samples),
        'Body_Aches': np.random.choice([0, 1], n_samples),
        'Sore_Throat': np.random.choice([0, 1], n_samples),
        'Age_Group': np.random.choice([0, 1, 2], n_samples),  # 0: Child, 1: Adult, 2: Senior
        'Immunocompromised': np.random.choice([0, 1], n_samples),
        'Recent_Exposure': np.random.choice([0, 1], n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable with some logic
    df['HMPV_Positive'] = (
        (df['Breathing_Problem'] == 1) & 
        (df['Fever'] == 1) & 
        (df['Wheezing'] == 1) & 
        (df['Age_Group'] == 0)  # More likely in children
    ).astype(int)
    
    return df

def preprocess_data(df):
    """
    Preprocess the dataset for machine learning
    """
    # Split features and target
    X = df.drop('HMPV_Positive', axis=1)
    y = df['HMPV_Positive']
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, scaler

def train_hmpv_model():
    """
    Train HMPV detection machine learning model
    """
    # Create dataset
    df = create_hmpv_dataset()
    
    # Preprocess data
    X, y, scaler = preprocess_data(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Random Forest Classifier
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_classifier.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = rf_classifier.predict(X_test)
    print("Model Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    # Save model and preprocessing objects
    joblib.dump(rf_classifier, 'hmpv_model.joblib')
    joblib.dump(scaler, 'feature_scaler.joblib')
    
    return rf_classifier, scaler

def load_model():
    """
    Load pre-trained model or train a new one
    """
    try:
        rf_classifier = joblib.load('hmpv_model.joblib')
        scaler = joblib.load('feature_scaler.joblib')
        return rf_classifier, scaler
    except FileNotFoundError:
        return train_hmpv_model()

# Load model on startup
MODEL, FEATURE_SCALER = load_model()

# Predefined mappings for categorical variables
AGE_GROUP_MAP = {
    'Child': 0,
    'Adult': 1,
    'Senior': 2
}

BINARY_MAP = {
    'No': 0,
    'Yes': 1
}

@app.route('/')
def index():
    """
    Render main page
    """
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_hmpv():
    """
    Predict HMPV based on user input
    """
    try:
        # Get form data and convert to numeric
        input_data = {
            'Breathing_Problem': BINARY_MAP.get(request.form.get('breathing_problem', 'No'), 0),
            'Fever': BINARY_MAP.get(request.form.get('fever', 'No'), 0),
            'Dry_Cough': BINARY_MAP.get(request.form.get('dry_cough', 'No'), 0),
            'Runny_Nose': BINARY_MAP.get(request.form.get('runny_nose', 'No'), 0),
            'Wheezing': BINARY_MAP.get(request.form.get('wheezing', 'No'), 0),
            'Fatigue': BINARY_MAP.get(request.form.get('fatigue', 'No'), 0),
            'Body_Aches': BINARY_MAP.get(request.form.get('body_aches', 'No'), 0),
            'Sore_Throat': BINARY_MAP.get(request.form.get('sore_throat', 'No'), 0),
            'Age_Group': AGE_GROUP_MAP.get(request.form.get('age_group', 'Adult'), 1),
            'Immunocompromised': BINARY_MAP.get(request.form.get('immunocompromised', 'No'), 0),
            'Recent_Exposure': BINARY_MAP.get(request.form.get('recent_exposure', 'No'), 0)
        }
        
        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Scale features
        input_scaled = FEATURE_SCALER.transform(input_df)
        
        # Predict
        prediction = MODEL.predict(input_scaled)
        probability = MODEL.predict_proba(input_scaled)[0][1]
        
        result = {
            'prediction': 'Positive' if prediction[0] == 1 else 'Negative',
            'probability': round(probability * 100, 2)
        }
        
        return render_template('index.html', result=result)
    
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)