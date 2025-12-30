from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import shap
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import io
import base64
from sklearn.model_selection import train_test_split

app = Flask(__name__)

# Load the trained model and preprocessor
# We'll need to train and save the model first
model_pipeline = None
feature_names = None
X_test_transformed_df = None
shap_explainer = None

def load_model():
    """Load or train the model"""
    global model_pipeline, feature_names, X_test_transformed_df, shap_explainer
    
    try:
        # Try to load pre-trained model
        with open('trained_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
            model_pipeline = model_data['pipeline']
            feature_names = model_data['feature_names']
            X_test_transformed_df = model_data['X_test_sample']
            
        # Create SHAP explainer
        rf_classifier = model_pipeline.named_steps['classifier']
        shap_explainer = shap.TreeExplainer(rf_classifier)
        
        print("✅ Model loaded successfully from pickle file")
    except FileNotFoundError:
        print("⚠️ No saved model found. Please run the training notebook first and save the model.")
        return False
    
    return True

@app.route('/')
def home():
    """Home page with input form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get form data
        data = request.form.to_dict()
        
        # Create a DataFrame with the input data
        input_df = pd.DataFrame([data])
        
        # Convert numeric fields first
        numeric_fields = [
            'enrolled_in_class', 'gpa_last_year_value', 'gpa_2nd_last_year_value', 
            'gpa_3rd_last_year_value', 'Resource_accessibility_score', 'Parental_involvement_num'
        ]
        
        for field in numeric_fields:
            if field in input_df.columns:
                input_df[field] = pd.to_numeric(input_df[field], errors='coerce')
        
        # Calculate derived features FIRST (using numeric values)
        input_df['gpa_trend_recent'] = input_df['gpa_last_year_value'] - input_df['gpa_2nd_last_year_value']
        input_df['gpa_trend_long'] = input_df['gpa_last_year_value'] - input_df['gpa_3rd_last_year_value']
        input_df['gpa_avg_previous'] = (input_df['gpa_2nd_last_year_value'].fillna(0) + 
                                          input_df['gpa_3rd_last_year_value'].fillna(0)) / 2
        input_df['gpa_avg'] = (input_df['gpa_last_year_value'].fillna(0) + 
                                input_df['gpa_2nd_last_year_value'].fillna(0) + 
                                input_df['gpa_3rd_last_year_value'].fillna(0)) / 3
        
        # Create missing_resources column if it doesn't exist
        if 'missing_resources' not in input_df.columns:
            input_df['missing_resources'] = 'No lacking'
        
        # Create the GPA columns as numeric (same as _value columns)
        if 'gpa_last_year' not in input_df.columns:
            input_df['gpa_last_year'] = input_df['gpa_last_year_value']
        if 'gpa_2nd_last_year' not in input_df.columns:
            input_df['gpa_2nd_last_year'] = input_df['gpa_2nd_last_year_value']
        if 'gpa_3rd_last_year' not in input_df.columns:
            input_df['gpa_3rd_last_year'] = input_df['gpa_3rd_last_year_value']
        
        # Make prediction
        prediction = model_pipeline.predict(input_df)[0]
        prediction_proba = model_pipeline.predict_proba(input_df)[0]
        
        # Get class probabilities
        class_names = ['High', 'Low', 'Medium']
        probabilities = {class_names[i]: float(prediction_proba[i]) * 100 
                        for i in range(len(class_names))}
        
        # Generate SHAP explanation
        input_transformed = model_pipeline.named_steps['preprocessor'].transform(input_df)
        if hasattr(input_transformed, 'toarray'):
            input_transformed = input_transformed.toarray()
        
        shap_values = shap_explainer.shap_values(input_transformed)
        
        # Create SHAP visualization
        if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            sample_shap = shap_values[0, :, :].mean(axis=1)
        else:
            sample_shap = shap_values[0]
        
        # Get top 10 features
        abs_shap = np.abs(sample_shap)
        top_indices = np.argsort(abs_shap)[-10:][::-1]
        
        top_features = {
            'names': [feature_names[i] for i in top_indices],
            'values': [float(sample_shap[i]) for i in top_indices]
        }
        
        # Create SHAP plot
        plt.figure(figsize=(10, 6))
        colors = ['red' if sample_shap[i] < 0 else 'green' for i in top_indices]
        plt.barh(range(10), [sample_shap[i] for i in top_indices], color=colors, alpha=0.7)
        plt.yticks(range(10), [feature_names[i] for i in top_indices])
        plt.xlabel('SHAP Value (Impact on Prediction)', fontsize=12)
        plt.title('Top 10 Feature Contributions\nGreen = Positive Impact, Red = Negative Impact', 
                  fontsize=14, pad=20)
        plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        # Convert plot to base64 string
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
        plt.close()
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'probabilities': probabilities,
            'top_features': top_features,
            'shap_plot': image_base64
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    print("Loading model...")
    if load_model():
        print("✅ Flask app starting...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Failed to load model. Please run the training notebook first.")
