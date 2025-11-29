import pandas as pd
from flask import Flask, request, render_template, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# --- MODEL LOADING AND PREPROCESSING PLACEHOLDERS ---
# IMPORTANT: You must replace this with your actual model loading and preprocessing logic.
# Assume your final model is saved as 'model.pkl'
try:
    with open('KNNmodel.pkl', 'rb') as f:
       model = pickle.load(f)
    print("Model loaded successfully.")

    # with open('dtmodel.pkl', 'rb') as f:
    #     model = pickle.load(f)

    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)

    with open('label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)

except FileNotFoundError:
    model = None
    print("WARNING: model.pkl not found. Predictions will be mocked.")

# Placeholder for your encoders/scalers (e.g., LabelEncoders used in the notebook)
# You need to load or define the exact mappings for categorical variables
# based on how they were trained in your project.ipynb.
# For demonstration, we'll use simple mappings.
gender_map = {'Male': 0, 'Female': 1, 'Other': 2}
education_map = {'Bachelors': 0, 'Masters': 1, 'Diploma': 2, 'PhD': 3}
location_map = {'Urban': 0, 'Semi-Urban': 1, 'Rural': 2}
job_role_map = {
    'HR Executive': 0, 'Data Analyst': 1, 'ML Engineer': 2,
    'Software Engineer': 3, 'Manager': 4
}
# --- END PLACEHOLDERS ---

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_result = None
    
    if request.method == 'POST':
        try:
            # 1. Gather all data from the form
            data = {
                # Categorical features - use dropdown maps
                'Gender': gender_map[request.form['Gender']],
                'Education_Level': education_map[request.form['Education_Level']],
                'Location': location_map[request.form['Location']],
                'Job_Role_Applied': job_role_map[request.form['Job_Role_Applied']],
                
                # Numerical features - convert to float/int
                'Age': int(request.form['Age']),
                'Experience_Years': int(request.form['Experience_Years']),
                'Skill_Score': float(request.form['Skill_Score']),
                'Aptitude_Test_Score': float(request.form['Aptitude_Test_Score']),
                'Technical_Test_Score': float(request.form['Technical_Test_Score']),
                'Communication_Score': float(request.form['Communication_Score']),
                'Certifications_Count': float(request.form['Certifications_Count']),
                'Previous_Companies': int(request.form['Previous_Companies']),
                'Interview_Score': float(request.form['Interview_Score']),
                'Expected_Salary': float(request.form['Expected_Salary']),
            }
            
            # Create a feature array in the same order as your training data
            features = [
                data['Gender'], data['Age'], data['Education_Level'], data['Experience_Years'],
                data['Skill_Score'], data['Aptitude_Test_Score'], data['Technical_Test_Score'],
                data['Communication_Score'], data['Certifications_Count'], data['Previous_Companies'],
                data['Interview_Score'], data['Location'], data['Job_Role_Applied'], data['Expected_Salary']
            ]
            
            # Reshape for prediction (1 sample, N features)
            final_features = np.array(features).reshape(1, -1)

            # 2. Make Prediction
            if model:
                # You may need to apply StandardScaler or other transformations here
                # before passing to the model, based on your notebook's final code.
                prediction = model.predict(final_features)[0]
            else:
                # Mock prediction if model.pkl is missing
                prediction = 1 if np.mean(features) > 50 else 0 

            # 3. Format Result
            if prediction == 1:
                prediction_result = "Hired"
            else:
                prediction_result = "Not Hired"

        except Exception as e:
            prediction_result = f"Error processing input: {e}"

    # Pass the result and data to the template
    return render_template(
        'index.html', 
        prediction_result=prediction_result,
        gender_options=list(gender_map.keys()),
        education_options=list(education_map.keys()),
        location_options=list(location_map.keys()),
        job_role_options=list(job_role_map.keys())
    )

if __name__ == '__main__':
    # You can change the port if needed
    app.run(debug=True)