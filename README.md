AI-Based Network Attack Detection System

About the Project

This project uses Machine Learning to identify potentially malicious network traffic and distinguish it from normal traffic.

It uses the CIC-IDS2017 dataset and a Logistic Regression classification model.

Technologies Used

- Python
- Machine Learning
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Plotly

Features

- Network traffic analysis
- Normal and attack traffic classification
- Interactive Streamlit dashboard
- Performance evaluation
- Confusion matrix visualization
- Individual traffic predictions

Machine Learning Model

- Algorithm: Logistic Regression
- Feature Scaling: StandardScaler
- Dataset: CIC-IDS2017

How to Run

1. Clone or download this repository.

2. Install the required libraries:
   
   "pip install -r requirements.txt"

3. Run the application:
   
   "streamlit run app.py"

4. Upload a compatible network traffic CSV file to view predictions.

Project Files

- "main.py" – Model training
- "app.py" – Streamlit dashboard
- "network_attack_model.pkl" – Trained model
- "model_features.pkl" – Selected features
- "scaler.pkl" – StandardScaler
- "requirements.txt" – Required libraries

Note: The CIC-IDS2017 dataset is not included in this repository. Obtain it separately. The uploaded CSV must contain the features expected by the trained model.

Author

Created as a Machine Learning project.twork-Attack-Detection
Machine Learning Based Network Attack Detection System
