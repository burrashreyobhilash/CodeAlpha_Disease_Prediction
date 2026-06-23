import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# 1. Page Configuration
st.set_page_config(
    page_title="Disease Prediction Dashboard",
    page_icon="🩺",
    layout="centered"
)

# Custom CSS for clinical and clean aesthetics
st.markdown("""
    <style>
    .main {
        background-color: #fcfcfc;
    }
    .stButton>button {
        width: 100%;
        background-color: #028090;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        border: none;
    }
    .stButton>button:hover {
        background-color: #00707e;
        color: white;
    }
    .metric-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.04);
        border: 1px solid #eef1f6;
        text-align: center;
        margin-bottom: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🩺 Breast Cancer Predictor")
st.write("Evaluate clinical cell measurements to classify tumors as benign (healthy) or malignant (cancerous) using SVM / Random Forest.")

MODEL_PATH = "disease_prediction_model.joblib"

# 2. Check if model exists
if not os.path.exists(MODEL_PATH):
    st.warning("⚠️ The Machine Learning model has not been trained yet.")
    st.info("Click the button below to train the model on the clinical breast cancer dataset.")
    
    if st.button("🚀 Train Model Now"):
        with st.spinner("Training best ML model..."):
            try:
                import train
                train.main()
                st.success("🎉 Model trained successfully! Refreshing dashboard...")
                if hasattr(st, "rerun"):
                    st.rerun()
                else:
                    st.experimental_rerun()
            except Exception as e:
                st.error(f"Failed to train model: {e}")
                
else:
    # 3. Load Model Package
    @st.cache_resource
    def load_model_package():
        return joblib.load(MODEL_PATH)
        
    pkg = load_model_package()
    model = pkg['model']
    scaler = pkg['scaler']
    use_scaling = pkg['use_scaling']
    feature_names = pkg['feature_names']
    feature_means = pkg['feature_means']
    
    st.success(f"🤖 Loaded trained model: **{pkg['model_name']}** (Test Accuracy: **{pkg['accuracy']*100:.2f}%**)")

    # 4. Input Form
    st.subheader("📋 Enter Cell Nucleus Measurements")
    st.info("Input the primary cell characteristics below. Other secondary features will be auto-filled with mean values.")

    col1, col2 = st.columns(2)
    
    with col1:
        # We allow custom inputs for the most diagnostic features
        radius = st.slider("Mean Radius (Cell Size)", 5.0, 30.0, 14.0, step=0.1)
        perimeter = st.slider("Mean Perimeter", 40.0, 200.0, 90.0, step=0.1)
        area = st.slider("Mean Area", 100.0, 2500.0, 650.0, step=10.0)

    with col2:
        texture = st.slider("Mean Texture (Gray Scale)", 8.0, 40.0, 19.0, step=0.1)
        smoothness = st.slider("Mean Smoothness (Radius Variation)", 0.05, 0.20, 0.10, step=0.01)
        concavity = st.slider("Mean Concavity (Tumor Indentation)", 0.00, 0.50, 0.08, step=0.01)

    # 5. Prediction Logic
    if st.button("🩺 Run Diagnostic Assessment"):
        # Construct the full feature vector of length 30
        input_dict = feature_means.copy() # Start with training means
        
        # Override with user selected slider values
        input_dict['mean radius'] = radius
        input_dict['mean texture'] = texture
        input_dict['mean perimeter'] = perimeter
        input_dict['mean area'] = area
        input_dict['mean smoothness'] = smoothness
        input_dict['mean concavity'] = concavity
        
        # Make DataFrame with features in correct order
        input_df = pd.DataFrame([input_dict])[feature_names]
        
        # Scale if required (e.g. for SVM)
        if use_scaling and scaler is not None:
            input_data = scaler.transform(input_df)
        else:
            input_data = input_df.values
            
        # Predict
        prediction = model.predict(input_data)[0] # 0 = malignant, 1 = benign
        probabilities = model.predict_proba(input_data)[0]
        
        # Probabilities
        benign_proba = probabilities[1]
        malignant_proba = probabilities[0]
        
        st.write("---")
        st.subheader("📊 Diagnostic Output")
        
        if prediction == 1:
            st.success("### ✅ BENIGN (Healthy/Non-Cancerous)")
            st.markdown(
                f"""
                <div class="metric-card">
                    <span style="font-size: 1.1rem; color: #6c757d;">Confidence Level</span>
                    <h1 style="color: #2a9d8f; margin: 0.5rem 0;">{benign_proba * 100:.1f}% Benign</h1>
                    <span style="color: #2a9d8f; font-weight: bold;">Low-risk profile detected</span>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.info("The measurements fall within healthy baseline cell standard structures. No malignant characteristics detected.")
        else:
            st.error("### ⚠️ MALIGNANT (Potential Cancerous Growth)")
            st.markdown(
                f"""
                <div class="metric-card">
                    <span style="font-size: 1.1rem; color: #6c757d;">Confidence Level</span>
                    <h1 style="color: #e76f51; margin: 0.5rem 0;">{malignant_proba * 100:.1f}% Malignant</h1>
                    <span style="color: #e76f51; font-weight: bold;">High-risk profile detected</span>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.warning("🚨 The input features are highly correlated with malignant cell records. Clinical inspection is advised.")
            
        # Display Feature Table
        with st.expander("🔍 View Submitted Cell Features"):
            st.table(pd.DataFrame({
                "Measurement Type": ["Mean Radius", "Mean Texture", "Mean Perimeter", "Mean Area", "Mean Smoothness", "Mean Concavity"],
                "Input Value": [f"{radius:.2f} mm", f"{texture:.2f}", f"{perimeter:.2f} mm", f"{area:.1f} sq_mm", f"{smoothness:.3f}", f"{concavity:.3f}"]
            }))
