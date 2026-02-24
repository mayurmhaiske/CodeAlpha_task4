import streamlit as st
import numpy as np
import joblib

# ----------------------------
# Load Trained Model
# ----------------------------
model = joblib.load("model.pkl")

# ----------------------------
# App Title
# ----------------------------
st.set_page_config(page_title="Advertising Sales Prediction App")

st.title("📊 Advertising Sales Prediction")
st.markdown("Predict Sales based on TV, Radio, and Newspaper advertising budgets.")

# ----------------------------
# Sidebar Inputs
# ----------------------------
st.sidebar.header("Enter Advertising Budget")

tv = st.sidebar.number_input("TV Advertising Budget", min_value=0.0, step=0.1)
radio = st.sidebar.number_input("Radio Advertising Budget", min_value=0.0, step=0.1)
newspaper = st.sidebar.number_input("Newspaper Advertising Budget", min_value=0.0, step=0.1)

# ----------------------------
# Prediction Button
# ----------------------------
if st.button("Predict Sales"):
    
    # Create input array
    input_data = np.array([[tv, radio, newspaper]])
    
    # Make prediction
    prediction = model.predict(input_data)
    
    # Display Result
    st.success(f"📈 Predicted Sales: {prediction[0]:.2f}")

# ----------------------------
# Footer
# ----------------------------
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit & Scikit-Learn")
