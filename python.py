import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import pickle

# Page configuration
st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction")
st.write("Predict house prices using Linear Regression with 5 key features")

# Create sample dataset - use this if you don't have a CSV
@st.cache_data
def create_sample_data():
    np.random.seed(42)
    n_samples = 200
    data = {
        'SqFt': np.random.randint(800, 4000, n_samples),
        'Bedrooms': np.random.randint(1, 6, n_samples),
        'Bathrooms': np.random.randint(1, 4, n_samples),
        'Age': np.random.randint(0, 50, n_samples),
        'Location_Score': np.random.randint(1, 11, n_samples)
    }
    # Price formula with realistic logic + noise
    data['Price'] = (data['SqFt'] * 200 +
                     data['Bedrooms'] * 50000 +
                     data['Bathrooms'] * 30000 -
                     data['Age'] * 1000 +
                     data['Location_Score'] * 25000 +
                     np.random.normal(0, 50000, n_samples))
    data['Price'] = np.clip(data['Price'], 500000, None) # Min price 5 lakhs
    return pd.DataFrame(data)

# Data Loading Section
st.subheader("1. Dataset")
use_sample = st.checkbox("Use sample dataset", value=True, help="Uncheck to upload your own CSV")

if use_sample:
    df = create_sample_data()
    st.info("Using generated sample data. Uncheck above to upload your CSV file.")
else:
    uploaded_file = st.file_uploader("Upload your house data CSV", type="csv")
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success("CSV loaded successfully!")
    else:
        st.warning("Please upload a CSV file or use sample dataset")
        st.stop()

st.write("**Dataset Preview:**")
st.dataframe(df.head(), use_container_width=True)

# Model Training Section
st.subheader("2. Train Model")

# Define features and target
required_cols = ['SqFt', 'Bedrooms', 'Bathrooms', 'Age', 'Location_Score', 'Price']
if not all(col in df.columns for col in required_cols):
    st.error(f"Dataset must contain these columns: {required_cols}")
    st.stop()

X = df[['SqFt', 'Bedrooms', 'Bathrooms', 'Age', 'Location_Score']]
y = df['Price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Evaluate model
y_pred = model.predict(X_test_scaled)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

col1, col2, col3 = st.columns(3)
col1.metric("Mean Absolute Error", f"₹{mae:,.0f}")
col2.metric("R² Score", f"{r2:.3f}")
col3.metric("Training Samples", len(X_train))
st.success("✅ Model trained successfully!")

# Save model and scaler for future use
with open('house_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Prediction Interface
st.subheader("3. Predict Your House Price")
st.write("Enter house details below:")

col1, col2 = st.columns(2)
with col1:
    sqft = st.number_input("Square Feet", min_value=500, max_value=10000, value=1500, step=50)
    bedrooms = st.slider("Number of Bedrooms", 1, 6, 3)
    bathrooms = st.slider("Number of Bathrooms", 1, 5, 2)
with col2:
    age = st.slider("House Age (years)", 0, 50, 10)
    location = st.slider("Location Score (1=Poor, 10=Excellent)", 1, 10, 7)

if st.button("Predict Price", type="primary", use_container_width=True):
    input_data = np.array([[sqft, bedrooms, bathrooms, age, location]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    st.balloons()
    st.subheader(f"🏡 Estimated Price: ₹{prediction:,.0f}")

    # Show feature impact
    st.write("**Feature Importance:**")
    coef_df = pd.DataFrame({
        'Feature': X.columns,
        'Impact on Price': model.coef_
    }).sort_values('Impact on Price', ascending=False)
    st.bar_chart(coef_df.set_index('Feature'))

st.markdown("---")
st.caption("Built with Streamlit + Scikit-learn | Linear Regression Model")