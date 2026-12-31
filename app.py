
import streamlit as st
import pandas as pd
import numpy as np

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page configuration
st.set_page_config(
    page_title="Concrete Strength Predictor",
    page_icon="🏗️",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}
h1 {
    color: #17365D;
}
.stButton>button {
    background-color: #17365D;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# Load dataset and train model
@st.cache_resource
def train_model():
    dataset = fetch_ucirepo(id=165)

    X = dataset.data.features
    y = dataset.data.targets.iloc[:, 0]

    X = X.apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")

    data = pd.concat([X, y.rename("Strength")], axis=1)
    data = data.dropna()

    X = data.drop(columns=["Strength"])
    y = data["Strength"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    return model, X.columns, mae, mse, rmse, r2, len(data)


try:
    model, features, mae, mse, rmse, r2, total_rows = train_model()

    # Header
    st.title("🏗️ Concrete Compressive Strength Predictor")
    st.markdown(
        "### Multiple Linear Regression Based Prediction System"
    )

    st.write(
        "Predict concrete compressive strength using "
        "eight concrete mixture parameters."
    )

    st.divider()

    # Model information
    st.subheader("📊 Model Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("MAE", f"{mae:.3f}")
    c2.metric("MSE", f"{mse:.3f}")
    c3.metric("RMSE", f"{rmse:.3f}")
    c4.metric("R² Score", f"{r2:.3f}")

    st.caption(f"Dataset observations: {total_rows}")

    st.divider()

    # Input section
    st.subheader("🧪 Enter Concrete Mixture Details")

    col1, col2 = st.columns(2)

    with col1:
        cement = st.number_input(
            "Cement (kg/m³)", min_value=0.0,
            value=300.0, step=10.0
        )

        slag = st.number_input(
            "Blast Furnace Slag (kg/m³)",
            min_value=0.0, value=100.0, step=10.0
        )

        fly_ash = st.number_input(
            "Fly Ash (kg/m³)",
            min_value=0.0, value=50.0, step=10.0
        )

        water = st.number_input(
            "Water (kg/m³)",
            min_value=0.0, value=180.0, step=5.0
        )

    with col2:
        superplasticizer = st.number_input(
            "Superplasticizer (kg/m³)",
            min_value=0.0, value=5.0, step=1.0
        )

        coarse = st.number_input(
            "Coarse Aggregate (kg/m³)",
            min_value=0.0, value=1000.0, step=10.0
        )

        fine = st.number_input(
            "Fine Aggregate (kg/m³)",
            min_value=0.0, value=750.0, step=10.0
        )

        age = st.number_input(
            "Age (days)",
            min_value=1, value=28, step=1
        )

    st.divider()

    # Prediction
    if st.button("🔍 Predict Concrete Strength"):

        input_data = pd.DataFrame([[
            cement, slag, fly_ash, water,
            superplasticizer, coarse, fine, age
        ]], columns=features)

        prediction = model.predict(input_data)[0]

        st.success("Prediction completed successfully!")

        st.subheader("🎯 Predicted Compressive Strength")

        st.metric(
            "Concrete Strength",
            f"{prediction:.2f} MPa"
        )

        st.info(
            "This prediction is generated using a trained "
            "Multiple Linear Regression model."
        )

        st.caption(
            "Academic project only. Actual concrete strength "
            "must be verified through laboratory testing."
        )

    st.divider()

    st.subheader("ℹ️ About This Project")

    st.write("""
    **Algorithm:** Multiple Linear Regression

    **Dataset:** UCI Concrete Compressive Strength

    **Input Features:** 8

    **Target Variable:** Concrete Compressive Strength (MPa)

    **Train-Test Split:** 80:20

    **Evaluation:** MAE, MSE, RMSE and R² Score

    **Developed by:** Tanvi Mali

    **Roll Number:** AD3232
    """)

except Exception as e:
    st.error("Unable to load the dataset or train the model.")
    st.write("Please check your internet connection and try again.")
    st.exception(e)
