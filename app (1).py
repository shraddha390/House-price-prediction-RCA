"""
House Price Prediction & Classification System
Educational RCA working model: Linear Regression + Decision Tree Classifier.

IMPORTANT:
- The included dataset is synthetic and intended for academic demonstration only.
- It is NOT a source of real property valuations or investment advice.
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

st.set_page_config(page_title="House Price AI", page_icon="🏠", layout="wide")

@st.cache_data
def make_demo_data(n=1200, seed=42):
    """Create a reproducible synthetic dataset for classroom demonstration."""
    rng = np.random.default_rng(seed)
    area = rng.integers(450, 3501, n)
    bedrooms = np.clip(np.round(area / 520 + rng.normal(0, 0.8, n)), 1, 6).astype(int)
    bathrooms = np.clip(bedrooms - rng.integers(0, 2, n), 1, 5).astype(int)
    age = rng.integers(0, 41, n)
    location = rng.choice(["Peripheral", "Suburban", "City Centre"], n, p=[0.30, 0.45, 0.25])
    location_rate = pd.Series(location).map({
        "Peripheral": 0, "Suburban": 900, "City Centre": 1900
    }).to_numpy()
    # Price is in illustrative Indian rupees. Random noise avoids a perfectly simple relationship.
    price = (
        1800000 + area * 4200 + bedrooms * 350000 + bathrooms * 180000
        - age * 28000 + location_rate * area
        + rng.normal(0, 900000, n)
    )
    price = np.maximum(price, 900000).round(-3)
    df = pd.DataFrame({
        "Area_sqft": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Age_years": age,
        "Location": location,
        "Price_INR": price
    })
    # Classification target derived from the synthetic price distribution.
    low, high = df["Price_INR"].quantile([0.33, 0.67])
    df["Price_Category"] = pd.cut(
        df["Price_INR"], bins=[-np.inf, low, high, np.inf],
        labels=["Affordable", "Moderate", "Expensive"]
    ).astype(str)
    return df

@st.cache_resource
def train_models():
    df = make_demo_data()
    features = ["Area_sqft", "Bedrooms", "Bathrooms", "Age_years", "Location"]
    numeric = ["Area_sqft", "Bedrooms", "Bathrooms", "Age_years"]
    categorical = ["Location"]
    X = df[features]
    y_reg = df["Price_INR"]
    y_cls = df["Price_Category"]

    X_train, X_test, yreg_train, yreg_test, ycls_train, ycls_test = train_test_split(
        X, y_reg, y_cls, test_size=0.20, random_state=42, stratify=y_cls
    )
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ], remainder="passthrough")

    reg_model = Pipeline([
        ("prep", preprocessor),
        ("model", LinearRegression())
    ])
    cls_model = Pipeline([
        ("prep", preprocessor),
        ("model", DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=8, random_state=42
        ))
    ])
    reg_model.fit(X_train, yreg_train)
    cls_model.fit(X_train, ycls_train)

    reg_pred = reg_model.predict(X_test)
    cls_pred = cls_model.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(yreg_test, reg_pred),
        "rmse": np.sqrt(mean_squared_error(yreg_test, reg_pred)),
        "r2": r2_score(yreg_test, reg_pred),
        "accuracy": accuracy_score(ycls_test, cls_pred),
        "y_true": ycls_test,
        "y_pred": cls_pred
    }
    return df, reg_model, cls_model, metrics

df, reg_model, cls_model, metrics = train_models()

st.title("🏠 House Price Prediction & Classification")
st.caption("Regression and Classification Algorithms | Academic working model")
st.info(
    "Demo note: This application uses a generated synthetic dataset. "
    "Its prices and predictions are illustrative, not real-market estimates."
)

with st.sidebar:
    st.header("Enter house details")
    area = st.slider("Area (sq. ft.)", 450, 3500, 1200, 50)
    bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
    bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4, 5], index=1)
    age = st.slider("Property age (years)", 0, 40, 5)
    location = st.selectbox("Location type", ["Peripheral", "Suburban", "City Centre"])
    predict = st.button("Predict house price", type="primary", use_container_width=True)

tab1, tab2, tab3 = st.tabs(["🏡 Prediction", "📊 Model performance", "📁 Dataset"])

with tab1:
    st.subheader("Prediction result")
    if predict:
        sample = pd.DataFrame([{
            "Area_sqft": area, "Bedrooms": bedrooms, "Bathrooms": bathrooms,
            "Age_years": age, "Location": location
        }])
        predicted_price = float(reg_model.predict(sample)[0])
        predicted_category = str(cls_model.predict(sample)[0])
        c1, c2 = st.columns(2)
        c1.metric("Predicted price (illustrative)", f"₹{predicted_price:,.0f}")
        c2.metric("Predicted price category", predicted_category)
        st.success("Both models have generated a result for the entered house details.")
        st.write("**Input summary**")
        st.dataframe(sample, use_container_width=True, hide_index=True)
    else:
        st.write("Choose the house details in the sidebar and click **Predict house price**.")
        st.markdown(
            "- **Linear Regression** estimates a continuous price.\n"
            "- **Decision Tree Classification** assigns a price category."
        )

with tab2:
    st.subheader("Evaluation on the held-out test set")
    a, b, c, d = st.columns(4)
    a.metric("MAE", f"₹{metrics['mae']:,.0f}")
    b.metric("RMSE", f"₹{metrics['rmse']:,.0f}")
    c.metric("R² score", f"{metrics['r2']:.3f}")
    d.metric("Classification accuracy", f"{metrics['accuracy']:.1%}")
    st.caption("Metrics are calculated from the synthetic demonstration dataset.")
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(
        metrics["y_true"], metrics["y_pred"],
        labels=["Affordable", "Moderate", "Expensive"],
        cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title("Decision Tree: Confusion Matrix")
    st.pyplot(fig)
    st.write("**Metric meaning**")
    st.markdown(
        "- MAE: average absolute prediction error, in rupees.\n"
        "- RMSE: error metric that penalizes larger errors more strongly.\n"
        "- R²: proportion of target variation explained by the regression model.\n"
        "- Accuracy: fraction of correctly classified test examples."
    )

with tab3:
    st.subheader("Sample dataset")
    st.dataframe(df.head(30), use_container_width=True)
    st.write("Dataset size:", f"{len(df):,} rows")
    st.download_button(
        "Download demo dataset (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="synthetic_house_prices.csv",
        mime="text/csv"
    )
    st.bar_chart(df.groupby("Price_Category")["Price_INR"].mean())
