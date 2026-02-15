import streamlit as st
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

st.set_page_config(page_title="Breast Cancer App")

st.title("Breast Cancer Classification App")

# ----------------------------
# Load saved models
# ----------------------------
with open("model/saved_models.pkl", "rb") as f:
    models, scaler, results, feature_names = pickle.load(f)

# ----------------------------
# Display model comparison table
# ----------------------------
st.subheader("Model Performance Comparison")

metrics_df = pd.DataFrame(results).T
st.dataframe(metrics_df, use_container_width=True)

# ----------------------------
# CSV Format Instructions
# ----------------------------
st.markdown("""
### 📄 Test CSV Format Guidelines
- Must contain **30 feature columns**
- Optional: `target` column (will be removed internally)
- Column names must match training feature names exactly
- Extra columns (like index) will be ignored automatically
""")

# ----------------------------
# Feature Names Dropdown
# ----------------------------
with st.expander("🔎 Click to View Required Feature Column Names"):
    st.write("Your CSV must contain the following 30 feature columns:")
    for i, feature in enumerate(feature_names, 1):
        st.write(f"{i}. {feature}")

# ----------------------------
# Model selection
# ----------------------------
selected_model = st.selectbox(
    "Select Model for Prediction",
    list(models.keys())
)


# ----------------------------
# File Upload
# ----------------------------
uploaded_file = st.file_uploader(
    "Upload Test CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.write(f"📌 Uploaded file contains **{df.shape[1]} columns**.")
    st.write(f"📌 Model expects **{len(feature_names)} feature columns**.")

    # ----------------------------
    # Handle target column safely
    # ----------------------------
    if "target" in df.columns:
        st.info(
            "ℹ️ 'target' column detected. "
            "It will be removed internally before prediction."
        )
        y_true = df["target"]
        df = df.drop(columns=["target"])
    else:
        y_true = None

    # ----------------------------
    # Remove accidental index column
    # ----------------------------
    if "Unnamed: 0" in df.columns:
        st.info("ℹ️ Detected index column 'Unnamed: 0'. Removing internally.")
        df = df.drop(columns=["Unnamed: 0"])

    # ----------------------------
    # Feature validation
    # ----------------------------
    missing_features = set(feature_names) - set(df.columns)
    extra_features = set(df.columns) - set(feature_names)

    if missing_features:
        st.error(f"❌ Missing required features: {missing_features}")
        st.stop()

    if extra_features:
        st.warning(
            f"⚠️ Extra columns detected and ignored: {extra_features}"
        )

    # Keep only required features in correct order
    df = df[feature_names]

    # Final safety check
    if df.shape[1] != len(feature_names):
        st.error(
            f"❌ Feature mismatch after cleaning. "
            f"Expected {len(feature_names)}, got {df.shape[1]}."
        )
        st.stop()

    # ----------------------------
    # Make predictions
    # ----------------------------
    X = scaler.transform(df.values)
    model = models[selected_model]
    predictions = model.predict(X)

    st.subheader("Predictions")
    st.write(predictions)

    # ----------------------------
    # Confusion Matrix (if target exists)
    # ----------------------------
    if y_true is not None:
        st.subheader("Confusion Matrix")

        cm = confusion_matrix(y_true, predictions)

        fig, ax = plt.subplots()
        ConfusionMatrixDisplay(cm).plot(ax=ax)
        st.pyplot(fig)

        # ----------------------------
        # Actual vs Predicted Comparison Graph
        # ----------------------------
        st.subheader("Actual vs Predicted Class Distribution")

        comparison_df = pd.DataFrame({
            "Actual": y_true,
            "Predicted": predictions
        })

        actual_counts = comparison_df["Actual"].value_counts().sort_index()
        predicted_counts = comparison_df["Predicted"].value_counts().sort_index()

        comparison_counts = pd.DataFrame({
            "Actual Count": actual_counts,
            "Predicted Count": predicted_counts
        })

        fig2, ax2 = plt.subplots()
        comparison_counts.plot(kind="bar", ax=ax2)
        ax2.set_xlabel("Class (0 = Malignant, 1 = Benign)")
        ax2.set_ylabel("Number of Samples")
        ax2.set_title("Actual vs Predicted Class Counts")

        st.pyplot(fig2)

    
