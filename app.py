import streamlit as st
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

st.title("Breast Cancer Classification ML App")

# Load saved models
with open("model/saved_models.pkl", "rb") as f:
    models, scaler, results, feature_names = pickle.load(f)

st.subheader("Model Performance Comparison")

metrics_df = pd.DataFrame(results).T
st.dataframe(metrics_df)

selected_model = st.selectbox("Select Model", list(models.keys()))

uploaded_file = st.file_uploader("Upload Test CSV File", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if df.shape[1] != len(feature_names):
        st.error("Incorrect number of features.")
    else:
        X = scaler.transform(df.values)
        model = models[selected_model]
        predictions = model.predict(X)

        st.subheader("Predictions")
        st.write(predictions)

        if "target" in df.columns:
            y_true = df["target"]
            cm = confusion_matrix(y_true, predictions)

            fig, ax = plt.subplots()
            ConfusionMatrixDisplay(cm).plot(ax=ax)
            st.pyplot(fig)