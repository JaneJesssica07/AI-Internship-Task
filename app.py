import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
import json
from pathlib import Path

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Get project directory
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.main-header {
    font-size: 3rem;
    color: #6a0dad;
    text-align: center;
    font-weight: bold;
    margin-bottom: 20px;
}

.prediction-card {
    background-color: #f0f8ff;
    padding: 20px;
    border-radius: 10px;
    border-left: 5px solid #6a0dad;
    margin: 15px 0;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. DEFAULT MODEL INFORMATION
# ==================================================

DEFAULT_MODEL_INFO = {
    "model_type": "RandomForestClassifier",
    "accuracy": 0.90,
    "feature_names": [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
    ],
    "target_names": [
        "setosa",
        "versicolor",
        "virginica"
    ]
}


# ==================================================
# 4. FEATURE RANGES
# ==================================================
# These values are defined directly here.
# No feature_ranges.json is required.

FEATURE_RANGES = {
    "sepal_length": {
        "min": 4.0,
        "max": 8.0,
        "default": 5.8
    },

    "sepal_width": {
        "min": 2.0,
        "max": 4.5,
        "default": 3.0
    },

    "petal_length": {
        "min": 1.0,
        "max": 7.0,
        "default": 4.0
    },

    "petal_width": {
        "min": 0.1,
        "max": 2.5,
        "default": 1.2
    }
}


# ==================================================
# 5. LOAD MACHINE LEARNING MODEL
# ==================================================

@st.cache_resource
def load_model(model_format):

    try:

        if model_format == "joblib":

            model_path = MODEL_DIR / "iris_model.joblib"

            model = joblib.load(model_path)

        elif model_format == "pickle":

            model_path = MODEL_DIR / "iris_model.pickle"

            with open(model_path, "rb") as file:

                model = pickle.load(file)

        else:

            raise ValueError("Invalid model format")

        return model

    except Exception as e:

        return None, str(e)


# ==================================================
# 6. LOAD MODEL INFORMATION
# ==================================================

@st.cache_data
def load_model_info():

    try:

        info_path = MODEL_DIR / "model_info.json"

        with open(info_path, "r") as file:

            saved_info = json.load(file)

        if not isinstance(saved_info, dict):
            return DEFAULT_MODEL_INFO.copy()

        # Fill missing information with defaults
        model_info = DEFAULT_MODEL_INFO.copy()

        model_info.update(saved_info)

        if not isinstance(model_info.get("target_names"), list):
            model_info["target_names"] = (
                DEFAULT_MODEL_INFO["target_names"]
            )

        if not isinstance(model_info.get("feature_names"), list):
            model_info["feature_names"] = (
                DEFAULT_MODEL_INFO["feature_names"]
            )

        return model_info

    except (FileNotFoundError, json.JSONDecodeError, TypeError):

        return DEFAULT_MODEL_INFO.copy()


# ==================================================
# 7. LOAD APPLICATION DATA
# ==================================================

model_info = load_model_info()

# ==================================================
# 8. SIDEBAR SETTINGS
# ==================================================

with st.sidebar:

    st.title("⚙️ Settings")

    model_format = st.radio(
        "Model Format",
        ["joblib", "pickle"],
        help="Select the saved model format."
    )

    if st.button("🔄 Reload Model"):

        load_model.clear()

    st.divider()

    st.subheader("📊 Model Information")


# Load selected model
model_result = load_model(model_format)

if isinstance(model_result, tuple):

    model = None
    model_error = model_result[1]

else:

    model = model_result
    model_error = None


# Display model information
with st.sidebar:

    if model is not None:

        st.success("Model loaded successfully!")

    else:

        st.error("Model could not be loaded.")

        if model_error:
            st.caption(model_error)

    st.write(
        f"**Type:** {model_info.get('model_type', 'RandomForestClassifier')}"
    )

    accuracy = model_info.get("accuracy", 0.90)

    if isinstance(accuracy, (int, float)):

        if accuracy > 1:
            accuracy = accuracy / 100

        st.write(f"**Accuracy:** {accuracy:.1%}")

    st.write(
        f"**Features:** {len(model_info['feature_names'])}"
    )

    st.write(
        f"**Classes:** {len(model_info['target_names'])}"
    )


# ==================================================
# 9. MAIN HEADER
# ==================================================

st.markdown(
    '<h1 class="main-header">🌸 Iris Flower Classification</h1>',
    unsafe_allow_html=True
)

st.markdown("""
This application predicts the species of an Iris flower
based on its measurements using a Machine Learning model.

Adjust the sliders below to enter the flower measurements
and get your prediction!
""")


# ==================================================
# 10. INPUT FEATURES
# ==================================================

col1, col2 = st.columns([2, 1])

with col1:

    st.header("📝 Input Features")

    sepal_length = st.slider(
        "Sepal Length (cm)",
        min_value=FEATURE_RANGES["sepal_length"]["min"],
        max_value=FEATURE_RANGES["sepal_length"]["max"],
        value=FEATURE_RANGES["sepal_length"]["default"],
        step=0.1
    )

    sepal_width = st.slider(
        "Sepal Width (cm)",
        min_value=FEATURE_RANGES["sepal_width"]["min"],
        max_value=FEATURE_RANGES["sepal_width"]["max"],
        value=FEATURE_RANGES["sepal_width"]["default"],
        step=0.1
    )

    petal_length = st.slider(
        "Petal Length (cm)",
        min_value=FEATURE_RANGES["petal_length"]["min"],
        max_value=FEATURE_RANGES["petal_length"]["max"],
        value=FEATURE_RANGES["petal_length"]["default"],
        step=0.1
    )

    petal_width = st.slider(
        "Petal Width (cm)",
        min_value=FEATURE_RANGES["petal_width"]["min"],
        max_value=FEATURE_RANGES["petal_width"]["max"],
        value=FEATURE_RANGES["petal_width"]["default"],
        step=0.1
    )


# ==================================================
# 11. DISPLAY CURRENT VALUES
# ==================================================

with col2:

    st.header("📊 Current Values")

    features_df = pd.DataFrame({

        "Feature": [
            "Sepal Length",
            "Sepal Width",
            "Petal Length",
            "Petal Width"
        ],

        "Value (cm)": [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]

    })

    st.dataframe(
        features_df,
        hide_index=True,
        use_container_width=True
    )


# ==================================================
# 12. CREATE INPUT ARRAY
# ==================================================

input_features = np.array([[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]])


# ==================================================
# 13. PREDICTION BUTTON
# ==================================================

st.divider()

if st.button(
    "🎯 Predict Species",
    type="primary",
    use_container_width=True
):

    if model is None:

        st.error(
            "Model not loaded. Please check your models folder."
        )

    else:

        try:

            # Make prediction
            prediction = model.predict(input_features)

            predicted_class = prediction[0]

            # Get class names
            target_names = model_info["target_names"]

            # Convert numeric prediction to species name
            if isinstance(predicted_class, (int, np.integer)):

                predicted_index = int(predicted_class)

                if predicted_index < 0 or predicted_index >= len(target_names):
                    raise ValueError("Predicted class index is invalid.")

                species_name = target_names[predicted_index]

            else:

                species_name = str(predicted_class)

            # Display result
            st.markdown(
                '<div class="prediction-card">',
                unsafe_allow_html=True
            )

            st.subheader("📋 Prediction Result")

            st.success(
                f"Predicted Species: {str(species_name).upper()}"
            )

            st.markdown("</div>", unsafe_allow_html=True)

            # ======================================
            # CONFIDENCE SCORES
            # ======================================

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_features
                )[0]

                st.subheader("📈 Confidence Scores")

                if hasattr(model, "classes_"):

                    class_ids = list(model.classes_)

                else:

                    class_ids = list(range(len(probabilities)))

                for class_id, probability in zip(
                    class_ids, probabilities
                ):

                    if isinstance(class_id, (int, np.integer)):

                        if int(class_id) < len(target_names):
                            class_name = target_names[int(class_id)]
                        else:
                            class_name = str(class_id)

                    else:

                        class_name = str(class_id)

                    percentage = float(probability) * 100

                    st.write(f"**{class_name.capitalize()}**")

                    st.progress(
                        float(probability),
                        text=f"{percentage:.1f}%"
                    )

            else:

                st.info(
                    "This model does not support confidence scores."
                )

        except Exception as e:

            st.error(f"Prediction Error: {e}")


# ==================================================
# 14. ABOUT IRIS DATASET
# ==================================================

with st.expander("📚 About the Iris Dataset"):

    st.markdown("""
    The Iris dataset is a popular dataset used in
    Machine Learning and Statistics.

    ### Dataset Characteristics

    - Total samples: 150
    - Samples per species: 50
    - Features: 4
    - Classes: 3

    ### Species

    1. Iris Setosa
    2. Iris Versicolor
    3. Iris Virginica

    ### Features

    1. Sepal Length (cm)
    2. Sepal Width (cm)
    3. Petal Length (cm)
    4. Petal Width (cm)

    """)


# ==================================================
# 15. FOOTER
# ==================================================

st.markdown("---")

st.markdown("""
<div style="text-align: center;">

<p>🌸 Built with Streamlit and Scikit-learn</p>

<p>Iris Flower Classification Project</p>

</div>
""", unsafe_allow_html=True)