import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model.pkl")

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)
# Professional Website Design
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #e0f2fe, #f8fafc);
}

h1 {
    color: #123c69;
    text-align: center;
    font-weight: bold;
}

h2, h3 {
    color: #164e63;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}
</style>
""", unsafe_allow_html=True)
# Heading
st.title("🎓 Student Performance Prediction")
st.write("Predict student performance using Machine Learning.")

st.divider()
# Performance Dashboard
df = pd.read_csv("students.csv")

total_students = len(df)
high_students = int((df["Result"] == 1).sum())
low_students = int((df["Result"] == 0).sum())

st.subheader("📊 Performance Dashboard")

col1, col2, col3 = st.columns(3)

col1.metric("Total Students", total_students)
col2.metric("High Performance", high_students)
col3.metric("Low Performance", low_students)
# Student Performance Pie Chart
chart_data = pd.DataFrame({
    "Performance": ["High Performance", "Low Performance"],
    "Students": [high_students, low_students]
})

st.subheader("📊 Student Performance Distribution")

st.vega_lite_chart(
    chart_data,
    {
        "mark": {"type": "arc", "innerRadius": 50},
        "encoding": {
            "theta": {"field": "Students", "type": "quantitative"},
            "color": {"field": "Performance", "type": "nominal"},
            "tooltip": [
                {"field": "Performance", "type": "nominal"},
                {"field": "Students", "type": "quantitative"}
            ]
        }
    },
    use_container_width=True
)
st.divider()
# Student inputs
st.subheader("Enter Student Details")

hours = st.number_input(
    "Hours Studied",
    min_value=0.0,
    max_value=24.0,
    value=5.0
)

attendance = st.number_input(
    "Attendance (%)",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

previous_score = st.number_input(
    "Previous Score",
    min_value=0.0,
    max_value=100.0,
    value=60.0
)

# Prediction button
if st.button("Predict Performance"):
    
    input_data = pd.DataFrame([{
        "Hours_Studied": hours,
        "Attendance": attendance,
        "Previous_Score": previous_score
    }])

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
     st.success("High Performance Expected! 🎉")
else:
    st.warning("Low Performance Expected.")

    st.info(
        "0 and 1 represent the classes "
        "defined in the training dataset."
    )