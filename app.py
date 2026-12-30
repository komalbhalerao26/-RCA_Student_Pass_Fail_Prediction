
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Student Pass Fail Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Pass/Fail Prediction Dashboard")
st.write("Predict student performance using Logistic Regression.")
st.divider()

# --------------------------------
# 2. LOAD DATASET
# --------------------------------

data = pd.read_csv("student_data.csv")

X = data[["Study_Hours", "Attendance"]].values.astype(float)
y = data["Result"].values.astype(float)

# --------------------------------
# 3. SPLIT DATASET
# --------------------------------

np.random.seed(42)

indices = np.random.permutation(len(X))
split = int(0.8 * len(X))

train_indices = indices[:split]
test_indices = indices[split:]

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

# --------------------------------
# 4. FEATURE SCALING
# --------------------------------

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

std[std == 0] = 1

X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std

# --------------------------------
# 5. LOGISTIC REGRESSION
# --------------------------------

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


weights = np.zeros(X_train_scaled.shape[1])
bias = 0.0

learning_rate = 0.1
iterations = 3000

for i in range(iterations):

    linear = np.dot(X_train_scaled, weights) + bias
    predictions = sigmoid(linear)

    dw = np.dot(
        X_train_scaled.T,
        predictions - y_train
    ) / len(y_train)

    db = np.mean(predictions - y_train)

    weights -= learning_rate * dw
    bias -= learning_rate * db


# --------------------------------
# 6. MODEL PREDICTION
# --------------------------------

test_probabilities = sigmoid(
    np.dot(X_test_scaled, weights) + bias
)

test_predictions = (test_probabilities >= 0.5).astype(int)

accuracy = np.mean(test_predictions == y_test)

# --------------------------------
# 7. DATASET OVERVIEW
# --------------------------------

st.header("1. Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Students", len(data))
col2.metric("Passed Students", int(np.sum(y == 1)))
col3.metric("Failed Students", int(np.sum(y == 0)))

with st.expander("View Student Dataset"):
    st.dataframe(data, use_container_width=True)

st.divider()

# --------------------------------
# 8. MODEL PERFORMANCE
# --------------------------------

st.header("2. Model Performance")

st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

st.divider()

# --------------------------------
# 9. STUDENT RESULT PREDICTION
# --------------------------------

st.header("3. Predict Student Result")

col1, col2 = st.columns(2)

with col1:
    study = st.slider(
        "Daily Study Hours",
        0.0, 12.0, 5.0, 0.5
    )

with col2:
    attendance = st.slider(
        "Attendance Percentage",
        0, 100, 75
    )

if st.button("Predict Student Result"):

    student = np.array([[study, attendance]])

    student_scaled = (student - mean) / std

    probability = sigmoid(
        np.dot(student_scaled, weights) + bias
    )[0]

    prediction = int(probability >= 0.5)

    if prediction == 1:
        st.success("🎉 Student is predicted to PASS!")
    else:
        st.error("Student is predicted to FAIL.")

    st.write(
        f"Probability of passing: {probability * 100:.2f}%"
    )

    st.progress(float(probability))

st.divider()

# --------------------------------
# 10. CONFUSION MATRIX
# --------------------------------

st.header("4. Confusion Matrix")

cm = np.zeros((2, 2), dtype=int)

for actual, predicted in zip(y_test, test_predictions):
    cm[int(actual), int(predicted)] += 1

fig, ax = plt.subplots()

ax.imshow(cm)

ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted Result")
ax.set_ylabel("Actual Result")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Fail", "Pass"])
ax.set_yticklabels(["Fail", "Pass"])

for i in range(2):
    for j in range(2):
        ax.text(
            j, i, cm[i, j],
            ha="center",
            va="center",
            fontsize=14
        )

st.pyplot(fig)
plt.close(fig)

st.divider()

st.caption("RCA Experiment 10 | Logistic Regression")

st.info(
    "This academic demonstration uses a small illustrative "
    "dataset and a Logistic Regression model implemented "
    "using NumPy."
)
