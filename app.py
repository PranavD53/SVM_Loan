import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ----------------------------
# 1️⃣ App Title & Description
# ----------------------------
st.set_page_config(page_title="Smart Loan Approval System")

st.title("Smart Loan Approval System")
st.write("This system uses Support Vector Machines to predict loan approval.")


df=pd.read_csv("loan_train.csv")

for cols in df.columns:
  if df[cols].dtype=='object':
    df[cols]=df[cols].fillna(df[cols].mode()[0])
  else:
    df[cols]=df[cols].fillna(df[cols].median())

from sklearn.preprocessing import LabelEncoder
# Encode categorical variables
label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
  le = LabelEncoder()
  df[col] = le.fit_transform(df[col])
  label_encoders[col] = le

# Define features and target variable
X = df[['ApplicantIncome','LoanAmount','Credit_History','Self_Employed']]
y = df ['Loan_Status']

from sklearn.model_selection import train_test_split
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train SVM with RBF Kernel
svm_rbf = SVC(kernel='rbf', C=1, gamma='scale',probability=True)
svm_rbf.fit(X_train, y_train)
y_pred_rbf = svm_rbf.predict(X_test)

# Train SVM with Polynomial Kernel
svm_poly = SVC(kernel='poly', degree=3, C=1,probability=True)
svm_poly.fit(X_train, y_train)
y_pred_poly = svm_poly.predict(X_test)

# Train SVM with Linear Kernel
svm_linear = SVC(kernel='linear', C=1,probability=True)
svm_linear.fit(X_train, y_train)
y_pred_linear = svm_linear.predict(X_test)
# ----------------------------
# 5️⃣ Input Section
# ----------------------------
st.sidebar.header("Applicant Information")

applicant_income = st.sidebar.number_input("Applicant Income", min_value=0, value=5000, step=500)
loan_amount = st.sidebar.number_input("Loan Amount", min_value=0, value=100, step=50)

credit_history = st.sidebar.selectbox("Credit History", ["Yes", "No"])
self_employed = st.sidebar.selectbox("Self Employed", ["Yes", "No"])

# ----------------------------
# 7️⃣ Model Selection
# ----------------------------
st.sidebar.header("Model Selection")
kernel = st.sidebar.radio("Choose SVM Kernel",
                          ("Linear SVM", "Polynomial SVM", "RBF SVM"))

# ----------------------------
# 8️⃣ Predict Button
# ----------------------------
predict_btn = st.sidebar.button("Check Loan Eligibility")

if predict_btn:

    # Convert to model format
    credit = 1 if credit_history == "Yes" else 0
    self_emp = 1 if self_employed == "Yes" else 0

    input_data = np.array([[applicant_income, loan_amount, credit, self_emp]])
    input_scaled = scaler.transform(input_data)

    # Select model
    if kernel == "Linear SVM":
        model = svm_linear
    elif kernel == "Polynomial SVM":
        model = svm_poly
    else:
        model = svm_rbf

    prediction = model.predict(input_scaled)[0]
    confidence = model.decision_function(input_scaled)[0]


    # Output
    if prediction == 1:
        st.markdown("<h2 style='color:green'>✅ Loan Approved</h2>", unsafe_allow_html=True)
        st.write("Based on credit history and income pattern, the applicant is likely to repay the loan.")
    else:
        st.markdown("<h2 style='color:red'>❌ Loan Rejected</h2>", unsafe_allow_html=True)
        st.write("Based on credit history and income pattern, the applicant is unlikely to repay the loan.")

    st.write(f"**Kernel Used:** {kernel}")
    st.write(f"**Confidence Score:** {confidence:.2f}")