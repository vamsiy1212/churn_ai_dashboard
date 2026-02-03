import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# Load and clean dataset
# -----------------------------
df = pd.read_csv("data/churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
df["Churn"] = df["Churn"].map({"Yes":1, "No":0})

# Encode categorical columns
categorical_cols = df.select_dtypes("object").columns
for col in categorical_cols:
    df[col] = LabelEncoder().fit_transform(df[col])

# Split features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# -----------------------------
# Streamlit App
# -----------------------------
st.set_page_config(page_title="Customer Churn Dashboard", layout="wide")
st.title("📊 Customer Churn Prediction & Analytics Dashboard")

# Sidebar navigation
option = st.sidebar.selectbox("Choose Page", ["Predict Churn", "Data Analytics", "Feature Importance"])

# -----------------------------
# Page 1: Predict Churn
# -----------------------------
if option == "Predict Churn":
    st.header("Predict if a customer will churn")
    
    # Input form
    input_data = {}
    with st.form("customer_input"):
        for col in X.columns:
            if col in df.select_dtypes("int64").columns or col in df.select_dtypes("float64").columns:
                input_data[col] = st.number_input(col, float(df[col].min()), float(df[col].max()), float(df[col].mean()))
            else:
                input_data[col] = st.selectbox(col, df[col].unique())
        submitted = st.form_submit_button("Predict Churn")
        
        if submitted:
            input_df = pd.DataFrame([input_data])
            prediction = model.predict(input_df)[0]
            result = "Customer will Churn 🚨" if prediction == 1 else "Customer will NOT Churn ✅"
            st.success(result)

# -----------------------------
# Page 2: Data Analytics
# -----------------------------
elif option == "Data Analytics":
    st.header("Data Insights & Charts")
    
    st.subheader("1️⃣ Churn Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x="Churn", data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("2️⃣ Monthly Charges vs Churn")
    fig, ax = plt.subplots()
    sns.boxplot(x="Churn", y="MonthlyCharges", data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("3️⃣ Tenure vs Churn")
    fig, ax = plt.subplots()
    sns.boxplot(x="Churn", y="tenure", data=df, ax=ax)
    st.pyplot(fig)
    
    st.subheader("4️⃣ Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10,6))
    sns.heatmap(df.select_dtypes("number").corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# -----------------------------
# Page 3: Feature Importance
# -----------------------------
elif option == "Feature Importance":
    st.header("Top Features influencing Churn")
    importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    
    st.bar_chart(importance)
    st.write("Feature importance values:")
    st.dataframe(importance)
