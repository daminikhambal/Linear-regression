
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
import matplotlib.pyplot as plt
import io
import base64

# Try optional XGBoost
try:
    from xgboost import XGBRegressor, XGBClassifier
    xgb_available = True
except Exception:
    xgb_available = False

st.set_page_config(page_title="Auto ML Trainer", layout="wide")
st.title("🧪 Auto ML Trainer — Choose X, Y, Model, Train & Evaluate")

st.markdown("""
Upload a CSV, select feature columns (X) and target (Y). The app will detect whether the task is
**Regression** (numeric target) or **Classification** (categorical/integer target) and offer appropriate models.
""")

uploaded = st.file_uploader("📥 Upload CSV file", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV file to get started. (Try a small dataset like iris or a regression dataset.)")
    st.stop()

df = pd.read_csv(uploaded)
st.write("### Dataset Preview", df.head())

all_cols = df.columns.tolist()

st.sidebar.header("Feature / Target Selection")
x_cols = st.sidebar.multiselect("Select feature columns (X)", all_cols, default=all_cols[:-1])
y_col = st.sidebar.selectbox("Select target column (Y)", all_cols, index=len(all_cols)-1)

if not x_cols or not y_col:
    st.error("Please select at least one feature and one target column.")
    st.stop()

X_raw = df[x_cols].copy()
y_raw = df[y_col].copy()

# Detect task type
is_regression = pd.api.types.is_numeric_dtype(y_raw) and (y_raw.nunique() > 10)
# If numeric but few uniques treat as classification; else classification for non-numeric
if pd.api.types.is_numeric_dtype(y_raw) and y_raw.nunique() <= 10:
    is_regression = False
if not pd.api.types.is_numeric_dtype(y_raw):
    is_regression = False

task = "Regression" if is_regression else "Classification"
st.write(f"**Detected task:** {task}")

st.sidebar.header("Model & Training Options")
if is_regression:
    model_choice = st.sidebar.selectbox("Choose Model", [
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "KNN Regressor",
        "SVR",
        "Gradient Boosting"
    ] + (["XGBoost"] if xgb_available else []))
else:
    model_choice = st.sidebar.selectbox("Choose Model", [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "KNN Classifier",
        "SVM (RBF)",
        "Naive Bayes",
        "Gradient Boosting"
    ] + (["XGBoost"] if xgb_available else []))

test_size = st.sidebar.slider("Test size (fraction)", 0.05, 0.5, 0.3)
random_state = st.sidebar.number_input("Random state (seed)", value=42, step=1)

# Simple preprocessing: drop rows with missing y, fill numeric missing with median, categorical with mode
data = pd.concat([X_raw, y_raw], axis=1).dropna(subset=[y_col])
X = data[x_cols].copy()
y = data[y_col].copy()

# Handle categorical features in X via get_dummies
X = pd.get_dummies(X, drop_first=True)

# Encode y for classification
label_encoder = None
if not is_regression:
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y.astype(str))

# Scale numeric features for some models
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=test_size, random_state=random_state)

# Initialize model
model = None
if task == "Regression":
    if model_choice == "Linear Regression":
        model = LinearRegression()
    elif model_choice == "Decision Tree":
        model = DecisionTreeRegressor(random_state=random_state)
    elif model_choice == "Random Forest":
        model = RandomForestRegressor(random_state=random_state, n_estimators=100)
    elif model_choice == "KNN Regressor":
        model = KNeighborsRegressor()
    elif model_choice == "SVR":
        model = SVR()
    elif model_choice == "Gradient Boosting":
        model = GradientBoostingRegressor(random_state=random_state)
    elif model_choice == "XGBoost" and xgb_available:
        model = XGBRegressor(random_state=random_state, verbosity=0)
else:
    if model_choice == "Logistic Regression":
        model = LogisticRegression(max_iter=1000)
    elif model_choice == "Decision Tree":
        model = DecisionTreeClassifier(random_state=random_state)
    elif model_choice == "Random Forest":
        model = RandomForestClassifier(random_state=random_state, n_estimators=100)
    elif model_choice == "KNN Classifier":
        model = KNeighborsClassifier()
    elif model_choice == "SVM (RBF)":
        model = SVC(probability=True)
    elif model_choice == "Naive Bayes":
        model = GaussianNB()
    elif model_choice == "Gradient Boosting":
        model = GradientBoostingClassifier(random_state=random_state)
    elif model_choice == "XGBoost" and xgb_available:
        model = XGBClassifier(random_state=random_state, use_label_encoder=False, eval_metric='logloss')

st.write("### Selected Model")
st.write(model_choice)

if st.button("🔁 Train & Evaluate Model"):
    with st.spinner("Training model..."):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    st.success("Training completed!")

    if task == "Regression":
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        st.subheader("Regression Metrics")
        st.write(f"Mean Squared Error (MSE): **{mse:.4f}**")
        st.write(f"Root MSE: **{rmse:.4f}**")
        st.write(f"R² Score: **{r2:.4f}**")

        # Show sample predictions
        res_df = pd.DataFrame({
            "y_true": y_test,
            "y_pred": y_pred
        }).reset_index(drop=True)
        st.write("### Sample Predictions", res_df.head(10))

        # Feature importances (if tree-based)
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False).head(20)
            st.write("### Feature Importances (top 20)")
            st.bar_chart(feat_imp)

    else:
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        st.subheader("Classification Metrics")
        st.write(f"Accuracy: **{acc:.4f}**")
        st.write(f"Precision (weighted): **{prec:.4f}**")
        st.write(f"Recall (weighted): **{rec:.4f}**")
        st.write(f"F1-score (weighted): **{f1:.4f}**")

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        st.write("### Confusion Matrix")
        fig, ax = plt.subplots()
        ax.imshow(cm)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks(range(len(cm)))
        ax.set_yticks(range(len(cm)))
        for (i, j), val in np.ndenumerate(cm):
            ax.text(j, i, int(val), ha='center', va='center')
        st.pyplot(fig)

        # If label encoder present, show mapping
        if label_encoder is not None:
            mapping = dict(enumerate(label_encoder.classes_))
            st.write("Label mapping (encoded -> original):", mapping)

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False).head(20)
            st.write("### Feature Importances (top 20)")
            st.bar_chart(feat_imp)

    # Allow user to download the trained model as a pickle
    import pickle
    buf = io.BytesIO()
    pickle.dump({
        "model": model,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "features": X.columns.tolist(),
        "task": task
    }, buf)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    href = f'<a href="data:application/octet-stream;base64,{b64}" download="trained_model.pkl">Download trained model (pickle)</a>'
    st.markdown(href, unsafe_allow_html=True)

st.markdown("---")
st.write("## Notes")
st.write("""
- The app applies one-hot encoding to categorical features and standard scaling.
- Task type is auto-detected but you can preprocess your data beforehand if needed.
- XGBoost models are available only if xgboost is installed in the environment.
- For large datasets you may want to sample before uploading to Streamlit.
""")
