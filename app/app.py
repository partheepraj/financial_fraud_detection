import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import shap
import matplotlib.pyplot as plt
from pathlib import Path

try:
    from lime.lime_tabular import LimeTabularExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="AI Analytics Platform",
    page_icon="📊",
    layout="wide"
)

# ======================================
# SESSION STATE INITIALIZATION
# ======================================

if "uploaded_df" not in st.session_state:
    st.session_state.uploaded_df = None
if "model" not in st.session_state:
    st.session_state.model = None
if "X_train" not in st.session_state:
    st.session_state.X_train = None
if "X_test" not in st.session_state:
    st.session_state.X_test = None
if "y_test" not in st.session_state:
    st.session_state.y_test = None
if "target_column" not in st.session_state:
    st.session_state.target_column = None
if "metrics" not in st.session_state:
    st.session_state.metrics = {}

# ======================================
# HELPER FUNCTIONS
# ======================================

@st.cache_data
def load_default_data():
    """Load default creditcard.csv"""
    return pd.read_csv("data/creditcard.csv")

def get_current_dataset():
    """Get either uploaded or default dataset"""
    if st.session_state.uploaded_df is not None:
        return st.session_state.uploaded_df
    return load_default_data()

def train_xgboost_model(X_train, y_train, X_test, y_test):
    """Train XGBoost model"""
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0)
    }
    
    return model, metrics

@st.cache_data
def compute_shap_values(_model, X):
    """Compute SHAP values and cache results."""
    explainer = shap.TreeExplainer(_model)
    return explainer.shap_values(X)

# ======================================
# SIDEBAR
# ======================================

st.sidebar.title("📊 AI Analytics Platform")

# File Uploader
st.sidebar.subheader("📁 Upload Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        st.session_state.uploaded_df = pd.read_csv(uploaded_file)
        st.sidebar.success("✅ Dataset uploaded successfully!")
    except Exception as e:
        st.sidebar.error(f"Error loading file: {e}")

# Navigation
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Data Analysis",
        "Dataset Profiling",
        "Visualizations",
        "ML Training",
        "Explainability",
        "Prediction",
        "Model Performance",
        "About"
    ]
)

# ======================================
# DASHBOARD PAGE
# ======================================

if page == "Dashboard":
    st.title("📊 Dashboard")
    
    df = get_current_dataset()
    
    if df is not None and len(df) > 0:
        st.subheader("Dataset Overview")
        
        col1, col2, col3 = st.columns(3)
        
        col1.metric(
            "Total Rows",
            f"{len(df):,}"
        )
        
        col2.metric(
            "Total Columns",
            f"{len(df.columns)}"
        )
        
        col3.metric(
            "Missing Values",
            f"{df.isnull().sum().sum()}"
        )
        
        st.divider()
        
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), width='stretch')
        
        st.divider()
        
        # Check for Class column (target)
        if "Class" in df.columns:
            st.subheader("Class Distribution")
            
            class_dist = df["Class"].value_counts().reset_index()
            class_dist.columns = ["Class", "Count"]
            
            fig = px.bar(
                class_dist,
                x="Class",
                y="Count",
                title="Class Distribution"
            )
            
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No dataset loaded. Please upload a CSV file.")

# ======================================
# DATA ANALYSIS PAGE
# ======================================

elif page == "Data Analysis":
    st.title("🔍 Data Analysis")
    
    df = get_current_dataset()
    
    if df is not None and len(df) > 0:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(100), width='stretch')
        
        st.divider()
        
        st.subheader("Column Selection & Analysis")
        selected_column = st.selectbox(
            "Select Column",
            df.columns,
            key="analysis_column_select"
        )
        
        st.subheader(f"Column Values: {selected_column}")
        st.dataframe(
            df[[selected_column]].head(50),
            width='stretch'
        )
        
        st.divider()
        
        st.subheader(f"Column Statistics: {selected_column}")
        st.write(df[selected_column].describe())
        
        st.divider()
        
        st.subheader("Basic Statistics (All Columns)")
        st.dataframe(df.describe(), width='stretch')
        
        st.divider()
        
        st.subheader("Data Types")
        st.dataframe(df.dtypes.to_frame(name="Data Type"), width='stretch')
        
        st.divider()
        
        st.subheader("Missing Values Analysis")
        missing_data = pd.DataFrame({
            "Column": df.columns,
            "Missing Count": df.isnull().sum().values,
            "Missing %": (df.isnull().sum().values / len(df) * 100).round(2)
        })
        st.dataframe(missing_data, width='stretch')
        
        st.divider()
        
        st.subheader("Full Dataset View")
        if st.checkbox("Show Full Dataset"):
            st.dataframe(df, width='stretch')
    else:
        st.warning("No dataset loaded. Please upload a CSV file.")

# ======================================
# DATASET PROFILING PAGE
# ======================================

elif page == "Dataset Profiling":
    st.title("📈 Dataset Profiling")
    
    df = get_current_dataset()
    
    if df is not None and len(df) > 0:
        col1, col2, col3, col4 = st.columns(4)
        
        col1.metric(
            "Total Rows",
            f"{len(df):,}"
        )
        
        col2.metric(
            "Total Columns",
            f"{len(df.columns)}"
        )
        
        col3.metric(
            "Missing Values",
            f"{df.isnull().sum().sum()}"
        )
        
        col4.metric(
            "Duplicate Rows",
            f"{df.duplicated().sum()}"
        )
        
        st.divider()
        
        st.subheader("Detailed Profiling")
        
        profiling_data = pd.DataFrame({
            "Metric": ["Rows", "Columns", "Missing Values", "Duplicate Rows", "Memory Usage (MB)"],
            "Value": [
                len(df),
                len(df.columns),
                df.isnull().sum().sum(),
                df.duplicated().sum(),
                round(df.memory_usage(deep=True).sum() / 1024**2, 2)
            ]
        })
        
        st.dataframe(profiling_data, use_container_width=True)
        
        st.divider()
        
        st.subheader("Unique Values per Column")
        unique_counts = pd.DataFrame({
            "Column": df.columns,
            "Unique Values": [df[col].nunique() for col in df.columns]
        }).sort_values("Unique Values", ascending=False)
        
        st.dataframe(unique_counts, width='stretch')
    else:
        st.warning("No dataset loaded. Please upload a CSV file.")

# ======================================
# VISUALIZATIONS PAGE
# ======================================

elif page == "Visualizations":
    st.title("📊 Visualizations")
    
    df = get_current_dataset()
    
    if df is not None and len(df) > 0:
        viz_type = st.selectbox(
            "Select Visualization Type",
            ["Histograms", "Correlation Heatmap", "Box Plots"]
        )
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if viz_type == "Histograms":
            st.subheader("Histograms for Numeric Columns")
            
            col = st.selectbox("Select Column", numeric_cols)
            
            fig = px.histogram(
                df,
                x=col,
                nbins=50,
                title=f"Distribution of {col}"
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        elif viz_type == "Correlation Heatmap":
            st.subheader("Correlation Heatmap")
            
            if len(numeric_cols) > 1:
                corr_matrix = df[numeric_cols].corr()
                
                fig = go.Figure(data=go.Heatmap(
                    z=corr_matrix.values,
                    x=corr_matrix.columns,
                    y=corr_matrix.columns,
                    colorscale='RdBu'
                ))
                
                fig.update_layout(
                    title="Correlation Matrix",
                    height=600
                )
                
                st.plotly_chart(fig, width='stretch')
            else:
                st.warning("Not enough numeric columns for correlation analysis.")
        
        elif viz_type == "Box Plots":
            st.subheader("Box Plots for Numeric Columns")
            
            col = st.selectbox("Select Column", numeric_cols)
            
            fig = px.box(
                df,
                y=col,
                title=f"Box Plot of {col}"
            )
            
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No dataset loaded. Please upload a CSV file.")

# ======================================
# ML TRAINING PAGE
# ======================================

elif page == "ML Training":
    st.title("🤖 ML Training")
    
    df = get_current_dataset()
    
    if df is not None and len(df) > 0:
        st.subheader("Model Training Configuration")
        
        # Select target column
        target_column = st.selectbox(
            "Select Target Column",
            df.columns,
            key="ml_target_select"
        )
        
        st.session_state.target_column = target_column
        
        st.write("Target Column:", target_column)
        st.write("Unique Values:", df[target_column].nunique())
        st.write("Sample Values:")
        st.dataframe(df[[target_column]].head(20), width='stretch')
        
        st.divider()
        
        available_features = [
            col for col in df.columns
            if col != target_column
        ]
        
        feature_columns = st.multiselect(
            "Select Feature Columns",
            available_features,
            default=available_features
        )
        
        if st.button("Train XGBoost Model"):
            try:
                if not feature_columns:
                    st.warning("Please select at least one feature column.")
                else:
                    # Prepare data
                    X = df[feature_columns]
                    y = df[target_column]
                    
                    # Handle categorical features
                    le_dict = {}
                    for col in X.select_dtypes(include='object').columns:
                        le = LabelEncoder()
                        X[col] = le.fit_transform(X[col])
                        le_dict[col] = le
                    
                    # Handle target
                    if y.dtype == 'object':
                        le_y = LabelEncoder()
                        y = le_y.fit_transform(y)
                    
                    # Split data
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42
                    )
                    
                    st.session_state.X_train = X_train
                    st.session_state.X_test = X_test
                    st.session_state.y_test = y_test
                    
                    # Train model
                    with st.spinner("Training model..."):
                        model = xgb.XGBClassifier(
                            random_state=42,
                            eval_metric='logloss'
                        )
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)
                        metrics = {
                            'accuracy': accuracy_score(y_test, y_pred),
                            'precision': precision_score(y_test, y_pred, zero_division=0),
                            'recall': recall_score(y_test, y_pred, zero_division=0),
                            'f1': f1_score(y_test, y_pred, zero_division=0)
                        }
                    
                    st.session_state.model = model
                    st.session_state.metrics = metrics
                    
                    model_path = Path("models/trained_model.pkl")
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(model, model_path)
                    
                    st.success("✅ Model trained and saved to models/trained_model.pkl")
                    
                    # Display metrics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    col1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
                    col2.metric("Precision", f"{metrics['precision']:.4f}")
                    col3.metric("Recall", f"{metrics['recall']:.4f}")
                    col4.metric("F1 Score", f"{metrics['f1']:.4f}")
            except Exception as e:
                st.error(f"Error training model: {e}")
        
        # Display feature importance
        if st.session_state.model is not None:
            st.divider()
            st.subheader("Feature Importance")
            
            feature_importance = pd.DataFrame({
                "Feature": feature_columns,
                "Importance": st.session_state.model.feature_importances_
            }).sort_values("Importance", ascending=False)
            
            fig = px.bar(
                feature_importance,
                x="Importance",
                y="Feature",
                orientation="h",
                title="XGBoost Feature Importance"
            )
            
            st.plotly_chart(fig, width='stretch')
    else:
        st.warning("No dataset loaded. Please upload a CSV file.")

# ======================================
# EXPLAINABILITY PAGE
# ======================================

elif page == "Explainability":
    st.title("🧠 Explainability (SHAP)")
    
    if st.session_state.model is not None and st.session_state.X_test is not None:
        try:
            with st.spinner("Loading SHAP values..."):
                shap_values_raw = compute_shap_values(st.session_state.model, st.session_state.X_test)
                shap_values = shap_values_raw[1] if isinstance(shap_values_raw, list) else shap_values_raw
                feature_cols = st.session_state.X_test.columns.tolist()

            explanation_type = st.selectbox(
                "Select Explanation Type",
                [
                    "SHAP Summary",
                    "SHAP Feature Importance",
                    "SHAP Dependence Plot",
                    "LIME Explanation"
                ],
                index=0,
                key="explanation_type"
            )

            selected_feature = st.selectbox(
                "Select Feature",
                feature_cols,
                index=0,
                key="explainability_feature"
            )

            st.write("Selected Feature:", selected_feature)
            st.write("Selected Explanation:", explanation_type)

            if explanation_type == "SHAP Summary":
                st.subheader("SHAP Summary Plot")
                fig, ax = plt.subplots(figsize=(10, 6))
                shap.summary_plot(shap_values, st.session_state.X_test, plot_type="bar", show=False)
                st.pyplot(fig)
                plt.close(fig)

                if selected_feature in feature_cols:
                    feature_index = feature_cols.index(selected_feature)
                    feature_shap_values = shap_values[:, feature_index]
                    st.subheader(f"SHAP values for {selected_feature}")
                    fig, ax = plt.subplots(figsize=(10, 4))
                    ax.hist(feature_shap_values, bins=30, color="skyblue", edgecolor="black")
                    ax.set_title(f"Distribution of SHAP Values for {selected_feature}")
                    ax.set_xlabel("SHAP value")
                    ax.set_ylabel("Frequency")
                    st.pyplot(fig)
                    plt.close(fig)
                    st.write(f"Mean |SHAP| for {selected_feature}: {np.mean(np.abs(feature_shap_values)):.4f}")

            elif explanation_type == "SHAP Feature Importance":
                st.subheader("SHAP Feature Importance")
                importance_values = np.mean(np.abs(shap_values), axis=0)
                importance_df = pd.DataFrame({
                    "Feature": feature_cols,
                    "Importance": importance_values
                }).sort_values("Importance", ascending=False)

                fig, ax = plt.subplots(figsize=(10, 8))
                ax.barh(importance_df["Feature"], importance_df["Importance"], color="skyblue")
                ax.invert_yaxis()
                ax.set_xlabel("Mean |SHAP Value|")
                ax.set_title("SHAP Feature Importance")
                if selected_feature in importance_df["Feature"].values:
                    selected_value = importance_df.loc[importance_df["Feature"] == selected_feature, "Importance"].iloc[0]
                    ax.barh(selected_feature, selected_value, color="orange")
                st.pyplot(fig)
                plt.close(fig)

            elif explanation_type == "SHAP Dependence Plot":
                st.subheader("SHAP Dependence Plot")
                fig, ax = plt.subplots(figsize=(10, 6))
                shap.dependence_plot(selected_feature, shap_values, st.session_state.X_test, show=False)
                st.pyplot(fig)
                plt.close(fig)

            elif explanation_type == "LIME Explanation":
                if not LIME_AVAILABLE:
                    st.error("LIME is not installed. Install the lime package to use LIME explanations.")
                else:
                    st.subheader("LIME Explanation")
                    sample_index = st.slider(
                        "Select Test Sample Index",
                        0,
                        len(st.session_state.X_test) - 1,
                        0,
                        key="lime_sample_index"
                    )
                    with st.spinner("Generating LIME explanation..."):
                        lime_explainer = LimeTabularExplainer(
                            training_data=st.session_state.X_train.values,
                            feature_names=feature_cols,
                            class_names=[str(c) for c in np.unique(st.session_state.y_test)],
                            mode="classification"
                        )
                        exp = lime_explainer.explain_instance(
                            st.session_state.X_test.iloc[sample_index].values,
                            st.session_state.model.predict_proba,
                            num_features=min(10, len(feature_cols))
                        )
                        fig = exp.as_pyplot_figure()
                        st.pyplot(fig)
                        plt.close(fig)
                        st.write("LIME explanation sample index:", sample_index)
        except Exception as e:
            st.error(f"Error generating explainability plots: {e}")
    else:
        st.info("Train a model first in the ML Training section to view explainability.")

# ======================================
# PREDICTION PAGE
# ======================================

elif page == "Prediction":
    st.title("🔮 Make Predictions")
    
    if st.session_state.model is not None:
        st.subheader("Single Instance Prediction")
        
        feature_cols = st.session_state.X_test.columns.tolist()
        
        user_input = {}
        
        cols = st.columns(2)
        for i, col in enumerate(feature_cols):
            with cols[i % 2]:
                user_input[col] = st.number_input(
                    col,
                    value=float(st.session_state.X_test[col].mean())
                )
        
        if st.button("Make Prediction"):
            try:
                input_df = pd.DataFrame([user_input])
                prediction = st.session_state.model.predict(input_df)
                probability = st.session_state.model.predict_proba(input_df)
                
                st.subheader("Prediction Result")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Prediction", int(prediction[0]))
                
                with col2:
                    st.metric("Confidence", f"{max(probability[0]) * 100:.2f}%")
            
            except Exception as e:
                st.error(f"Error making prediction: {e}")
        
        st.divider()
        
        st.subheader("Batch Predictions")
        
        prediction_file = st.file_uploader(
            "Upload CSV for Batch Predictions",
            type=["csv"]
        )
        
        if prediction_file is not None:
            try:
                pred_df = pd.read_csv(prediction_file)
                
                if st.button("Run Batch Predictions"):
                    predictions = st.session_state.model.predict(pred_df[feature_cols])
                    probabilities = st.session_state.model.predict_proba(pred_df[feature_cols])
                    
                    results = pd.DataFrame({
                        "Prediction": predictions,
                        "Confidence": np.max(probabilities, axis=1)
                    })
                    
                    st.dataframe(results, width='stretch')
                    
                    csv = results.to_csv(index=False)
                    st.download_button(
                        label="Download Predictions",
                        data=csv,
                        file_name="predictions.csv",
                        mime="text/csv"
                    )
            
            except Exception as e:
                st.error(f"Error running batch predictions: {e}")
    else:
        st.info("Train a model first in the ML Training section to make predictions.")

# ======================================
# MODEL PERFORMANCE PAGE
# ======================================

elif page == "Model Performance":
    st.title("📈 Model Performance")
    
    if st.session_state.model is not None and st.session_state.metrics:
        col1, col2, col3, col4 = st.columns(4)
        
        col1.metric(
            "Accuracy",
            f"{st.session_state.metrics['accuracy']:.4f}"
        )
        
        col2.metric(
            "Precision",
            f"{st.session_state.metrics['precision']:.4f}"
        )
        
        col3.metric(
            "Recall",
            f"{st.session_state.metrics['recall']:.4f}"
        )
        
        col4.metric(
            "F1 Score",
            f"{st.session_state.metrics['f1']:.4f}"
        )
    else:
        st.info("Train a model first in the ML Training section to view performance metrics.")

# ======================================
# ABOUT PAGE
# ======================================

elif page == "About":
    st.title("ℹ️ About AI Analytics Platform")
    
    st.markdown("""
    ## 🎯 Overview
    
    The **AI Analytics Platform** is a dynamic, reusable tool for exploratory data analysis 
    and machine learning model development. It works seamlessly with any CSV dataset.
    
    ## 📊 Features
    
    - **Upload Any CSV**: Work with your own datasets or use the default creditcard dataset
    - **Data Analysis**: Explore data statistics, missing values, and column information
    - **Dataset Profiling**: Get comprehensive profiling metrics
    - **Visualizations**: Generate histograms, correlation heatmaps, and box plots
    - **ML Training**: Train XGBoost models with automatic feature selection
    - **Explainability**: Understand model decisions with SHAP analysis
    - **Predictions**: Make single or batch predictions on new data
    
    ## 🚀 How to Use
    
    1. **Upload Dataset**: Use the sidebar file uploader to load your CSV (optional)
    2. **Explore Data**: Go to Data Analysis or Dataset Profiling pages
    3. **Visualize**: Create custom visualizations in the Visualizations page
    4. **Train Model**: Select features and target column, then train in ML Training page
    5. **Analyze**: View feature importance and SHAP explanations
    6. **Predict**: Make predictions on new data in the Prediction page
    
    ## 📦 Technologies
    
    - **Streamlit**: Web app framework
    - **Pandas**: Data manipulation
    - **Plotly**: Interactive visualizations
    - **XGBoost**: Machine learning model
    - **SHAP**: Model explainability
    - **Scikit-learn**: Data preprocessing
    
    ## 📝 Default Dataset
    
    If no file is uploaded, the platform uses the Credit Card Fraud Detection dataset
    from `data/creditcard.csv`.
    """)

else:
    st.title("📊 AI Analytics Platform")
    st.info("Select a page from the sidebar to get started!")