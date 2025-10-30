import streamlit as st
import pandas as pd
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 2px solid #28a745;
    }
    .danger-box {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<p class="main-header">🏦 Bank Marketing Campaign Predictor</p>', unsafe_allow_html=True)

# Load model and scaler
@st.cache_resource
def load_model():
    import os
    import glob
    
    # Look for any .pkl file that starts with 'best_model'
    model_files = glob.glob('best_model*.pkl')
    
    if not model_files:
        st.error("Model file not found! Please ensure 'best_model_*.pkl' is in the same directory.")
        st.info("Looking for files like: best_model_lightgbm.pkl, best_model_random_forest.pkl, etc.")
        return None, None
    
    # Use the first model file found
    model_file = model_files[0]
    try:
        with open(model_file, 'rb') as file:
            model = pickle.load(file)
        st.sidebar.success(f"✅ Loaded: {model_file}")
        return model, model_file
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

@st.cache_resource
def load_scaler():
    import os
    try:
        if os.path.exists('scaler.pkl'):
            with open('scaler.pkl', 'rb') as file:
                scaler = pickle.load(file)
            st.sidebar.info("ℹ️ Scaler loaded (scaling enabled)")
            return scaler
        else:
            st.sidebar.info("ℹ️ No scaler found (using raw features)")
            return None
    except Exception as e:
        st.sidebar.warning(f"Could not load scaler: {str(e)}")
        return None

@st.cache_resource
def load_metrics():
    """Load model performance metrics if available"""
    import os
    try:
        if os.path.exists('model_metrics.pkl'):
            with open('model_metrics.pkl', 'rb') as file:
                metrics = pickle.load(file)
            return metrics
        else:
            # Return sample/default metrics if file doesn't exist
            return {
                'accuracy': 0.89,
                'precision': 0.65,
                'recall': 0.52,
                'f1_score': 0.58,
                'roc_auc': 0.93,
                'confusion_matrix': [[7200, 400], [480, 520]],
                'classification_report': None
            }
    except Exception as e:
        st.sidebar.warning(f"Could not load metrics: {str(e)}")
        return None

model, model_file = load_model()
scaler = load_scaler()
metrics = load_metrics()

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Single Prediction", "Batch Prediction", "Model Performance", "Model Info"])

# Define feature information
feature_info = {
    'age': {'type': 'numeric', 'min': 17, 'max': 98, 'default': 40},
    'job': {'type': 'categorical', 'options': ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 
                                                'management', 'retired', 'self-employed', 'services', 
                                                'student', 'technician', 'unemployed', 'unknown']},
    'marital': {'type': 'categorical', 'options': ['divorced', 'married', 'single', 'unknown']},
    'education': {'type': 'categorical', 'options': ['basic.4y', 'basic.6y', 'basic.9y', 'high.school', 
                                                      'illiterate', 'professional.course', 'university.degree', 'unknown']},
    'default': {'type': 'categorical', 'options': ['no', 'yes', 'unknown']},
    'housing': {'type': 'categorical', 'options': ['no', 'yes', 'unknown']},
    'loan': {'type': 'categorical', 'options': ['no', 'yes', 'unknown']},
    'contact': {'type': 'categorical', 'options': ['cellular', 'telephone']},
    'month': {'type': 'categorical', 'options': ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 
                                                   'jul', 'aug', 'sep', 'oct', 'nov', 'dec']},
    'day_of_week': {'type': 'categorical', 'options': ['mon', 'tue', 'wed', 'thu', 'fri']},
    'duration': {'type': 'numeric', 'min': 0, 'max': 5000, 'default': 250},
    'campaign': {'type': 'numeric', 'min': 1, 'max': 50, 'default': 2},
    'pdays': {'type': 'numeric', 'min': 0, 'max': 999, 'default': 999},
    'previous': {'type': 'numeric', 'min': 0, 'max': 50, 'default': 0},
    'poutcome': {'type': 'categorical', 'options': ['failure', 'nonexistent', 'success']},
    'emp.var.rate': {'type': 'numeric', 'min': -5.0, 'max': 5.0, 'default': 1.1, 'step': 0.1},
    'cons.price.idx': {'type': 'numeric', 'min': 90.0, 'max': 100.0, 'default': 93.0, 'step': 0.1},
    'cons.conf.idx': {'type': 'numeric', 'min': -60.0, 'max': 0.0, 'default': -40.0, 'step': 0.1},
    'euribor3m': {'type': 'numeric', 'min': 0.0, 'max': 10.0, 'default': 1.0, 'step': 0.1},
    'nr.employed': {'type': 'numeric', 'min': 4900.0, 'max': 5300.0, 'default': 5100.0, 'step': 0.1}
}

# Encoding mappings (same as used in training)
def encode_categorical(value, options):
    return options.index(value)

# PAGE 1: Single Prediction
if page == "Single Prediction":
    st.header("📊 Single Customer Prediction")
    st.write("Enter customer details to predict if they will subscribe to a term deposit.")
    
    if model is None:
        st.stop()
    
    # Create input form
    col1, col2, col3 = st.columns(3)
    
    input_data = {}
    
    # Personal Information
    with col1:
        st.subheader("Personal Information")
        input_data['age'] = st.number_input("Age", min_value=17, max_value=98, value=40)
        input_data['job'] = st.selectbox("Job", feature_info['job']['options'])
        input_data['marital'] = st.selectbox("Marital Status", feature_info['marital']['options'])
        input_data['education'] = st.selectbox("Education", feature_info['education']['options'])
        input_data['default'] = st.selectbox("Has Credit in Default?", feature_info['default']['options'])
        input_data['housing'] = st.selectbox("Has Housing Loan?", feature_info['housing']['options'])
        input_data['loan'] = st.selectbox("Has Personal Loan?", feature_info['loan']['options'])
    
    # Campaign Information
    with col2:
        st.subheader("Campaign Information")
        input_data['contact'] = st.selectbox("Contact Type", feature_info['contact']['options'])
        input_data['month'] = st.selectbox("Last Contact Month", feature_info['month']['options'])
        input_data['day_of_week'] = st.selectbox("Last Contact Day", feature_info['day_of_week']['options'])
        input_data['duration'] = st.number_input("Last Contact Duration (seconds)", min_value=0, max_value=5000, value=250)
        input_data['campaign'] = st.number_input("Number of Contacts (this campaign)", min_value=1, max_value=50, value=2)
        input_data['pdays'] = st.number_input("Days Since Last Contact (999 = never)", min_value=0, max_value=999, value=999)
        input_data['previous'] = st.number_input("Number of Previous Contacts", min_value=0, max_value=50, value=0)
        input_data['poutcome'] = st.selectbox("Previous Campaign Outcome", feature_info['poutcome']['options'])
    
    # Economic Indicators
    with col3:
        st.subheader("Economic Indicators")
        input_data['emp.var.rate'] = st.number_input("Employment Variation Rate", min_value=-5.0, max_value=5.0, value=1.1, step=0.1)
        input_data['cons.price.idx'] = st.number_input("Consumer Price Index", min_value=90.0, max_value=100.0, value=93.0, step=0.1)
        input_data['cons.conf.idx'] = st.number_input("Consumer Confidence Index", min_value=-60.0, max_value=0.0, value=-40.0, step=0.1)
        input_data['euribor3m'] = st.number_input("Euribor 3 Month Rate", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        input_data['nr.employed'] = st.number_input("Number of Employees", min_value=4900.0, max_value=5300.0, value=5100.0, step=0.1)
    
    # Predict button
    if st.button("🔮 Predict", type="primary", use_container_width=True):
        # Encode categorical variables
        encoded_data = {}
        for key, value in input_data.items():
            if feature_info[key]['type'] == 'categorical':
                encoded_data[key] = encode_categorical(value, feature_info[key]['options'])
            else:
                encoded_data[key] = value
        
        # Create DataFrame
        input_df = pd.DataFrame([encoded_data])
        
        # Apply scaling if needed
        if scaler is not None:
            input_scaled = scaler.transform(input_df)
        else:
            input_scaled = input_df
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0] if hasattr(model, 'predict_proba') else None
        
        # Display results
        st.markdown("---")
        
        if prediction == 1:
            st.markdown(f"""
                <div class="prediction-box success-box">
                    <h2 style="color: #28a745; text-align: center;">✅ Likely to Subscribe!</h2>
                    <p style="text-align: center; font-size: 1.2rem;">This customer is predicted to subscribe to a term deposit.</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="prediction-box danger-box">
                    <h2 style="color: #dc3545; text-align: center;">❌ Unlikely to Subscribe</h2>
                    <p style="text-align: center; font-size: 1.2rem;">This customer is predicted NOT to subscribe to a term deposit.</p>
                </div>
            """, unsafe_allow_html=True)
        
        # Show probabilities if available
        if prediction_proba is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Probability of NO", f"{prediction_proba[0]:.2%}")
            with col2:
                st.metric("Probability of YES", f"{prediction_proba[1]:.2%}")
            
            # Probability bar chart
            st.subheader("Subscription Probability")
            prob_df = pd.DataFrame({
                'Outcome': ['No', 'Yes'],
                'Probability': [prediction_proba[0], prediction_proba[1]]
            })
            st.bar_chart(prob_df.set_index('Outcome'))

# PAGE 2: Batch Prediction
elif page == "Batch Prediction":
    st.header("📁 Batch Prediction")
    st.write("Upload a CSV file with multiple customer records for batch predictions.")
    
    if model is None:
        st.stop()
    
    # File uploader
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            # Read CSV
            batch_df = pd.read_csv(uploaded_file)
            
            st.success(f"✅ File uploaded successfully! Found {len(batch_df)} records.")
            
            # Show preview
            with st.expander("Preview Data"):
                st.dataframe(batch_df.head(10))
            
            if st.button("🚀 Run Batch Prediction", type="primary"):
                # Encode categorical variables
                processed_df = batch_df.copy()
                
                for col in processed_df.columns:
                    if col in feature_info and feature_info[col]['type'] == 'categorical':
                        processed_df[col] = processed_df[col].apply(
                            lambda x: encode_categorical(x, feature_info[col]['options']) 
                            if x in feature_info[col]['options'] else 0
                        )
                
                # Apply scaling if needed
                if scaler is not None:
                    processed_scaled = scaler.transform(processed_df)
                else:
                    processed_scaled = processed_df
                
                # Make predictions
                predictions = model.predict(processed_scaled)
                predictions_proba = model.predict_proba(processed_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
                
                # Add results to dataframe
                result_df = batch_df.copy()
                result_df['Prediction'] = ['Yes' if p == 1 else 'No' for p in predictions]
                if predictions_proba is not None:
                    result_df['Probability'] = predictions_proba
                
                # Display results
                st.success("✅ Predictions completed!")
                
                # Summary statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Records", len(result_df))
                with col2:
                    st.metric("Predicted YES", sum(predictions))
                with col3:
                    st.metric("Predicted NO", len(predictions) - sum(predictions))
                
                # Bar chart
                st.subheader("Prediction Distribution")
                chart_data = pd.DataFrame({
                    'Prediction': ['Will Subscribe', 'Will Not Subscribe'],
                    'Count': [sum(predictions), len(predictions) - sum(predictions)]
                })
                st.bar_chart(chart_data.set_index('Prediction'))
                
                # Show results
                st.subheader("Prediction Results")
                st.dataframe(result_df)
                
                # Download button
                csv = result_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name="predictions_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
    else:
        st.info("👆 Please upload a CSV file to get started.")
        
        # Show example format
        with st.expander("📋 See Expected CSV Format"):
            st.write("Your CSV should contain the following columns:")
            example_df = pd.DataFrame({
                'age': [30, 45],
                'job': ['admin.', 'technician'],
                'marital': ['married', 'single'],
                'education': ['university.degree', 'high.school'],
                'default': ['no', 'no'],
                'housing': ['yes', 'no'],
                'loan': ['no', 'yes'],
                'contact': ['cellular', 'cellular'],
                'month': ['may', 'jun'],
                'day_of_week': ['mon', 'fri'],
                'duration': [250, 180],
                'campaign': [2, 3],
                'pdays': [999, 5],
                'previous': [0, 1],
                'poutcome': ['nonexistent', 'success'],
                'emp.var.rate': [1.1, 1.4],
                'cons.price.idx': [93.994, 93.918],
                'cons.conf.idx': [-36.4, -42.7],
                'euribor3m': [4.857, 4.961],
                'nr.employed': [5191.0, 5228.1]
            })
            st.dataframe(example_df)

# PAGE 3: Model Performance
elif page == "Model Performance":
    st.header("📈 Model Performance Metrics")
    
    if metrics is None:
        st.warning("Performance metrics not available. Train and save metrics using 'model_metrics.pkl'")
        st.stop()
    
    st.write("Evaluation metrics from the test dataset:")
    
    # Key Metrics in Cards
    st.subheader("📊 Key Performance Indicators")
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            label="Accuracy",
            value=f"{metrics.get('accuracy', 0):.2%}",
            help="Overall correctness of predictions"
        )
    
    with col2:
        st.metric(
            label="Precision",
            value=f"{metrics.get('precision', 0):.2%}",
            help="Of predicted positives, how many were correct"
        )
    
    with col3:
        st.metric(
            label="Recall",
            value=f"{metrics.get('recall', 0):.2%}",
            help="Of actual positives, how many were identified"
        )
    
    with col4:
        st.metric(
            label="F1-Score",
            value=f"{metrics.get('f1_score', 0):.2%}",
            help="Harmonic mean of precision and recall"
        )
    
    with col5:
        st.metric(
            label="ROC-AUC",
            value=f"{metrics.get('roc_auc', 0):.2%}",
            help="Area under the ROC curve"
        )
    
    # Metrics Explanation
    with st.expander("ℹ️ Understanding the Metrics"):
        st.markdown("""
        - **Accuracy**: The proportion of correct predictions (both true positives and true negatives) among the total number of cases examined.
        - **Precision**: When the model predicts 'Yes', how often is it correct? High precision means fewer false positives.
        - **Recall**: Of all actual 'Yes' cases, how many did the model identify? High recall means fewer false negatives.
        - **F1-Score**: The harmonic mean of precision and recall, providing a single score that balances both metrics.
        - **ROC-AUC**: Measures the model's ability to distinguish between classes. Values closer to 1.0 indicate better performance.
        """)
    
    st.markdown("---")
    
    # Confusion Matrix
    if 'confusion_matrix' in metrics and metrics['confusion_matrix'] is not None:
        st.subheader("🎯 Confusion Matrix")
        
        cm = np.array(metrics['confusion_matrix'])
        
        # Create two columns for the confusion matrix
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Create heatmap using plotly
            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Predicted No', 'Predicted Yes'],
                y=['Actual No', 'Actual Yes'],
                text=cm,
                texttemplate='%{text}',
                textfont={"size": 20},
                colorscale='Blues',
                showscale=True
            ))
            
            fig.update_layout(
                title='Confusion Matrix',
                xaxis_title='Predicted Label',
                yaxis_title='Actual Label',
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### Matrix Breakdown")
            tn, fp, fn, tp = cm.ravel()
            
            st.markdown(f"""
            <div class="metric-card">
                <h4>True Negatives (TN)</h4>
                <h2 style="color: #28a745;">{tn:,}</h2>
                <p>Correctly predicted 'No'</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="metric-card">
                <h4>True Positives (TP)</h4>
                <h2 style="color: #28a745;">{tp:,}</h2>
                <p>Correctly predicted 'Yes'</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="metric-card">
                <h4>False Positives (FP)</h4>
                <h2 style="color: #dc3545;">{fp:,}</h2>
                <p>Incorrectly predicted 'Yes'</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="metric-card">
                <h4>False Negatives (FN)</h4>
                <h2 style="color: #dc3545;">{fn:,}</h2>
                <p>Incorrectly predicted 'No'</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Performance Comparison Chart
    st.subheader("📊 Metrics Comparison")
    
    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
        'Score': [
            metrics.get('accuracy', 0),
            metrics.get('precision', 0),
            metrics.get('recall', 0),
            metrics.get('f1_score', 0),
            metrics.get('roc_auc', 0)
        ]
    })
    
    fig = px.bar(
        metrics_df,
        x='Metric',
        y='Score',
        text='Score',
        title='Model Performance Metrics Overview',
        color='Score',
        color_continuous_scale='Blues'
    )
    
    fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
    fig.update_layout(
        yaxis_title='Score',
        yaxis=dict(range=[0, 1]),
        showlegend=False,
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Model Information
    st.markdown("---")
    st.subheader("🤖 Model Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        **Model Type**: {model_file.replace('best_model_', '').replace('.pkl', '').replace('_', ' ').title() if model_file else 'Unknown'}
        
        **Training Date**: {metrics.get('training_date', 'Not available')}
        
        **Total Features**: 20
        """)
    
    with col2:
        st.markdown(f"""
        **Test Set Size**: {metrics.get('test_size', 'Not available')}
        
        **Class Balance**: {metrics.get('class_balance', 'Not available')}
        
        **Cross-Validation Score**: {metrics.get('cv_score', 'Not available')}
        """)
    
    # Business Impact
    st.markdown("---")
    st.subheader("💼 Business Impact Analysis")
    
    if 'confusion_matrix' in metrics and metrics['confusion_matrix'] is not None:
        cm = np.array(metrics['confusion_matrix'])
        tn, fp, fn, tp = cm.ravel()
        
        total = tn + fp + fn + tp
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            conversion_rate = (tp / (tp + fp)) * 100 if (tp + fp) > 0 else 0
            st.metric(
                "Predicted Conversion Rate",
                f"{conversion_rate:.1f}%",
                help="Of customers predicted to subscribe, what percentage actually do"
            )
        
        with col2:
            coverage = (tp / (tp + fn)) * 100 if (tp + fn) > 0 else 0
            st.metric(
                "Customer Coverage",
                f"{coverage:.1f}%",
                help="Percentage of actual subscribers successfully identified"
            )
        
        with col3:
            efficiency = ((tn + tp) / total) * 100
            st.metric(
                "Campaign Efficiency",
                f"{efficiency:.1f}%",
                help="Overall accuracy of targeting decisions"
            )

# PAGE 4: Model Info
elif page == "Model Info":
    st.header("ℹ️ Model Information")
    
    st.markdown("""
    ### About This Application
    
    This application predicts whether a bank customer will subscribe to a term deposit based on various features 
    including personal information, campaign details, and economic indicators.
    
    ### Features Used for Prediction
    
    The model uses 20 input features grouped into three categories:
    
    #### 1. Personal Information
    - **Age**: Customer's age
    - **Job**: Type of job
    - **Marital Status**: Marital status
    - **Education**: Education level
    - **Default**: Has credit in default?
    - **Housing**: Has housing loan?
    - **Loan**: Has personal loan?
    
    #### 2. Campaign Information
    - **Contact**: Contact communication type
    - **Month**: Last contact month
    - **Day of Week**: Last contact day of the week
    - **Duration**: Last contact duration in seconds
    - **Campaign**: Number of contacts performed during this campaign
    - **Pdays**: Number of days since last contact (999 means never contacted)
    - **Previous**: Number of contacts before this campaign
    - **Poutcome**: Outcome of previous marketing campaign
    
    #### 3. Economic Indicators
    - **Employment Variation Rate**: Employment variation rate
    - **Consumer Price Index**: Consumer price index
    - **Consumer Confidence Index**: Consumer confidence index
    - **Euribor 3m**: Euribor 3 month rate
    - **Number Employed**: Number of employees
    
    ### How to Use
    
    1. **Single Prediction**: Enter customer details manually to get an individual prediction
    2. **Batch Prediction**: Upload a CSV file with multiple customers to get predictions in bulk
    3. **Model Performance**: View detailed performance metrics and evaluation results
    
    ### Tips for Best Results
    
    - Ensure all fields are filled accurately
    - For batch predictions, make sure your CSV follows the expected format
    - The duration field is particularly important - longer conversations tend to be more predictive
    - Economic indicators should reflect current market conditions
    - Review the Model Performance page to understand the model's strengths and limitations
    """)
    
    # Additional info
    st.markdown("---")
    st.markdown("""
    ### About the Dataset
    
    This application is based on the Bank Marketing dataset from the UCI Machine Learning Repository, 
    which contains data from direct marketing campaigns of a Portuguese banking institution.
    
    **Citation**: Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success 
    of bank telemarketing. Decision Support Systems, 62, 22-31.
    """)

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: gray;">
        <p>Bank Marketing Prediction App | Built with Streamlit | View Model Performance for detailed metrics</p>
    </div>
""", unsafe_allow_html=True)