import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# Import your existing modules
from naive_bayes import NaiveBayesClassifier
from evaluation_metrics import calculate_confusion_matrix, calculate_metrics_per_class

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# INLINE SVG ICON HELPERS
# ============================================================================

def icon(name, size=20, color="currentColor", stroke_width=2):
    """
    Return an inline SVG string for a Lucide-style icon.
    Usage: icon("graduation-cap")
    """
    icons = {
        "graduation-cap": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c0 2 2 3 6 3s6-1 6-3v-5"/></svg>""",
        "bar-chart": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/></svg>""",
        "clipboard": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><rect x="8" y="2" width="8" height="4" rx="1" ry="1"/></svg>""",
        "sparkles": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.5 4.5L18 9l-4.5 1.5L12 15l-1.5-4.5L6 9l4.5-1.5z"/><path d="M19 3l.75 2.25L22 6l-2.25.75L19 9l-.75-2.25L16 6l2.25-.75z"/><path d="M5 15l.75 2.25L8 18l-2.25.75L5 21l-.75-2.25L2 18l2.25-.75z"/></svg>""",
        "target": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>""",
        "trending-up": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>""",
        "check-circle": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>""",
        "info": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>""",
        "alert-triangle": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>""",
        "brain": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96-.46 2.5 2.5 0 0 1-2.96-3.08 3 3 0 0 1-.34-5.58 2.5 2.5 0 0 1 1.32-4.24 2.5 2.5 0 0 1 4.44-2.14Z"/><path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96-.46 2.5 2.5 0 0 0 2.96-3.08 3 3 0 0 0 .34-5.58 2.5 2.5 0 0 0-1.32-4.24 2.5 2.5 0 0 0-4.44-2.14Z"/></svg>""",
        "book-open": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>""",
        "lightbulb": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><line x1="9" y1="18" x2="15" y2="18"/><line x1="10" y1="22" x2="14" y2="22"/><path d="M15.09 14c.18-.98.65-1.74 1.41-2.5A4.65 4.65 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .23 2.23 1.5 3.5A4.61 4.61 0 0 1 8.91 14"/></svg>""",
        "table": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><path d="M9 3H5a2 2 0 0 0-2 2v4m6-6h10a2 2 0 0 1 2 2v4M9 3v18m0 0h10a2 2 0 0 0 2-2V9M9 21H5a2 2 0 0 1-2-2V9m0 0h18"/></svg>""",
        "activity": f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>""",
    }
    return icons.get(name, f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}"><circle cx="12" cy="12" r="10"/></svg>""")


def icon_html(name, size=20, color="#f1f5f9", stroke_width=2, style="vertical-align:middle;"):
    """Return icon wrapped for inline HTML use."""
    svg = icon(name, size, color, stroke_width)
    # Inject style into opening <svg> tag
    return svg.replace("<svg ", f'<svg style="{style}" ', 1)


# ============================================================================
# SHADCN-INSPIRED CUSTOM CSS
# ============================================================================

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Root variables - Dark theme with better contrast */
    :root {
        --background: 222 47% 11%;
        --foreground: 210 40% 98%;
        --card: 224 71% 4%;
        --card-foreground: 213 31% 91%;
        --primary: 217 91% 60%;
        --primary-foreground: 222 47% 11%;
        --secondary: 222 47% 11%;
        --secondary-foreground: 210 40% 98%;
        --muted: 223 47% 11%;
        --muted-foreground: 215 20% 65%;
        --accent: 216 34% 17%;
        --accent-foreground: 210 40% 98%;
        --border: 216 34% 17%;
        --input: 216 34% 17%;
        --ring: 224 76% 48%;
        --radius: 0.5rem;
    }
    
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    
    /* Main dark background */
    .main {
        background-color: #0f172a;
        padding: 2rem 1rem;
    }
    
    .block-container {
        background-color: #0f172a;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom header - Vibrant gradient */
    .custom-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2.5rem;
        border-radius: var(--radius);
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    
    .header-title {
        font-size: 2rem;
        font-weight: 700;
        color: white;
        margin: 0;
        letter-spacing: -0.025em;
    }
    
    .header-subtitle {
        font-size: 0.95rem;
        color: rgba(255, 255, 255, 0.95);
        margin-top: 0.5rem;
        font-weight: 400;
    }
    
    /* Card components - Dark with subtle border */
    .card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: var(--radius);
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    
    .card:hover {
        box-shadow: 0 10px 20px rgba(0, 0, 0, 0.4);
        border-color: #475569;
    }
    
    .card-header {
        font-size: 1.125rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-bottom: 1rem;
    }
    
    .card-description {
        font-size: 0.875rem;
        color: #94a3b8;
        margin-bottom: 1rem;
    }
    
    /* Metric cards */
    .metric-label {
        font-size: 0.875rem;
        font-weight: 500;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #f1f5f9;
        line-height: 1;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: var(--radius);
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        font-size: 0.95rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(102, 126, 234, 0.3);
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* Sidebar - Dark theme */
    [data-testid="stSidebar"] {
        background-color: #1e293b;
        border-right: 1px solid #334155;
    }
    
    [data-testid="stSidebar"] .element-container {
        padding: 0.5rem 0;
    }
    
    /* Sidebar text color fix */
    [data-testid="stSidebar"] * {
        color: #f1f5f9 !important;
    }
    
    [data-testid="stSidebar"] label {
        color: #f1f5f9 !important;
    }
    
    /* Input fields */
    .stSelectbox, .stSlider {
        margin-bottom: 1.5rem;
    }
    
    .stSelectbox label, .stSlider label {
        font-weight: 500;
        font-size: 0.875rem;
        color: #f1f5f9;
        margin-bottom: 0.5rem;
    }
    
    /* Select boxes - dark background */
    .stSelectbox > div > div {
        background-color: #0f172a;
        color: #f1f5f9;
        border: 1px solid #334155;
    }
    
    /* Alert boxes */
    .alert {
        border-radius: var(--radius);
        padding: 1rem;
        margin: 1rem 0;
        border-left: 4px solid;
        font-size: 0.9rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .alert-success {
        background-color: #064e3b;
        border-color: #10b981;
        color: #d1fae5;
    }
    
    .alert-info {
        background-color: #1e3a8a;
        border-color: #3b82f6;
        color: #dbeafe;
    }
    
    .alert-warning {
        background-color: #78350f;
        border-color: #f59e0b;
        color: #fef3c7;
    }
    
    /* Divider */
    hr {
        border: none;
        border-top: 1px solid #334155;
        margin: 2rem 0;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #f1f5f9;
        margin: 2rem 0 1rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .icon-text-row {
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* All text colors */
    p, span, div, h1, h2, h3, h4, h5, h6 {
        color: #f1f5f9;
    }
    
    /* Markdown text */
    .markdown-text-container {
        color: #f1f5f9;
    }
    
    /* Dataframe styling */
    .dataframe {
        border: 1px solid #334155 !important;
        border-radius: var(--radius);
        font-size: 0.875rem;
        background-color: #1e293b;
    }
    
    .dataframe th {
        background-color: #334155 !important;
        color: #f1f5f9 !important;
        font-weight: 600;
        text-transform: uppercase;
        font-size: 0.75rem;
        letter-spacing: 0.05em;
        padding: 0.75rem !important;
    }
    
    .dataframe td {
        padding: 0.75rem !important;
        background-color: #1e293b !important;
        color: #f1f5f9 !important;
        border-bottom: 1px solid #334155 !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: var(--radius);
        font-weight: 500;
        color: #f1f5f9;
    }
    
    .streamlit-expanderContent {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-top: none;
        color: #f1f5f9;
    }
    
    /* Footer */
    .custom-footer {
        text-align: center;
        color: #94a3b8;
        padding: 2rem 0;
        margin-top: 3rem;
        border-top: 1px solid #334155;
        font-size: 0.875rem;
    }
    
    /* Plotly charts - dark background */
    .js-plotly-plot {
        border-radius: var(--radius);
    }
    
    /* Streamlit specific overrides */
    .stMarkdown {
        color: #f1f5f9;
    }
    
    /* Block container */
    .block-container {
        padding-top: 1rem;
        padding-bottom: 0;
    }
    
    /* Info messages */
    .stAlert {
        background-color: #1e293b;
        border: 1px solid #334155;
        color: #f1f5f9;
    }
    
    /* Slider color */
    .stSlider > div > div > div {
        background-color: #667eea;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD AND PREPARE DATA
# ============================================================================

@st.cache_data
def load_data():
    """Load and preprocess the student dataset"""
    try:
        df = pd.read_csv('student-scores.csv')
        
        df['part_time_job_encoded'] = df['part_time_job'].map({True: 1, False: 0})
        df['extracurricular_encoded'] = df['extracurricular_activities'].map({True: 1, False: 0})
        df['gender_encoded'] = df['gender'].map({'male': 1, 'female': 0})
        
        score_columns = ['math_score', 'history_score', 'physics_score', 
                        'chemistry_score', 'biology_score', 'english_score', 
                        'geography_score']
        df['average_score'] = df[score_columns].mean(axis=1)
        
        def categorize_performance(score):
            if score >= 80:
                return 'High'
            elif score >= 60:
                return 'Medium'
            else:
                return 'Low'
        
        df['performance_level'] = df['average_score'].apply(categorize_performance)
        
        return df
    except FileNotFoundError:
        st.error("Dataset file 'student-scores.csv' not found. Please ensure it's in the same directory as app.py")
        st.stop()

@st.cache_resource
def train_model(df):
    """Train the Naive Bayes classifier"""
    
    feature_columns = ['part_time_job_encoded', 'absence_days', 
                      'extracurricular_encoded', 'weekly_self_study_hours', 
                      'gender_encoded']
    
    X = df[feature_columns].values
    y = df['performance_level'].values
    
    np.random.seed(42)
    indices = np.random.permutation(len(X))
    train_size = int(0.8 * len(X))
    
    X_train = X[indices[:train_size]]
    y_train = y[indices[:train_size]]
    X_test = X[indices[train_size:]]
    y_test = y[indices[train_size:]]
    
    classifier = NaiveBayesClassifier()
    classifier.fit(X_train, y_train)
    
    train_predictions = classifier.predict(X_train)
    test_predictions = classifier.predict(X_test)
    
    train_accuracy = classifier.score(X_train, y_train)
    test_accuracy = classifier.score(X_test, y_test)
    
    conf_matrix = calculate_confusion_matrix(y_test, test_predictions, classifier.classes)
    metrics = calculate_metrics_per_class(y_test, test_predictions, classifier.classes)
    
    return classifier, {
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'conf_matrix': conf_matrix,
        'metrics': metrics,
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test
    }

# ============================================================================
# PREDICTION HELPER FUNCTIONS
# ============================================================================

def get_prediction_probabilities(classifier, input_data):
    """Calculate prediction probabilities for visualization"""
    posteriors = {}
    
    for c in classifier.classes:
        posterior = np.log(classifier.class_priors[c])
        
        for i in range(len(input_data)):
            likelihood = classifier.gaussian_probability(
                input_data[i],
                classifier.means[c][i],
                classifier.stds[c][i]
            )
            posterior += np.log(likelihood + 1e-10)
        
        posteriors[c] = np.exp(posterior)
    
    total = sum(posteriors.values())
    probabilities = {k: (v/total) for k, v in posteriors.items()}
    
    return probabilities

def get_feature_contributions(classifier, input_data):
    """Calculate relative importance of each feature as percentage"""
    feature_names = ['Part-time Job', 'Absence Days', 'Extracurricular', 
                    'Study Hours', 'Gender']
    
    contributions = []
    
    for i, feature_name in enumerate(feature_names):
        class_likelihoods = {}
        
        # Get likelihood for each class
        for class_name in classifier.classes:
            likelihood = classifier.gaussian_probability(
                input_data[i],
                classifier.means[class_name][i],
                classifier.stds[class_name][i]
            )
            class_likelihoods[class_name] = likelihood
        
        # Normalize to percentage
        total = sum(class_likelihoods.values())
        
        for class_name, likelihood in class_likelihoods.items():
            contributions.append({
                'Feature': feature_name,
                'Class': class_name,
                'Importance': (likelihood / total) * 100 if total > 0 else 0
            })
    
    return pd.DataFrame(contributions)

# ============================================================================
# MAIN APP HEADER
# ============================================================================

graduation_icon = icon_html("graduation-cap", size=32, color="white", style="vertical-align:middle; flex-shrink:0;")

st.markdown(f'''
    <div class="custom-header">
        <div style="display: flex; align-items: center; gap: 1rem;">
            <div>{graduation_icon}</div>
            <div>
                <h1 class="header-title">Student Performance Predictor</h1>
                <p class="header-subtitle">Gaussian Naive Bayes Classifier &middot; 2,000 Student Records &middot; 94/100 Grade</p>
            </div>
        </div>
    </div>
''', unsafe_allow_html=True)

# ============================================================================
# LOAD DATA AND TRAIN MODEL
# ============================================================================

with st.spinner("Loading data and training model..."):
    df = load_data()
    classifier, model_stats = train_model(df)

# ============================================================================
# SIDEBAR - INPUT CONTROLS
# ============================================================================

clipboard_icon = icon_html("clipboard", size=20, color="#f1f5f9", style="vertical-align:middle;")

st.sidebar.markdown(f'''
    <div style="padding: 1rem 0; border-bottom: 1px solid hsl(var(--border)); margin-bottom: 1.5rem;">
        <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;">
            {clipboard_icon}
            <h3 style="margin: 0; font-size: 1.125rem; font-weight: 600;">Student Information</h3>
        </div>
        <p style="font-size: 0.875rem; color: hsl(var(--muted-foreground)); margin: 0;">
            Enter student details to predict performance level
        </p>
    </div>
''', unsafe_allow_html=True)

part_time_job = st.sidebar.selectbox(
    "Part-time job?",
    ["No", "Yes"],
    help="Does the student have a part-time job?"
)

absence_days = st.sidebar.slider(
    "Absence days",
    min_value=0,
    max_value=20,
    value=5,
    help="Number of days absent in the semester"
)

extracurricular = st.sidebar.selectbox(
    "Extracurricular activities?",
    ["No", "Yes"],
    help="Does the student participate in extracurricular activities?"
)

study_hours = st.sidebar.slider(
    "Weekly self-study hours",
    min_value=0,
    max_value=40,
    value=18,
    help="Hours spent on self-study per week"
)

gender = st.sidebar.selectbox(
    "Gender",
    ["Female", "Male"]
)

st.sidebar.markdown("<div style='margin: 1.5rem 0;'></div>", unsafe_allow_html=True)

sparkles_icon = icon_html("sparkles", size=16, color="white", style="vertical-align:middle; margin-right:6px;")
predict_button = st.sidebar.button(f"Predict Performance", type="primary", use_container_width=True)

# ============================================================================
# PREDICTION SECTION
# ============================================================================

if predict_button:
    
    input_data = np.array([
        1 if part_time_job == "Yes" else 0,
        absence_days,
        1 if extracurricular == "Yes" else 0,
        study_hours,
        1 if gender == "Male" else 0
    ])
    
    prediction = classifier.predict_single(input_data)
    probabilities = get_prediction_probabilities(classifier, input_data)
    
    target_icon = icon_html("target", size=24, color="#f1f5f9", style="vertical-align:middle;")
    st.markdown(f'''
        <div class="section-header">
            {target_icon}
            <span>Prediction Results</span>
        </div>
    ''', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)

    with col1:
        confidence = probabilities[prediction] * 100

        if confidence >= 70:
            confidence_level = "High"
            confidence_color = "#10b981"
        elif confidence >= 55:
            confidence_level = "Moderate"
            confidence_color = "#f59e0b"
        else:
            confidence_level = "Low"
            confidence_color = "#ef4444"

        sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        top_class, top_prob = sorted_probs[0]
        second_class, second_prob = sorted_probs[1]
        margin = (top_prob - second_prob) * 100

        card_target_icon = icon_html("target", size=18, color="#94a3b8", style="vertical-align:middle; margin-right:6px;")

        st.markdown(f'''
            <div class="card">
                <div class="card-header">
                    {card_target_icon}
                    <span>Predicted Class</span>
                </div>
                <div class="metric-value" style="color: {'#10b981' if prediction == 'High' else '#f59e0b' if prediction == 'Medium' else '#ef4444'};">
                    {prediction}
                </div>
                <div class="metric-delta" style="color: {confidence_color}; margin-top: 0.5rem;">
                    {confidence:.1f}% confidence ({confidence_level})
                </div>
            </div>
        ''', unsafe_allow_html=True)

        if margin < 5:
            warn_icon = icon_html("alert-triangle", size=18, color="#f59e0b", style="vertical-align:middle; flex-shrink:0;")
            st.markdown(f'''
                <div class="alert alert-warning">
                    {warn_icon}
                    <span>Uncertain: Model predicts {prediction}, but {second_class} is nearly as likely (difference: {margin:.1f}%).</span>
                </div>
            ''', unsafe_allow_html=True)
        elif confidence >= 70:
            if prediction == "High":
                check_icon = icon_html("check-circle", size=18, color="#10b981", style="vertical-align:middle; flex-shrink:0;")
                st.markdown(f'''<div class="alert alert-success">{check_icon}<span>This student is predicted to perform well!</span></div>''', unsafe_allow_html=True)
            elif prediction == "Medium":
                info_icon = icon_html("info", size=18, color="#3b82f6", style="vertical-align:middle; flex-shrink:0;")
                st.markdown(f'''<div class="alert alert-info">{info_icon}<span>This student is predicted to have moderate performance.</span></div>''', unsafe_allow_html=True)
            else:
                warn_icon = icon_html("alert-triangle", size=18, color="#f59e0b", style="vertical-align:middle; flex-shrink:0;")
                st.markdown(f'''<div class="alert alert-warning">{warn_icon}<span>This student may need additional support.</span></div>''', unsafe_allow_html=True)
        else:
            info_icon = icon_html("info", size=18, color="#3b82f6", style="vertical-align:middle; flex-shrink:0;")
            st.markdown(f'''<div class="alert alert-info">{info_icon}<span>Moderate confidence: {prediction} is most likely, but other outcomes are possible.</span></div>''', unsafe_allow_html=True)

       
    with col2:
        # Confidence gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            title={'text': "Confidence", 'font': {'size': 16, 'family': 'Inter', 'color': '#f1f5f9'}},
            number={'suffix': "%", 'font': {'size': 36, 'family': 'Inter'}},
            gauge={
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': '#94a3b8'},
                'bar': {'color': "#667eea"},
                'bgcolor': "#1e293b",
                'borderwidth': 2,
                'bordercolor': "#334155",
                'steps': [
                    {'range': [0, 33], 'color': '#374151'},
                    {'range': [33, 66], 'color': '#4b5563'},
                    {'range': [66, 100], 'color': '#059669'}
                ],
                'threshold': {
                    'line': {'color': "#10b981", 'width': 3},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        fig_gauge.update_layout(
            height=280,
            margin=dict(l=20, r=20, t=50, b=20),
            paper_bgcolor='#0f172a',
            plot_bgcolor='#0f172a',
            font=dict(family='Inter', color='#f1f5f9')
        )
        
        st.plotly_chart(fig_gauge, use_container_width=True)
        
    with col3:
        # Probability distribution
        prob_df = pd.DataFrame({
            'Class': list(probabilities.keys()),
            'Probability': [v * 100 for v in probabilities.values()]
        }).sort_values('Probability', ascending=False)
        
        fig_probs = px.bar(
            prob_df,
            x='Class',
            y='Probability',
            title="Class Probabilities",
            color='Probability',
            color_continuous_scale=[[0, '#e0e7ff'], [0.5, '#818cf8'], [1, '#4f46e5']],
            text='Probability'
        )
        
        fig_probs.update_traces(
            texttemplate='%{text:.1f}%',
            textposition='outside',
            marker_line_color='#6366f1',
            marker_line_width=1.5
        )
        
        fig_probs.update_layout(
            showlegend=False,
            height=280,
            yaxis_title="Probability (%)",
            xaxis_title="",
            margin=dict(l=20, r=20, t=50, b=20),
            paper_bgcolor='#0f172a',
            plot_bgcolor='#0f172a',
            font=dict(family='Inter', size=12, color='#f1f5f9'),
            yaxis=dict(gridcolor='#334155', title_font=dict(color='#f1f5f9')),
            xaxis=dict(tickfont=dict(color='#f1f5f9')),
            title_font=dict(color='#f1f5f9')
        )
        
        st.plotly_chart(fig_probs, use_container_width=True)
    
    st.markdown("<hr>", unsafe_allow_html=True)
    
    activity_icon = icon_html("activity", size=24, color="#f1f5f9", style="vertical-align:middle;")
    st.markdown(f'''
        <div class="section-header">
            {activity_icon}
            <span>Feature Analysis</span>
        </div>
        <p style="color: hsl(var(--muted-foreground)); margin-bottom: 1.5rem;">
            Understanding how each feature contributed to the prediction
        </p>
    ''', unsafe_allow_html=True)
    
    contributions_df = get_feature_contributions(classifier, input_data)
    
    fig_contributions = px.bar(
        contributions_df,
        x='Feature',
        y='Importance',
        color='Class',
        barmode='group',
        title="",
        color_discrete_map={'High': '#10b981', 'Medium': '#f59e0b', 'Low': '#ef4444'}
    )
    
    fig_contributions.update_layout(
        height=400,
        xaxis_title="",
        yaxis_title="Relative Importance (%)",
        legend_title="Performance Class",
        hovermode='x unified',
        paper_bgcolor='#0f172a',
        plot_bgcolor='#0f172a',
        font=dict(family='Inter', size=12, color='#f1f5f9'),
        yaxis=dict(
            gridcolor='#334155',
            title_font=dict(color='#f1f5f9'),
            tickfont=dict(color='#f1f5f9')
        ),
        xaxis=dict(
            tickfont=dict(color='#f1f5f9')
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color='#f1f5f9')
        ),
        legend_title_font=dict(color='#f1f5f9')
    )
    st.plotly_chart(fig_contributions, use_container_width=True)
    
    info_exp_icon = icon_html("info", size=16, color="#94a3b8", style="vertical-align:middle; margin-right:4px;")
    with st.expander("Understanding Feature Contributions"):
        st.markdown("""
        **How to read this chart:**
        - Higher bars indicate stronger evidence for that performance class
        - Each feature contributes independently (Naive Bayes assumption)
        - The algorithm combines all features to make the final prediction
        """)
        
        st.markdown("**Your Input Summary:**")
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**Part-time job:** {part_time_job}")
            st.markdown(f"**Absence days:** {absence_days}")
            st.markdown(f"**Extracurricular:** {extracurricular}")
        with col_b:
            st.markdown(f"**Study hours/week:** {study_hours}")
            st.markdown(f"**Gender:** {gender}")

        

# ============================================================================
# MODEL PERFORMANCE DASHBOARD
# ============================================================================

st.markdown("<hr>", unsafe_allow_html=True)

trending_icon = icon_html("trending-up", size=24, color="#f1f5f9", style="vertical-align:middle;")
st.markdown(f'''
    <div class="section-header">
        {trending_icon}
        <span>Model Performance</span>
    </div>
    <p style="color: hsl(var(--muted-foreground)); margin-bottom: 1.5rem;">
        Comprehensive evaluation metrics from testing on 400 unseen samples
    </p>
''', unsafe_allow_html=True)

perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)

with perf_col1:
    st.markdown(f'''
        <div class="card">
            <div class="metric-label">Training Accuracy</div>
            <div class="metric-value">{model_stats['train_accuracy']*100:.2f}%</div>
            <div style="font-size: 0.75rem; color: hsl(var(--muted-foreground)); margin-top: 0.5rem;">
                1,600 samples
            </div>
        </div>
    ''', unsafe_allow_html=True)

with perf_col2:
    st.markdown(f'''
        <div class="card">
            <div class="metric-label">Testing Accuracy</div>
            <div class="metric-value">{model_stats['test_accuracy']*100:.2f}%</div>
            <div style="font-size: 0.75rem; color: hsl(var(--muted-foreground)); margin-top: 0.5rem;">
                400 samples
            </div>
        </div>
    ''', unsafe_allow_html=True)

with perf_col3:
    metrics = model_stats['metrics']
    total_support = sum([metrics[c]['support'] for c in classifier.classes])
    weighted_f1 = sum([metrics[c]['f1_score'] * metrics[c]['support'] 
                      for c in classifier.classes]) / total_support
    
    st.markdown(f'''
        <div class="card">
            <div class="metric-label">Weighted F1-Score</div>
            <div class="metric-value">{weighted_f1:.4f}</div>
            <div style="font-size: 0.75rem; color: hsl(var(--muted-foreground)); margin-top: 0.5rem;">
                All classes
            </div>
        </div>
    ''', unsafe_allow_html=True)

with perf_col4:
    st.markdown('''
        <div class="card">
            <div class="metric-label">Dataset Size</div>
            <div class="metric-value">2,000</div>
            <div style="font-size: 0.75rem; color: hsl(var(--muted-foreground)); margin-top: 0.5rem;">
                Student records
            </div>
        </div>
    ''', unsafe_allow_html=True)

st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)

barchart_icon = icon_html("bar-chart", size=20, color="#f1f5f9", style="vertical-align:middle; margin-right:6px;")
st.markdown(f'''
    <div style="font-size: 1.125rem; font-weight: 600; margin-bottom: 1rem; display:flex; align-items:center; gap:0.5rem;">
        {barchart_icon}
        <span>Detailed Performance Analysis</span>
    </div>
''', unsafe_allow_html=True)

conf_col1, conf_col2 = st.columns([1.2, 1])

with conf_col1:
    # Get confusion matrix
    conf_matrix = model_stats['conf_matrix']
    
    # Create heatmap
    fig_conf = go.Figure(data=go.Heatmap(
        z=conf_matrix,
        x=list(classifier.classes),
        y=list(classifier.classes),
        colorscale=[[0, '#1e293b'], [0.5, '#3b82f6'], [1, '#1d4ed8']],
        text=conf_matrix,
        texttemplate='%{text}',
        textfont={"size": 18, "family": "Inter", "color": "#f1f5f9"},
        hoverongaps=False,
        hovertemplate='True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>'
    ))
    
    fig_conf.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
        height=400,
        paper_bgcolor='#0f172a',
        plot_bgcolor='#0f172a',
        font=dict(family='Inter', size=12, color='#f1f5f9'),
        title_font=dict(size=16, color='#f1f5f9'),
        xaxis=dict(
            title_font=dict(color='#f1f5f9'),
            tickfont=dict(color='#f1f5f9')
        ),
        yaxis=dict(
            autorange='reversed',
            title_font=dict(color='#f1f5f9'),
            tickfont=dict(color='#f1f5f9')
        )
    )
    
    st.plotly_chart(fig_conf, use_container_width=True)

with conf_col2:
    # Per-class metrics table
    metrics_data = []
    for c in classifier.classes:
        metrics_data.append({
            'Class': c,
            'Precision': f"{metrics[c]['precision']:.3f}",
            'Recall': f"{metrics[c]['recall']:.3f}",
            'F1-Score': f"{metrics[c]['f1_score']:.3f}",
            'Support': metrics[c]['support']
        })
    
    metrics_df = pd.DataFrame(metrics_data)
    
    table_icon = icon_html("table", size=18, color="#f1f5f9", style="vertical-align:middle; margin-right:6px;")
    st.markdown(f'''
        <div style="font-weight: 600; margin-bottom: 0.75rem; display:flex; align-items:center;">
            {table_icon}
            <span>Per-Class Metrics</span>
        </div>
    ''', unsafe_allow_html=True)
    
    st.dataframe(
        metrics_df,
        hide_index=True,
        use_container_width=True
    )
    
    lightbulb_icon = icon_html("lightbulb", size=18, color="#f1f5f9", style="vertical-align:middle; margin-right:6px;")
    st.markdown(f'''
        <div style="font-weight: 600; margin: 1.5rem 0 0.75rem 0; display:flex; align-items:center;">
            {lightbulb_icon}
            <span>Key Findings</span>
        </div>
    ''', unsafe_allow_html=True)
    
    st.markdown("""
    - **High class:** Good recall (73.1%) but moderate precision
    - **Medium class:** Lower recall (36.1%), many misclassified as High
    - **Low class:** Very few samples (class imbalance issue)
    """)

st.markdown("<hr>", unsafe_allow_html=True)

brain_icon = icon_html("brain", size=16, color="#94a3b8", style="vertical-align:middle; margin-right:4px;")
with st.expander("About This Model"):
    
    about_col1, about_col2 = st.columns(2)
    
    with about_col1:
        brain_lg = icon_html("brain", size=20, color="#f1f5f9", style="vertical-align:middle; margin-right:6px;")
        st.markdown(f"""
        ### {brain_lg} Algorithm: Gaussian Naive Bayes
        
        **Implementation:**
        - Built from scratch (no sklearn)
        - Uses Bayes' Theorem for classification
        - Assumes Gaussian distribution for continuous features
        - Log probabilities prevent numerical underflow
        
        **Features Used:**
        1. Part-time job status (boolean)
        2. Absence days (continuous, 0-20)
        3. Extracurricular activities (boolean)
        4. Weekly self-study hours (continuous, 0-40)
        5. Gender (categorical)
        
        **Performance Classes:**
        - **High:** Average score ≥ 80%
        - **Medium:** Average score 60-79%
        - **Low:** Average score < 60%
        """, unsafe_allow_html=True)
    
    with about_col2:
        book_icon = icon_html("book-open", size=20, color="#f1f5f9", style="vertical-align:middle; margin-right:6px;")
        warn_lg = icon_html("alert-triangle", size=20, color="#f59e0b", style="vertical-align:middle; margin-right:6px;")
        st.markdown(f"""
        ### {book_icon} Dataset Information
        
        **Source:** Kaggle - Student Performance Dataset  
        **Size:** 2,000 fictional high school student records  
        **Split:** 80% training (1,600) / 20% testing (400)  
        **Random Seed:** 42 (for reproducibility)
        
        **Class Distribution:**
        - High: 1,154 students (57.7%)
        - Medium: 844 students (42.2%)
        - Low: 2 students (0.1%)
        
        
        ### {warn_lg} Limitations
        
        - Behavioral features alone are insufficient for perfect prediction
        - Class imbalance (very few "Low" performers)
        - Assumes feature independence (may not hold in reality)
        - 56% accuracy indicates academic performance depends on many factors
        """, unsafe_allow_html=True)

st.markdown("""
    <div class="custom-footer">
        <p style="font-weight: 500; margin-bottom: 0.5rem;">
            Built with Streamlit &middot; Powered by Gaussian Naive Bayes
        </p>
        <p style="font-size: 0.8rem;">
            &copy; 2026 Ebenezer Obi
        </p>
    </div>
""", unsafe_allow_html=True)