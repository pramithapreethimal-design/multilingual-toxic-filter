import streamlit as st
import joblib
from scipy.sparse import hstack
import pandas as pd
from datetime import datetime
import re

# Page configuration
st.set_page_config(
    page_title="️ Toxic Comment Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .stTextArea textarea { font-size: 16px; }
    .metric-card {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .disclaimer {
        font-size: 0.85em;
        color: #6c757d;
        font-style: italic;
    }
    </style>
""", unsafe_allow_html=True)

# Cache model loading
@st.cache_resource
def load_models():
    """Load all models with error handling"""
    try:
        model = joblib.load("models/toxic_comment_model.pkl")
        word_vectorizer = joblib.load("models/word_vectorizer.pkl")
        char_vectorizer = joblib.load("models/char_vectorizer.pkl")
        return model, word_vectorizer, char_vectorizer
    except FileNotFoundError as e:
        st.error(f"Model file not found: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()

# Load models
model, word_vectorizer, char_vectorizer = load_models()

# Initialize session state
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

# Rule-based toxic words list (for supplementary scanning only)
TOXIC_WORDS = {
    'hate_speech': ['hate', 'hatred', 'despise', 'loathe'],
    'violence': ['kill', 'murder', 'die', 'death', 'violence', 'attack'],
    'insults': ['idiot', 'stupid', 'dumb', 'fool', 'moron', 'loser'],
    'profanity': ['damn', 'hell', 'crap', 'ass', 'bullshit'],
    'threats': ['threat', 'hurt', 'harm', 'destroy', 'ruin']
}

def highlight_toxic_text(text):
    """Rule-based text highlighting with categories"""
    highlighted_text = text
    found_categories = []
    
    for category, words in TOXIC_WORDS.items():
        for word in words:
            pattern = re.compile(re.escape(word), re.IGNORECASE)
            if pattern.search(text):
                if category not in found_categories:
                    found_categories.append(category)
                highlighted_text = pattern.sub(
                    f'<mark style="background-color: #ff6b6b; color: white; padding: 2px 6px; border-radius: 3px;">{word}</mark>',
                    highlighted_text
                )
    
    return highlighted_text, found_categories

def analyze_comment(comment):
    """Analyze a single comment using the ML model"""
    try:
        # Feature extraction
        word_features = word_vectorizer.transform([comment])
        char_features = char_vectorizer.transform([comment])
        combined_features = hstack([word_features, char_features])
        
        # Prediction
        prediction = model.predict(combined_features)[0]
        probability = model.predict_proba(combined_features)[0]
        
        return {
            'prediction': prediction,
            'toxic_prob': probability[1],
            'safe_prob': probability[0],
            'confidence': max(probability) * 100,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
    except Exception as e:
        st.error(f"Analysis error: {e}")
        return None

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings & Stats")
    
    st.subheader("📊 Session Statistics")
    total_analyzed = len(st.session_state.analysis_history)
    toxic_count = sum(1 for h in st.session_state.analysis_history if h['prediction'] == 1)
    safe_count = total_analyzed - toxic_count
    
    st.metric("Total Analyzed", total_analyzed)
    st.metric("Toxic Comments", toxic_count)
    st.metric("Safe Comments", safe_count)
    
    if total_analyzed > 0:
        toxic_percentage = (toxic_count / total_analyzed) * 100
        st.progress(toxic_percentage / 100)
        st.caption(f"{toxic_percentage:.1f}% toxic rate in this session")
    
    st.divider()
    
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.analysis_history = []
        st.rerun()
    
    st.divider()
    
    # Export history
    if st.session_state.analysis_history:
        st.subheader("📥 Export Data")
        df = pd.DataFrame(st.session_state.analysis_history)
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name=f"toxic_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )

# Main content
st.title("🛡️ Multilingual Toxic Comment Detector")
st.markdown("""
    <div style='background-color: #e3f2fd; padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
        <h4 style='margin: 0; color: #1976d2;'>📋 About This Tool</h4>
        <p style='margin: 10px 0 0 0; color: #424242;'>
            Advanced toxic comment detection using <b>Naive Bayes</b> with <b>TF-IDF Word + Character N-grams</b>.
            This model analyzes text patterns to identify potentially harmful content.
        </p>
    </div>
""", unsafe_allow_html=True)

# Input section
col1, col2 = st.columns([3, 1])
with col1:
    comment = st.text_area(
        "Enter your comment for analysis:",
        placeholder="Type or paste your comment here...",
        height=150,
        help="Enter text in any language. The model supports multilingual content."
    )

with col2:
    st.markdown("### Quick Actions")
    analyze_btn = st.button(" Analyze Comment", type="primary", use_container_width=True)
    
    # Sample comments
    st.markdown("#### 📝 Try Samples:")
    if st.button("Toxic Sample", use_container_width=True):
        st.session_state.sample_text = "You are such an idiot! I hate you!"
        st.rerun()
    if st.button("Safe Sample", use_container_width=True):
        st.session_state.sample_text = "Great post! I really enjoyed reading this."
        st.rerun()
    
    if 'sample_text' in st.session_state:
        comment = st.session_state.sample_text
        del st.session_state.sample_text

# Analysis
if analyze_btn:
    if not comment.strip():
        st.warning("⚠️ Please enter a comment to analyze")
    else:
        with st.spinner("🔍 Analyzing comment..."):
            result = analyze_comment(comment)
            
            if result:
                # Add to history
                history_entry = {
                    'comment': comment[:100] + "..." if len(comment) > 100 else comment,
                    'prediction': 'Toxic' if result['prediction'] == 1 else 'Safe',
                    'toxic_probability': round(result['toxic_prob'], 4),
                    'confidence': round(result['confidence'], 2),
                    'timestamp': result['timestamp']
                }
                st.session_state.analysis_history.insert(0, history_entry)
                
                # Display results
                st.divider()
                st.subheader("📊 ML Model Results")
                
                # Main result display
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if result['prediction'] == 1:
                        st.error("🚨 TOXIC COMMENT")
                        st.metric("Classification", "Toxic")
                    else:
                        st.success("✅ SAFE COMMENT")
                        st.metric("Classification", "Safe")
                
                with col2:
                    st.info(" Confidence")
                    st.metric("Score", f"{result['confidence']:.2f}%")
                    st.progress(result['confidence'] / 100)
                
                with col3:
                    st.warning(" Probabilities")
                    st.metric("Toxic", f"{result['toxic_prob']:.2%}")
                    st.metric("Safe", f"{result['safe_prob']:.2%}")
                
                # Detailed probability breakdown
                st.divider()
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 🎯 Probability Distribution")
                    prob_data = pd.DataFrame({
                        'Category': ['Safe', 'Toxic'],
                        'Probability': [result['safe_prob'], result['toxic_prob']]
                    })
                    st.bar_chart(prob_data.set_index('Category'), use_container_width=True)
                
                with col2:
                    # RENAMED SECTION AS REQUESTED
                    st.markdown("### 🔍 Keyword Scan")
                    st.caption("*(Note: This is a supplementary rule-based dictionary scan. It may not perfectly align with the ML model's internal decision boundary.)*")
                    
                    highlighted_text, categories = highlight_toxic_text(comment)
                    
                    if categories:
                        st.markdown("**Matched Categories:**")
                        for cat in categories:
                            st.warning(f"• {cat.replace('_', ' ').title()}")
                    else:
                        st.info("No explicit dictionary keywords matched.")
                    
                    st.markdown("**Highlighted Text:**")
                    st.markdown(highlighted_text, unsafe_allow_html=True)
                
                # Comment details
                with st.expander("📝 Full Comment Details"):
                    st.write(f"**Original Text:** {comment}")
                    st.write(f"**Length:** {len(comment)} characters")
                    st.write(f"**Words:** {len(comment.split())}")
                    st.write(f"**Analyzed at:** {result['timestamp']}")

# History section
if st.session_state.analysis_history:
    st.divider()
    st.subheader("📜 Recent Analysis History")
    
    for i, entry in enumerate(st.session_state.analysis_history[:5]):
        with st.expander(f"{'🚨' if entry['prediction'] == 'Toxic' else '✅'} {entry['comment']} - {entry['timestamp']}", expanded=(i==0)):
            col1, col2, col3 = st.columns(3)
            col1.metric("Result", entry['prediction'])
            col2.metric("Toxic Prob", f"{entry['toxic_probability']:.2%}")
            col3.metric("Confidence", f"{entry['confidence']:.1f}%")

# Footer
st.divider()
st.markdown("""
    <div style='text-align: center; color: #757575; padding: 20px;'>
        <p>🛡️ Built with Streamlit | Model: Naive Bayes + TF-IDF</p>
        <p class='disclaimer'>Remember: This is an automated tool. Always review flagged content manually.</p>
    </div>
""", unsafe_allow_html=True)