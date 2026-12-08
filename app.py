import os
import streamlit as st
import pandas as pd
from google import genai

st.set_page_config(page_title="AI Data & Text Summarizer", page_icon="⚡", layout="wide")

st.title("⚡ AI-Powered Text & CSV Summarizer")
st.markdown("Extract structured insights using the Google Gemini API.")

# Sidebar Configuration
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Enter Gemini API Key:", type="password")
    if not api_key:
        api_key = os.environ.get("GEMINI_API_KEY", "")
    
    st.markdown("---")
    selected_model = st.selectbox("Model", ["gemini-3.5-flash-lite", "gemini-3.5-flash"])

tab1, tab2 = st.tabs(["📝 Text Summarization", "📊 CSV Analytics"])

def get_gemini_client(key: str):
    if not key:
        st.error("Please provide a valid Gemini API Key in the sidebar.")
        return None
    return genai.Client(api_key=key)

# --- TAB 1: TEXT SUMMARIZATION ---
with tab1:
    st.subheader("Text Summarizer")
    user_text = st.text_area("Paste text or notes here:", height=200)
    summary_format = st.selectbox("Format", ["Key Bullet Points", "Executive Summary", "Action Items"])

    if st.button("Generate Summary", type="primary"):
        if not user_text.strip():
            st.warning("Please enter text to summarize.")
        else:
            client = get_gemini_client(api_key)
            if client:
                with st.spinner("Processing..."):
                    prompt = f"Provide a concise summary in {summary_format} format:\n\n{user_text}"
                    try:
                        response = client.models.generate_content(
                            model=selected_model,
                            contents=prompt
                        )
                        st.markdown("### Output")
                        st.write(response.text)
                    except Exception as e:
                        st.error(f"API Error: {e}")

# --- TAB 2: CSV ANALYTICS ---
with tab2:
    st.subheader("CSV Profiler & Insights")

    if "csv_df" not in st.session_state:
        st.session_state["csv_df"] = None
        st.session_state["csv_name"] = None

    st.markdown("**Quick Demo Datasets:**")
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("🛒 Load E-Commerce Sales Sample", use_container_width=True):
            st.session_state["csv_df"] = pd.read_csv("sample_data/ecommerce_sales_q4.csv")
            st.session_state["csv_name"] = "ecommerce_sales_q4.csv"
    with btn_col2:
        if st.button("🏷️ Load Competitor Pricing Sample", use_container_width=True):
            st.session_state["csv_df"] = pd.read_csv("sample_data/competitor_pricing.csv")
            st.session_state["csv_name"] = "competitor_pricing.csv"

    uploaded_file = st.file_uploader("Or upload your own CSV file", type=["csv"])
    if uploaded_file is not None:
        st.session_state["csv_df"] = pd.read_csv(uploaded_file)
        st.session_state["csv_name"] = uploaded_file.name

    df = st.session_state["csv_df"]
    if df is not None:
        st.caption(f"Active Dataset: **{st.session_state['csv_name']}**")
        st.write("#### Data Preview", df.head())
        
        col1, col2 = st.columns(2)
        col1.metric("Total Rows", df.shape[0])
        col2.metric("Total Columns", df.shape[1])

        if st.button("Analyze CSV with AI", type="primary"):
            client = get_gemini_client(api_key)
            if client:
                with st.spinner("Analyzing data trends..."):
                    sample_data = df.head(15).to_string()
                    prompt = (
                        f"Analyze this dataset ({st.session_state['csv_name']}) and summarize "
                        f"key revenue/pricing trends, anomalies, and actionable recommendations:\n\n{sample_data}"
                    )
                    try:
                        response = client.models.generate_content(
                            model=selected_model,
                            contents=prompt
                        )
                        st.markdown("### Insights")
                        st.write(response.text)
                    except Exception as e:
                        st.error(f"API Error: {e}")
