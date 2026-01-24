# streamlit frontend for bilingual asr
# simple ui for uploading audio and viewing transcription

import streamlit as st
import requests
import os

# api endpoint
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Bilingual ASR",
    page_icon="🎤",
    layout="wide"
)

# custom css for cleaner look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .result-box {
        background-color: #ffffff;
        color: #1a1a1a;
        padding: 1.5rem;
        border-radius: 8px;
        margin-top: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #e0e0e0;
        font-size: 1.1rem;
        line-height: 1.6;
    }
    .metric-label {
        color: #666;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# sidebar with model metrics
with st.sidebar:
    st.markdown("### 📊 Model Performance")
    
    try:
        metrics_response = requests.get(f"{API_URL}/metrics", timeout=5)
        if metrics_response.status_code == 200:
            metrics = metrics_response.json()
            
            st.markdown(f"**Models:** `{metrics['model']}`")
            st.markdown(f"**Samples Tested:** {metrics['samples_evaluated']}")
            
            st.markdown("---")
            st.markdown("**Combined Average**")
            
            # word accuracy with progress bar
            st.metric("Word Accuracy (WACC)", f"{metrics['wacc']}%")
            st.progress(metrics['wacc'] / 100)
            
            # error rates
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("WER", f"{metrics['wer']}%")
            with col_b:
                st.metric("CER", f"{metrics['cer']}%")
            
            # speed metric
            st.metric("RTFx (Speed)", f"{metrics['rtfx']}x", help="Real-time factor. Higher = faster than real-time")
            
            # per-language breakdown
            if "breakdown" in metrics:
                st.markdown("---")
                
                with st.expander("🇧🇩 Bangla Metrics"):
                    bn = metrics["breakdown"]["bangla"]
                    st.caption(f"Model: {bn['model']}")
                    st.metric("WACC", f"{bn['wacc']}%")
                    st.metric("WER", f"{bn['wer']}%")
                
                with st.expander("🇬🇧 English Metrics"):
                    en = metrics["breakdown"]["english"]
                    st.caption(f"Model: {en['model']}")
                    st.metric("WACC", f"{en['wacc']}%")
                    st.metric("WER", f"{en['wer']}%")
            
        else:
            st.warning("Could not load metrics")
    except requests.exceptions.ConnectionError:
        st.info("Start the API to see model metrics")
    except Exception as e:
        st.error(f"Error loading metrics: {str(e)}")

# header
st.markdown('<p class="main-header">ASR for Technohaven Company Ltd. by Ahnaf Samin</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload audio files for transcription (Bangla and English)</p>', unsafe_allow_html=True)

# create two columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Audio Input")
    
    # file uploader
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "flac", "ogg", "m4a", "webm"],
        help="Supported formats: WAV, MP3, FLAC, OGG, M4A, WEBM"
    )
    
    if uploaded_file:
        st.audio(uploaded_file, format="audio/wav")
        
        # transcribe button
        if st.button("Transcribe", type="primary", use_container_width=True):
            with st.spinner("Processing..."):
                try:
                    # send to api
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                    response = requests.post(f"{API_URL}/transcribe", files=files, timeout=120)
                    
                    if response.status_code == 200:
                        result = response.json()
                        st.session_state["result"] = result
                    else:
                        st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
                        
                except requests.exceptions.ConnectionError:
                    st.error("Could not connect to API. Make sure the backend is running.")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

with col2:
    st.subheader("Transcription")
    
    if "result" in st.session_state:
        result = st.session_state["result"]
        
        # transcription text - render inside styled div
        transcription_text = result["transcription"]
        st.markdown(f'<div class="result-box">{transcription_text}</div>', unsafe_allow_html=True)
        
        # metrics row
        m1, m2, m3 = st.columns(3)
        
        with m1:
            lang_display = "Bangla" if result["language"] == "bn" else "English"
            st.metric("Language", lang_display)
        
        with m2:
            st.metric("Latency", f"{result['latency_ms']} ms")
        
        with m3:
            word_count = len(result["transcription"].split())
            st.metric("Words", word_count)
        
        # copy button
        if st.button("Copy Text"):
            st.code(result["transcription"])
            st.success("Text copied to clipboard area above")
    else:
        st.info("Upload an audio file and click Transcribe to see results here.")

# footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #888;'>Bilingual ASR System - Bangla & English</p>",
    unsafe_allow_html=True
)
