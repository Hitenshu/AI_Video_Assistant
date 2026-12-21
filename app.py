
import streamlit as st
from pathlib import Path

from dotenv import load_dotenv
from main import run_pipeline
from core.rag_engine import ask_question

load_dotenv()

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0a0a0f;
    color: #e8e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111118;
}

h1, h2, h3 {
    color: #e8e8f0;
}

.main-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #ffffff, #9f67ff, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: #8888a8;
    font-size: 0.9rem;
    letter-spacing: 2px;
}

.result-card {
    background: #111118;
    border: 1px solid #2a2a3a;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
}

.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #5b21b6);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

.stButton > button:hover {
    border: 1px solid #9f67ff;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "result" not in st.session_state:
    st.session_state.result = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🎬 AI Video Assistant")
    st.caption("TRANSCRIBE • SUMMARISE • ANALYSE")

    st.divider()

    input_type = st.radio(
        "Choose input type",
        ["YouTube URL", "Upload Video / Audio"]
    )

    source = None
    uploaded_file = None

    if input_type == "YouTube URL":

        youtube_url = st.text_input(
            "YouTube URL",
            placeholder="Paste your YouTube link here"
        )

        source = youtube_url.strip()

    else:

        uploaded_file = st.file_uploader(
            "Upload your video or audio",
            type=[
                "mp4", "mkv", "mov", "avi", "webm",
                "mp3", "wav", "m4a", "ogg", "flac"
            ]
        )

    language = st.selectbox(
        "Transcript Language",
        ["english", "hindi", "hinglish"]
    )

    analyse_button = st.button(
        "Analyse Video",
        use_container_width=True
    )

    st.divider()

    st.caption("Powered by Groq Whisper, LangChain and ChromaDB")


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">AI Video Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">YOUR PERSONAL VIDEO INTELLIGENCE ASSISTANT</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# PROCESS VIDEO
# --------------------------------------------------

if analyse_button:

    if input_type == "YouTube URL" and not source:
        st.error("Please enter a YouTube URL.")

    elif input_type == "Upload Video / Audio" and uploaded_file is None:
        st.error("Please upload a video or audio file.")

    else:

        try:

            # Reset previous results
            st.session_state.result = None
            st.session_state.chat_history = []

            # Save uploaded file
            if input_type == "Upload Video / Audio":

                download_dir = Path("downloads")
                download_dir.mkdir(exist_ok=True)

                source = download_dir / uploaded_file.name

                with open(source, "wb") as file:
                    file.write(uploaded_file.getbuffer())

                source = str(source)

            # Run complete pipeline
            with st.spinner(
                "Processing your video... This may take some time."
            ):

                result = run_pipeline(
                    source=source,
                    language=language
                )

            st.session_state.result = result

            st.success("Video analysis completed successfully!")

        except Exception as e:

            st.error(f"An error occurred: {str(e)}")


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if st.session_state.result:

    result = st.session_state.result

    st.markdown("## 📌 Video Title")
    st.subheader(result["title"])

    st.divider()

    # Summary and insights
    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 📋 Summary")

        st.markdown(
            result["summary"]
        )

    with col2:

        st.markdown("### 🔍 Key Insights")

        st.markdown(
            result["insights"]
        )

    st.divider()

    # Transcript
    st.markdown("### 📝 Full Transcript")

    with st.expander("View complete transcript"):

        st.text_area(
            "Transcript",
            value=result["transcript"],
            height=300,
            disabled=True,
            label_visibility="collapsed"
        )

    # Download transcript
    st.download_button(
        label="Download Transcript",
        data=result["transcript"],
        file_name="video_transcript.txt",
        mime="text/plain"
    )

    st.divider()

    # --------------------------------------------------
    # CHAT WITH VIDEO
    # --------------------------------------------------

    st.markdown("## 💬 Chat with Your Video")

    st.caption(
        "Ask questions and get answers based on your video transcript."
    )

    # Display chat history
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    question = st.chat_input(
        "Ask anything about your video..."
    )

    if question:

        try:

            with st.spinner("Finding your answer..."):

                answer = ask_question(
                    result["rag_chain"],
                    question
                )

            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer
            })

            st.rerun()

        except Exception as e:

            st.error(f"Unable to answer: {str(e)}")

    if st.session_state.chat_history:

        if st.button("Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()


# --------------------------------------------------
# EMPTY STATE
# --------------------------------------------------

else:

    st.markdown("---")

    st.markdown(
        "<h2 style='text-align:center;'>Ready to Analyse</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <p style='text-align:center;color:#8888a8;'>
        Upload a video or paste a YouTube URL to get started.
        </p>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("**Transcription**\n\nConvert speech into text.")

    with col2:
        st.info("**AI Summary**\n\nGenerate summaries and insights.")

    with col3:
        st.info("**RAG Chat**\n\nAsk questions about your video.")
