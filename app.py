import streamlit as st
import os
import brain  # Importing our logic module
from dotenv import load_dotenv

# 1. Load Environment Variables
load_dotenv()
GROQ_API_KEY = os.getenv("groq_api_key")

# 2. App Config
st.set_page_config(page_title="Groq YouTube Chat Pro", page_icon="⚡")
st.title("📺 YouTube Chatbot")
st.caption("Powered by Groq (Llama 3.3) & LangChain")

# 3. Check API Key
if not GROQ_API_KEY:
    st.error("⚠️ API Key not found! Please create a .env file with groq_api_key='your_key'")
    st.stop()

# 4. Initialize Session State
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# 5. Sidebar / Input
with st.sidebar:
    st.header("Settings")
    st.success("API Key Loaded from .env")
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

url = st.text_input("YouTube Video URL")

# 6. Process Video Logic
if st.button("Process Video"):
    if not url:
        st.error("Please enter a URL")
    else:
        status_container = st.status("Processing video...", expanded=True)
        
        try:
            status_container.write("📥 Downloading audio...")
            audio_file, title = brain.download_audio(url)
            
            status_container.write("🔪 Splitting audio into chunks...")
            chunk_files = brain.split_audio_ffmpeg(audio_file)
            
            # Remove original large file to save space
            if os.path.exists(audio_file):
                os.remove(audio_file)
            
            # Callback to update progress bar in UI
            def update_progress(progress, text):
                status_container.write(text)
            
            status_container.write("⚡ Transcribing chunks...")
            segments = brain.transcribe_segments_smart(chunk_files, GROQ_API_KEY, update_progress)
            
            status_container.write("🧩 Organizing knowledge...")
            documents = brain.process_segments_into_documents(segments)
            
            status_container.write("🧠 Building AI brain...")
            st.session_state.vector_db = brain.create_vector_db(documents)
            st.session_state.video_title = title
            
            status_container.update(label="Ready! Chat below.", state="complete", expanded=False)
            st.rerun()
            
        except Exception as e:
            status_container.update(label="Error", state="error")
            st.error(f"An error occurred: {e}")

# 7. Chat Interface
if st.session_state.vector_db:
    st.divider()
    st.subheader(f"Chat with: {st.session_state.get('video_title', 'Video')}")

    # Display history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle user input
    if prompt := st.chat_input("Ask a question..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            try:
                # Get the chain from brain.py
                rag_chain = brain.get_rag_chain(st.session_state.vector_db, GROQ_API_KEY)
                
                response_container = st.empty()
                full_response = ""
                
                # Stream response
                for chunk in rag_chain.stream(prompt):
                    full_response += chunk
                    response_container.markdown(full_response)
                
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                
            except Exception as e:
                st.error(f"Error generating response: {e}")