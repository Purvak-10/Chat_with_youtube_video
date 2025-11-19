# Chat_with_youtube_video

📺 YouTube Chatbot⚡

Chat with any YouTube video—no matter the length.

This app downloads audio, splits it into safe chunks, transcribes it using Groq (Whisper), and lets you chat with the content using Llama 3.3. It cites timestamps for every answer.

🚀 Quick Start

1. Install Dependencies

Make sure you have Python installed.

pip install -r requirements.txt


2. Add API Key

Create a file named .env and add your free Groq API Key:

groq_api_key="gsk_YOUR_KEY_HERE"


3. Run App

streamlit run streamlit_app.py


📂 Files

streamlit_app.py: The frontend UI.

brain.py: The backend logic (downloading, splitting, AI).

requirements.txt: Dependencies.

⚠️ Notes

Error 413? The app automatically chunks audio to fix this.

FFmpeg? Included automatically via imageio-ffmpeg.
