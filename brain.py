import os
import glob
import subprocess
import imageio_ffmpeg
import yt_dlp
from groq import Groq
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Constants
CHUNK_SIZE_SECONDS = 600  # 10 minutes

def get_ffmpeg_exe():
    """Returns the path to the binary ffmpeg executable included in imageio-ffmpeg"""
    return imageio_ffmpeg.get_ffmpeg_exe()

def format_timestamp(seconds):
    """Converts seconds to MM:SS format"""
    minutes = int(seconds // 60)
    sec = int(seconds % 60)
    return f"{minutes:02}:{sec:02}"

def download_audio(youtube_url):
    """Downloads audio from YouTube using the local ffmpeg binary"""
    # Cleanup old files
    for file in glob.glob("audio*"):
        try:
            os.remove(file)
        except Exception:
            pass
    
    ffmpeg_path = get_ffmpeg_exe()
    
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': 'audio_original.%(ext)s',
        'quiet': True,
        'ffmpeg_location': ffmpeg_path,
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '128',
        }],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=True)
        return "audio_original.mp3", info['title']

def split_audio_ffmpeg(input_file):
    """Splits audio into API-safe chunks using FFmpeg"""
    ffmpeg_path = get_ffmpeg_exe()
    
    # Clean up old chunks
    for file in glob.glob("chunk_*.mp3"):
        try:
            os.remove(file)
        except Exception:
            pass
        
    # Command to split file into chunks
    cmd = [
        ffmpeg_path,
        "-i", input_file,
        "-f", "segment",
        "-segment_time", str(CHUNK_SIZE_SECONDS),
        "-c", "copy",
        "chunk_%03d.mp3"
    ]
    
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sorted(glob.glob("chunk_*.mp3"))

def transcribe_segments_smart(chunk_files, api_key, progress_callback=None):
    """Transcribes chunks and stitches timestamps"""
    client = Groq(api_key=api_key)
    full_segments = []
    total_chunks = len(chunk_files)
    
    for i, chunk_file in enumerate(chunk_files):
        if progress_callback:
            progress_callback((i + 1) / total_chunks, f"Transcribing part {i+1}/{total_chunks}...")
            
        time_offset = i * CHUNK_SIZE_SECONDS
        
        with open(chunk_file, "rb") as file:
            transcription = client.audio.transcriptions.create(
                file=(chunk_file, file.read()),
                model="whisper-large-v3-turbo",
                response_format="verbose_json",
            )
            
            for segment in transcription.segments:
                segment['start'] += time_offset
                segment['end'] += time_offset
                full_segments.append(segment)
        
        # Cleanup immediately
        os.remove(chunk_file)
        
    return full_segments

def process_segments_into_documents(segments):
    """Groups sentences into paragraphs for context"""
    documents = []
    current_chunk = ""
    current_start_time = 0
    
    for segment in segments:
        text = segment['text']
        start = segment['start']
        
        if current_chunk == "":
            current_start_time = start
            
        current_chunk += " " + text
        
        # Paragraph size ~800 chars
        if len(current_chunk) > 800:
            doc = Document(
                page_content=current_chunk.strip(), 
                metadata={"start_time": current_start_time}
            )
            documents.append(doc)
            current_chunk = ""
    
    if current_chunk:
        doc = Document(
            page_content=current_chunk.strip(), 
            metadata={"start_time": current_start_time}
        )
        documents.append(doc)
        
    return documents

def create_vector_db(documents):
    """Creates FAISS index using FastEmbed"""
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    db = FAISS.from_documents(documents, embeddings)
    return db

def get_rag_chain(vector_db, api_key):
    """Returns the LangChain RAG chain"""
    
    # 1. Retriever
    retriever = vector_db.as_retriever(search_kwargs={"k": 5})
    
    # 2. LLM
    llm = ChatGroq(
        groq_api_key=api_key, 
        model_name="llama-3.3-70b-versatile",
        temperature=0.3
    )
    
    # 3. Prompt
    system_template = """
    You are an expert assistant. Use the provided context to answer the question.
    
    RULES:
    1. Summarize the answer and EXPLICITLY cite the timestamp provided in the context (e.g., "At 02:15, he explains...").
    2. If the answer is NOT in the context, strictly say: "This topic is not discussed in the video."
    3. Be concise and professional.
    
    CONTEXT:
    {context}
    """
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_template),
        ("human", "{question}")
    ])
    
    def format_docs(docs):
        context_text = ""
        for doc in docs:
            ts = format_timestamp(doc.metadata['start_time'])
            context_text += f"[Timestamp: {ts}]\n{doc.page_content}\n\n"
        return context_text

    # 4. Chain
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain