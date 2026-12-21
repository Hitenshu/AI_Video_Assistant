
import os
from dotenv import load_dotenv
from groq import Groq

# Load API key from .env file
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Groq Whisper model
MODEL_NAME = os.getenv("GROQ_WHISPER_MODEL")


def transcribe_chunk(chunk_path, language="hinglish"):
    """Transcribe one audio chunk using Groq Whisper."""

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not found in .env file")

    # Connect to Groq
    client = Groq(api_key=GROQ_API_KEY)

    # Prepare transcription settings
    options = {
        "model": MODEL_NAME,
        "response_format": "json",
        "temperature": 0.0
    }

    # Set language when it is known
    if language.lower() == "english":
        options["language"] = "en"

    elif language.lower() == "hindi":
        options["language"] = "hi"

    # For Hinglish, let Whisper detect the language automatically

    # Open audio file and send it to Groq
    with open(chunk_path, "rb") as audio_file:
        result = client.audio.transcriptions.create(
            file=audio_file,
            **options
        )

    return result.text


def transcribe_all(chunks, language="english"):
    """Transcribe all audio chunks and combine the results."""

    full_transcript = []

    print("Using Groq Whisper for transcription.")

    for i, chunk in enumerate(chunks):

        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")

        text = transcribe_chunk(chunk, language)

        full_transcript.append(text)

    print("Transcription complete.")

    return " ".join(full_transcript).strip()
