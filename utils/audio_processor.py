
import os
import yt_dlp
import static_ffmpeg

from pydub import AudioSegment

# Make FFmpeg and FFprobe available to Python
static_ffmpeg.add_paths()

# Create folders
DOWNLOAD_DIR = "downloads"
CHUNK_DIR = "audio_chunks"

os.makedirs(DOWNLOAD_DIR, exist_ok=True)
os.makedirs(CHUNK_DIR, exist_ok=True)


def download_youtube_audio(url):
    """Download audio from YouTube."""

    output_path = f"{DOWNLOAD_DIR}/%(title)s.%(ext)s"

    options = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
        }],
        "quiet": True,
        "noplaylist": True,
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        file_path = ydl.prepare_filename(info)

    wav_path = os.path.splitext(file_path)[0] + ".wav"

    return wav_path


def convert_to_wav(input_path):
    """Convert audio or video into standardized WAV format."""

    audio = AudioSegment.from_file(input_path)

    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(16000)
    audio = audio.set_sample_width(2)

    output_path = f"{DOWNLOAD_DIR}/converted.wav"

    audio.export(output_path, format="wav")

    return output_path


def chunk_audio(wav_path, chunk_minutes=10):
    """Split audio into smaller chunks."""

    audio = AudioSegment.from_wav(wav_path)

    chunk_length = chunk_minutes * 60 * 1000
    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_length)):
        chunk = audio[start:start + chunk_length]

        chunk_path = f"{CHUNK_DIR}/chunk_{i}.wav"

        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    return chunks


def process_input(source):
    """Process YouTube URL or uploaded audio/video file."""

    if source.startswith("http"):
        print("Downloading YouTube audio...")

        downloaded_path = download_youtube_audio(source)
        audio_path = convert_to_wav(downloaded_path)

    else:
        print("Converting uploaded file...")

        audio_path = convert_to_wav(source)

    print("Splitting audio into chunks...")

    chunks = chunk_audio(audio_path)

    print(f"Created {len(chunks)} audio chunks.")

    return chunks
