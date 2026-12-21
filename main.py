from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize
from core.extractor import extract_information
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()


def separate_title_summary(result):
    """Separate title and summary from the LLM response."""

    title = "Video Summary"
    summary = result.strip()

    if "TITLE:" in result and "SUMMARY:" in result:
        title_part, summary_part = result.split("SUMMARY:", 1)

        title = title_part.replace("TITLE:", "").strip()
        summary = summary_part.strip()

    return title, summary


def run_pipeline(source: str, language: str = "english") -> dict:
    """Run the complete video processing pipeline."""

    print("Starting AI Video Assistant...")

    # Step 1: Audio processing
    chunks = process_input(source)

    # Step 2: Transcription
    transcript = transcribe_all(chunks, language)

    if not transcript:
        raise ValueError("No transcript was generated.")

    # Step 3: Generate title and summary
    summary_result = summarize(transcript)
    title, summary = separate_title_summary(summary_result)

    # Step 4: Extract useful information
    insights = extract_information(transcript)

    # Step 5: Build RAG system
    rag_chain = build_rag_chain(transcript)

    print("Pipeline completed successfully.")

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "insights": insights,
        "rag_chain": rag_chain
    }


if __name__ == "__main__":

    source = input("Enter YouTube URL or local file path: ").strip()

    language = input(
        "Language (english/hindi/hinglish): "
    ).strip().lower() or "english"

    result = run_pipeline(source, language)

    print("\n" + "=" * 60)
    print("TITLE:", result["title"])
    print("\nSUMMARY:\n", result["summary"])
    print("\nKEY INSIGHTS:\n", result["insights"])
    print("=" * 60)

    # Chat with transcript
    print("\nChat with your video (type 'exit' to quit)\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break

        if not question:
            continue

        answer = ask_question(result["rag_chain"], question)
        print("\nAssistant:", answer, "\n")