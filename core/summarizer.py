
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Get Groq chat model from .env
MODEL_NAME = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b")


def get_llm():
    """Connect to Groq chat model."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")

    return ChatGroq(
        model=MODEL_NAME,
        groq_api_key=api_key,
        temperature=0.3
    )



def summarize(transcript):
    """Generate meeting title and summary."""

    if not transcript or not transcript.strip():
        raise ValueError("Transcript is empty.")

    llm = get_llm()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(transcript)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Summarize this transcript section. "
            "Keep all important information."
        ),
        ("human", "{text}")
    ])

    chain = prompt | llm | StrOutputParser()

    summaries = []

    for chunk in chunks:
        result = chain.invoke({"text": chunk})
        summaries.append(result)

    combined_text = "\n\n".join(summaries)

    final_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert meeting assistant. "
            "Based on the provided content:\n"
            "1. Generate a short, professional meeting title "
            "(maximum 8 words).\n"
            "2. Generate a clear summary using bullet points.\n"
            "Avoid repetition and preserve important details.\n\n"
            "Use this format:\n"
            "TITLE: [Meeting title]\n\n"
            "SUMMARY:\n[Meeting summary]"
        ),
        ("human", "{text}")
    ])

    final_chain = final_prompt | llm | StrOutputParser()

    return final_chain.invoke({"text": combined_text})
