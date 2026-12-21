
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

MODEL_NAME = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b")


def extract_information(transcript):
    """Extract useful information from a transcript."""

    if not transcript or not transcript.strip():
        raise ValueError("Transcript is empty.")

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found.")

    llm = ChatGroq(
        model=MODEL_NAME,
        groq_api_key=api_key,
        temperature=0.2
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            Analyze the following video or meeting transcript.

            Extract:
            1. Key Points
            2. Important Takeaways
            3. Important Questions Discussed, if any.

            Use clear headings and bullet points.
            Do not invent information.
            """
        ),
        ("human", "{transcript}")
    ])

    chain = prompt | llm | StrOutputParser()

    return chain.invoke({"transcript": transcript})
