
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from core.vector_store import (
    build_vector_store,
    load_vector_store,
    get_retriever
)

load_dotenv()

MODEL_NAME = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b")


def get_llm():
    """Connect to Groq."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")

    return ChatGroq(
        model=MODEL_NAME,
        groq_api_key=api_key,
        temperature=0.2
    )


def format_docs(docs):
    """Combine retrieved document chunks into text."""

    return "\n\n".join(doc.page_content for doc in docs)


def create_rag_chain(vector_store):
    """Create the question-answering chain."""

    retriever = get_retriever(vector_store, k=4)
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an AI video assistant.

            Answer the user's question using ONLY the
            provided transcript context.

            If the answer is not available in the context,
            clearly say that you could not find the information
            in the video transcript.

            Keep answers clear, accurate and concise.

            Context:
            {context}
            """
        ),
        ("human", "{question}")
    ])

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def build_rag_chain(transcript):
    """Create a vector store and RAG chain."""

    vector_store = build_vector_store(transcript)

    return create_rag_chain(vector_store)


def load_rag_chain():
    """Load an existing vector store and create RAG chain."""

    vector_store = load_vector_store()

    return create_rag_chain(vector_store)


def ask_question(rag_chain, question):
    """Ask a question about the video."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    return rag_chain.invoke(question)
