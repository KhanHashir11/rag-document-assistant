import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


def answer_question(question, vector_store):

    # Retrieve relevant document chunks
    relevant_docs = vector_store.similarity_search(
        question,
        k=4
    )

    if not relevant_docs:
        return "No relevant information found.", []

    # Prepare document context
    context = ""

    for doc in relevant_docs:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", 0) + 1

        context += (
            f"\nSource: {source}, Page: {page}\n"
            f"{doc.page_content}\n"
        )

    # Connect to Groq
    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0
    )

    # Give instructions to the AI
    prompt = f"""
    You are a helpful document assistant.

    Answer the question using ONLY the provided context.

    If the answer is not available in the context,
    clearly say that the uploaded documents do not
    contain enough information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = llm.invoke(prompt)

    # Collect source information
    sources = []

    for doc in relevant_docs:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", 0) + 1

        item = f"{source} - Page {page}"

        if item not in sources:
            sources.append(item)

    return response.content, sources