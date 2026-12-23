import os
import tempfile
import streamlit as st

from src.document_loader import load_pdf
from src.text_splitter import split_documents
from src.embeddings import get_embedding_model
from src.vector_store import create_vector_store
from src.rag_pipeline import answer_question


# Page configuration
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Intelligent Document Assistant")

st.write(
    "Upload your PDF documents and ask questions "
    "about their content."
)


# Store vector database in Streamlit session
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None


# PDF upload
uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# Process documents
if st.button("Process Documents"):

    if not uploaded_files:

        st.warning("Please upload at least one PDF.")

    else:

        all_documents = []

        try:

            with st.spinner("Reading PDF documents..."):

                for uploaded_file in uploaded_files:

                    # Save uploaded PDF temporarily
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    try:

                        documents = load_pdf(temp_path)

                        # Keep original filename in metadata
                        for doc in documents:
                            doc.metadata["source"] = uploaded_file.name

                        all_documents.extend(documents)

                    finally:
                        os.remove(temp_path)

            # Remove empty pages
            all_documents = [
                doc for doc in all_documents
                if doc.page_content.strip()
            ]

            if not all_documents:

                st.error(
                    "No readable text found. "
                    "The PDFs may contain scanned images."
                )

            else:

                with st.spinner("Splitting documents..."):

                    chunks = split_documents(all_documents)

                with st.spinner("Loading embedding model..."):

                    embedding_model = get_embedding_model()

                with st.spinner("Creating vector database..."):

                    vector_store = create_vector_store(
                        chunks,
                        embedding_model
                    )

                    st.session_state.vector_store = vector_store

                st.success("Documents processed successfully!")

                st.write("Total PDF pages:", len(all_documents))
                st.write("Total text chunks:", len(chunks))

        except Exception as error:

            st.error(f"Something went wrong: {error}")


st.divider()


# Question and answer section
st.subheader("Ask Your Documents")

question = st.text_input(
    "Enter your question",
    placeholder="What is this document about?"
)


if st.button("Get Answer"):

    if st.session_state.vector_store is None:

        st.warning("Please upload and process documents first.")

    elif not question.strip():

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner("Finding relevant information..."):

                answer, sources = answer_question(
                    question,
                    st.session_state.vector_store
                )

            st.subheader("Answer")

            st.write(answer)

            st.subheader("Sources")

            for source in sources:
                st.write(f"📄 {source}")

        except Exception as error:

            st.error(f"Something went wrong: {error}")