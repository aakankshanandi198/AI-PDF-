import streamlit as st
from pypdf import PdfReader
from rag import create_vector_store, ask_pdf

st.set_page_config(page_title="AI PDF Chatbot")

st.title("📄 AI PDF Chatbot")
st.write("Upload a PDF and ask questions!")

# Create session variable
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type="pdf"
)

# Build vector database only once
if uploaded_file is not None and st.session_state.vector_db is None:

    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted

    with st.spinner("Creating embeddings..."):
        st.session_state.vector_db = create_vector_store(text)

    st.success("PDF processed successfully!")

question = st.text_input("Ask a question")

if st.button("Ask"):

    if st.session_state.vector_db is None:
        st.error("Please upload a PDF first.")

    elif question == "":
        st.error("Please enter a question.")

    else:

        with st.spinner("Searching..."):

            answer = ask_pdf(
                st.session_state.vector_db,
                question
            )

        st.success("Answer generated!")

        st.write(answer)