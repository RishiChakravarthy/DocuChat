import os

import chromadb
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader

load_dotenv()

st.title("DocuChat: ask your PDF")

pdf = st.file_uploader("Upload a PDF", type="pdf")

if pdf:
    # 1. Read the PDF and cut each page into small pieces
    chunks, pages = [], []
    for number, page in enumerate(PdfReader(pdf).pages, start=1):
        text = page.extract_text() or ""
        for start in range(0, len(text), 800):
            piece = text[start:start + 1000]  # 200 characters overlap
            if piece.strip():
                chunks.append(piece)
                pages.append(number)

    if not chunks:
        st.error("No text found. This PDF may be a scanned image.")
        st.stop()

    # 2. Store the pieces in ChromaDB (a new collection for each file)
    db = chromadb.Client()
    collection = db.get_or_create_collection("pdf_" + pdf.file_id.replace("-", ""))
    if collection.count() == 0:
        collection.add(
            documents=chunks,
            metadatas=[{"page": p} for p in pages],
            ids=[str(i) for i in range(len(chunks))],
        )

    question = st.text_input("Ask a question about the PDF")

    if question:
        # 3. Find the closest pieces
        result = collection.query(
            query_texts=[question], n_results=min(4, len(chunks))
        )
        context = "\n\n".join(result["documents"][0])
        used_pages = sorted({m["page"] for m in result["metadatas"][0]})

        # 4. Ask the AI to answer only from those pieces
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        reply = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": "Answer only from the context. "
                    "If the answer is not there, say 'I don't know'.",
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
        )
        st.write(reply.choices[0].message.content)
        st.caption(f"Searched pages: {', '.join(map(str, used_pages))}")