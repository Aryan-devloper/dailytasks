import json
from functools import lru_cache
from pathlib import Path

import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


INDEX_PATH = Path("models/cybersecurity_knowledge.index")
CHUNKS_PATH = Path("models/cybersecurity_chunks.json")


@lru_cache(maxsize=1)
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def load_text_generator():
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


def load_documents():
    documents = []

    for file_path in Path("knowledge_base").glob("*.txt"):
        documents.append({
            "source": file_path.name,
            "text": file_path.read_text(encoding="utf-8")
        })

    for file_path in Path("knowledge_base").glob("*.pdf"):
        pdf = PdfReader(str(file_path))

        for page_number, page in enumerate(pdf.pages, start=1):
            documents.append({
                "source": file_path.name + " page " + str(page_number),
                "text": page.extract_text() or ""
            })

    if not documents:
        raise FileNotFoundError("Add a .txt or .pdf document to the knowledge_base folder.")

    return documents


def split_into_chunks(documents):
    chunks = []

    for document in documents:
        text = document["text"]

        for start in range(0, len(text), 400):
            chunk_text = text[start:start + 500].strip()

            if chunk_text:
                chunks.append({
                    "source": document["source"],
                    "text": chunk_text
                })

    if not chunks:
        raise ValueError("The knowledge-base files do not contain readable text.")

    return chunks


def build_knowledge_base():
    documents = load_documents()
    chunks = split_into_chunks(documents)
    chunk_texts = [chunk["text"] for chunk in chunks]

    embeddings = load_embedding_model().encode(
        chunk_texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_PATH))

    with CHUNKS_PATH.open("w", encoding="utf-8") as chunks_file:
        json.dump(chunks, chunks_file, indent=2)

    return len(chunks)


def retrieve_documents(question, top_k=3):
    index = faiss.read_index(str(INDEX_PATH))

    with CHUNKS_PATH.open("r", encoding="utf-8") as chunks_file:
        chunks = json.load(chunks_file)

    question_embedding = load_embedding_model().encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores, positions = index.search(question_embedding, top_k)
    retrieved_documents = []

    for i in range(len(positions[0])):
        chunk = chunks[positions[0][i]]
        retrieved_documents.append({
            "source": chunk["source"],
            "text": chunk["text"],
            "score": float(scores[0][i])
        })

    return retrieved_documents


def answer_question(question):
    retrieved_documents = retrieve_documents(question)
    context = "\n\n".join(
        "Source: " + document["source"] + "\n" + document["text"]
        for document in retrieved_documents
    )

    prompt = (
        "Answer the question using only the context. "
        "If the context does not contain the answer, say that the knowledge base does not provide it. "
        "Mention the source file when useful.\n\n"
        "Context:\n" + context +
        "\n\nQuestion: " + question +
        "\nAnswer:"
    )

    tokenizer, model = load_text_generator()
    model_input = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )
    answer_ids = model.generate(
        **model_input,
        max_new_tokens=160,
        do_sample=False
    )
    answer = tokenizer.decode(answer_ids[0], skip_special_tokens=True)

    return answer, retrieved_documents
