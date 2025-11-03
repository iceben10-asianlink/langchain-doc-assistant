
# 🧠 LangChain Doc Assistant

A simple **Retrieval-Augmented Generation (RAG)** project built with **LangChain**, **Hugging Face**, and **FAISS**.

This app loads a local PDF, converts it into searchable embeddings, and lets you **ask questions** in natural language — the model answers based on the document content.

---

## 🚀 Features

- 📄 Load and parse PDFs  
- ✂️ Split text into chunks  
- 🧠 Generate embeddings with **Hugging Face**  
- 💾 Store vectors using **FAISS**  
- 🔎 Retrieve context-relevant chunks  
- 🤖 Answer questions using a **LLM** (Flan-T5)  
- 🧩 Uses modern `create_retrieval_chain()` instead of deprecated `RetrievalQA`

---

## ⚙️ Setup

### 1️⃣ Create Virtual Environment

```bash
python -m venv venv
```

### 2️⃣ Activate
Windows (PowerShell):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
venv\Scripts\activate
```

macOS/Linux:
```
source venv/bin/activate
```

### 3️⃣ Install Dependencies

```bash
pip install langchain langchain-community langchain-core langgraph langchain-text-splitters faiss-cpu pypdf sentence-transformers huggingface_hub
```

### 4️⃣ Add Your PDF
Place your PDF file (e.g. sample.pdf) in the project root.

---

## ▶️ Run the App

```bash
python app.py
```

Then start asking questions like:

```
❓ What does this document say about pricing?
❓ Summarize the main findings.
```

---

## 🧩 Tech Stack

|     Component    |                      Library                     |
|:----------------:|:------------------------------------------------:|
| Document Loading | langchain_community.document_loaders.PyPDFLoader |
| Text Splitting   | RecursiveCharacterTextSplitter                   |
| Embeddings       | HuggingFaceEmbeddings                            |
| Vector Store     | FAISS                                            |
| Model            | HuggingFaceHub (Flan-T5)                         |
| Chain            | create_retrieval_chain                           |

---

## 🧪 Debug Mode

This version includes detailed print logs for:

- PDF loading and splitting
- Embedding preview
- FAISS vector creation
- Retrieval and LLM answers
- Context documents shown in results

---

## 🧾 Notes

- This project uses the modern LangChain 1.x structure (no deprecated RetrievalQA).
- The LLM (google/flan-t5-base) runs on Hugging Face Hub — make sure you have an API key if needed.
- If you want to use a local model instead, replace:
```py
llm = HuggingFaceHub(...)
```
with a local model loader.

---

## 📚 References

- LangChain Docs – Retrieval
- FAISS Vector Store
- Hugging Face Sentence Transformers

---

## 🧑‍💻 Author
Built by Ice Benitez with 💡 curiosity and 🔧 LangChain.
