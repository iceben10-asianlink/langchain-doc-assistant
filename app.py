# app.py
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters  import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms.huggingface_hub import HuggingFaceHub
# replaced deprecated chain/ prompt usage with RetrievalQA + PromptTemplate
from langchain_core.prompts import PromptTemplate
from langchain_core.chains import RetrievalQA

# Load environment variables
load_dotenv()

# --- CONFIG ---
PDF_PATH = "Flutter-MiniProgram-Development-Guidelines-V2.pdf"  # replace with your own file
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_REPO = "google/flan-t5-small"

# --- LOAD PDF ---
print("📄 Loading document...")
loader = PyPDFLoader(PDF_PATH)
pages = loader.load_and_split()

print(f"✅ Loaded {len(pages)} pages from {PDF_PATH}")
print("📝 Preview of first page content:")
print("-" * 50)
print(pages[0].page_content[:500] + ("..." if len(pages[0].page_content) > 500 else ""))
print("-" * 50)

# --- SPLIT INTO CHUNKS ---
print("✂️ Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = splitter.split_documents(pages)

print(f"✅ Split into {len(docs)} chunks.")
print("📖 Sample chunk:")
print("-" * 50)
print(docs[0].page_content[:400] + ("..." if len(docs[0].page_content) > 400 else ""))
print("-" * 50)


# --- CREATE VECTOR STORE ---
print("🧠 Creating embeddings...")
print(f"Using embedding model: {MODEL_NAME}")

# Initialize embeddings
embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)
print("✅ Embedding model loaded successfully.")

# Optional: check a small sample embedding
sample_text = docs[0].page_content[:200] if docs else "No docs found"
print("\n🧩 Sample text for embedding (first 200 chars):")
print(sample_text)
sample_embedding = embeddings.embed_query(sample_text)
print(f"\n🔢 Sample embedding length: {len(sample_embedding)}")
print(f"First 5 values: {sample_embedding[:5]}")

# Create FAISS vector store
print("\n💾 Creating FAISS vector store...")
db = FAISS.from_documents(docs, embeddings)
print("✅ FAISS vector store created successfully.")

# Optional: check FAISS index info
print(f"📊 Number of documents indexed: {len(docs)}")


# --- SET UP QA CHAIN ---
print("⚙️ Initializing model...")
llm = HuggingFaceHub(repo_id=LLM_REPO, model_kwargs={"temperature": 0})

# --- Define a simple prompt that includes context ---
prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are an intelligent assistant. Use the provided context to answer the question.
If the answer cannot be found, say "I couldn’t find that in the document."

Context:
{context}

Question:
{question}
""",
)

# --- Create RetrievalQA chain (replaces deprecated helpers) ---
print("🔗 Building retrieval chain...")
retriever = db.as_retriever(search_kwargs={"k": 4})
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt},
)

print("✅ Retrieval chain ready!")

# # --- CHAT LOOP ---
# print("\n✅ Ready! Ask me anything about your document.\n(Type 'exit' to quit)\n")
# while True:
#     query = input("❓ Your question: ")
#     if query.lower() in ["exit", "quit"]:
#         break
#     answer = qa.run(query)
#     print(f"💬 Answer: {answer}\n")
