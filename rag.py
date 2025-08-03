from uuid import uuid4
from dotenv import load_dotenv
from pathlib import Path
import shutil

from langchain.chains import RetrievalQAWithSourcesChain
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()

# Configuration
CHUNK_SIZE = 400
EMBEDDING_MODEL = "Alibaba-NLP/gte-base-en-v1.5"
VECTORDIR = Path(__file__).parent / "resources" / "vectorstore"
COLLECTION_NAME = "hardware_products"

llm = None
vector_store = None

def initialize_components():
    global llm, vector_store

    if llm is None:
        llm = ChatGroq(
            model="llama3-70b-8192",
            temperature=0.7,
            max_tokens=512,
        )

    if vector_store is None:
        embedding_function = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"trust_remote_code": True}
        )

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embedding_function,
            persist_directory=str(VECTORDIR)
        )

def process_urls(urls):
    print("Resetting vector store...")
    if VECTORDIR.exists() and VECTORDIR.is_dir():
        shutil.rmtree(VECTORDIR)

    yield "Initializing components..."
    initialize_components()

    yield "Loading data from URLs..."
    loader = UnstructuredURLLoader(urls=urls)
    data = loader.load()

    for i, doc in enumerate(data):
        print(f"\n--- Document {i + 1} Preview ---")
        print(doc.page_content[:1000])

    yield "Splitting text into chunks..."
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " "],
        chunk_size=CHUNK_SIZE,
        chunk_overlap=50,
    )
    docs = text_splitter.split_documents(data)
    print(f"Total chunks created: {len(docs)}")

    if not docs:
        print("❌ No chunks created. Exiting.")
        return

    yield  "Adding documents to vector store..."
    uuids = [str(uuid4()) for _ in range(len(docs))]
    vector_store.add_documents(docs, ids=uuids)
    print("Documents added successfully.")

def generate_answer(query):
    retriever = vector_store.as_retriever()
    chain = RetrievalQAWithSourcesChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    result = chain.invoke({"question": query})
    answer = result.get("answer", "No answer found.")
    sources = result.get("sources", "No sources found.")
    return answer, sources

if __name__ == "__main__":
    # ✅ Use a clean, accessible test URL (Wikipedia or any simple page)
    urls = ["https://en.wikipedia.org/wiki/Plywood"]

    process_urls(urls)

    query = "What is plywood and what are its types?"
    answer, sources = generate_answer(query)

    print(f"\nAnswer:\n{answer}")
    print(f"\nSources:\n{sources}")
