from langchain.schema.messages import HumanMessage
from langchain_openai import ChatOpenAI
from src.pdf_processing import process_pdf
from src.vectorstore import create_vectorstore
from src.embeddings import text_to_embedding

# Load PDF and prepare vector store at startup
all_docs, all_embeddings, image_data_store = process_pdf("data/testdoc.pdf")
vector_store = create_vectorstore(all_docs, all_embeddings)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.9)

def retrieve_multimodal(query, k=5):
    query_embedding = text_to_embedding(query)
    return vector_store.similarity_search_by_vector(embedding=query_embedding, k=k)

def create_multimodal_message(query, retrieved_docs):
    content = [{"type": "text", "text": f"Question: {query}\n\nContext:\n"}]

    text_docs = [doc for doc in retrieved_docs if doc.metadata.get("type") == "text"]
    image_docs = [doc for doc in retrieved_docs if doc.metadata.get("type") == "image"]

    if text_docs:
        text_context = "\n\n".join([f"[Page {doc.metadata['page']}]: {doc.page_content}" for doc in text_docs])
        content.append({"type": "text", "text": f"Text excerpts:\n{text_context}\n"})

    for doc in image_docs:
        image_id = doc.metadata.get("image_id")
        if image_id and image_id in image_data_store:
            content.append({"type": "text", "text": f"\n[Image from page {doc.metadata['page']}]:\n"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data_store[image_id]}"}})

    content.append({"type": "text", "text": "\n\nPlease answer based on the provided text and images."})
    return HumanMessage(content=content)

def multimodal_pdf_rag_pipeline(query):
    context_docs = retrieve_multimodal(query, k=5)
    message = create_multimodal_message(query, context_docs)
    response = llm.invoke([message])

    print(f"\nRetrieved {len(context_docs)} documents:")
    for doc in context_docs:
        doc_type = doc.metadata.get("type", "unknown")
        page = doc.metadata.get("page", "?")
        if doc_type == "text":
            preview = doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content
            print(f"  - Text from page {page}: {preview}")
        else:
            print(f"  - Image from page {page}")
    print("\n")

    return response.content
