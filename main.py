from src.utils import load_env
from src.rag_pipeline import multimodal_pdf_rag_pipeline

if __name__ == "__main__":
    load_env()

    queries = [
        "What is the main topic of this document?",
        "How do the images relate to the text?"
    ]

    for query in queries:
        response = multimodal_pdf_rag_pipeline(query)
        print(response)
