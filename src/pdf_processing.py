import fitz
import io
import base64
from PIL import Image
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from src.embeddings import text_to_embedding, image_to_embedding

def process_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    all_docs, all_embeddings, image_data_store = [], [], {}
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            temp_doc = Document(page_content=text, metadata={"page": i, "type": "text"})
            text_chunks = splitter.split_documents([temp_doc])
            for chunk in text_chunks:
                embedding = text_to_embedding(chunk.page_content)
                all_docs.append(chunk)
                all_embeddings.append(embedding)

        for img_index, img in enumerate(page.get_images(full=True)):
            try:
                xref = img[0]
                base_image = doc.extract_image(xref)
                pil_image = Image.open(io.BytesIO(base_image["image"])).convert("RGB")
                image_id = f"page_{i}_img_{img_index}"

                buffered = io.BytesIO()
                pil_image.save(buffered, format="PNG")
                image_base64 = base64.b64encode(buffered.getvalue()).decode()
                image_data_store[image_id] = image_base64

                embedding = image_to_embedding(pil_image)
                all_embeddings.append(embedding)
                image_doc = Document(
                    page_content=f"[Image: {image_id}]",
                    metadata={"page": i, "type": "image", "image_id": image_id}
                )
                all_docs.append(image_doc)
            except Exception as e:
                print(f"Error processing image on page {img_index} on page {i}: {e}")

    doc.close()
    return all_docs, all_embeddings, image_data_store
