import torch
import numpy as np
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

# Initialize CLIP model
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()

def image_to_embedding(image_data):
    """Convert image to normalized CLIP embedding."""
    if isinstance(image_data, str):  
        image = Image.open(image_data).convert("RGB")
    else:
        image = image_data  

    inputs = clip_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        features = clip_model.get_image_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().numpy()

def text_to_embedding(text):
    """Convert text to normalized CLIP embedding."""
    inputs = clip_processor(
        text=text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77
    )
    with torch.no_grad():
        features = clip_model.get_text_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().numpy()
