from PIL import Image
import base64, io
from pdf2image import convert_from_bytes

def is_image(filename: str) -> bool:
    return filename.endswith((".jpg", ".jpeg", ".png", ".webp"))

def is_pdf(filename: str) -> bool:
    return filename.endswith(".pdf")

# def pdf_to_images(pdf_bytes: bytes):
#     return convert_from_bytes(pdf_bytes)

def encode_image_to_base64(image_data) -> str:
    if isinstance(image_data, bytes):
        return base64.b64encode(image_data).decode("utf-8")
    elif isinstance(image_data, Image.Image):
        buf = io.BytesIO()
        image_data.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    else:
        raise ValueError("Invalid image data type. Must be bytes or PIL Image.")
