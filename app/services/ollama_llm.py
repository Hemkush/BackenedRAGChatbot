import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

def ask_text(prompt: str) -> str:
    payload = {
        "model": "mistral",
        "prompt": prompt,
        "stream": False
    }
    res = requests.post(OLLAMA_URL, json=payload)
    return res.json()["response"]

def ask_image(prompt: str, base64_image: str) -> str:
    print(f"Prompt: {prompt[:100]}...")  # Print first 100
    payload = {
        "model": "llava",
        "prompt": prompt,
        "images": [base64_image],
        "stream": False
    }
    res = requests.post(OLLAMA_URL, json=payload)
    return res.json()["response"]

