import os
import requests
from dotenv import load_dotenv

load_dotenv(override=True)
token = os.environ.get("HF_TOKEN")

response = requests.get(
    "https://router.huggingface.co/v1/models",
    headers={"Authorization": f"Bearer {token}"}
)
data = response.json()

for model in data.get("data", [])[:30]:
    print(model["id"])