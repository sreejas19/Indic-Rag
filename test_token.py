import os
from dotenv import load_dotenv

load_dotenv()
token = os.environ.get("HF_TOKEN")

if token:
    print(f"Token found. Starts with: {token[:6]}... Length: {len(token)}")
else:
    print("No token found — .env not loading correctly.")