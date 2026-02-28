from dotenv import load_dotenv
import os
from yapper import Yapper, GroqEnhancer

load_dotenv()

key = os.getenv("groq_key")
if key:
    yapper = Yapper(enhancer=GroqEnhancer(api_key=key))
else:
    yapper = Yapper()  # plain mode fallback

print("Type text and press Enter (type 'exit' to quit)")
while True:
    text = input("Input: ").strip()
    if text.lower() == "exit":
        break
    if text:
        yapper.yap(text)
