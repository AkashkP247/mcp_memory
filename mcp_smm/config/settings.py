from dotenv import load_dotenv
import os

load_dotenv()  

OPENAI_API_KEY = os.getenv("OPEN_API_KEY")

IG_ACCESS_TOKEN = os.getenv("IG_ACCESS_TOKEN")
