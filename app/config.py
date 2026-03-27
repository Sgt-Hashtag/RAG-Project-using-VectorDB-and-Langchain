import os
from dotenv import load_dotenv

def load_config():
    return load_dotenv()

def get_groq_api():
    return os.getenv('GROQ_API_KEY')
