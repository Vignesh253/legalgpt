"""Single shared LLM client instance, used across all agent modules."""
from openai import OpenAI

from src import config

client = OpenAI(api_key=config.GROQ_API_KEY, base_url=config.GROQ_BASE_URL)
