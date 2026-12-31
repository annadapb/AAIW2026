import os
from google import genai

client = genai.Client(
    api_key="AIzaSyDfaqnpi2zf3pcEejv6I0dpsq4rk4-N_JM",
)

generation_config = {
    'max_output_tokens': 65536,
    'thinking_level': 'high',
}

interaction = client.interactions.create(
    model='models/gemini-4-hydrogen',
    input="""What is LLM and how does it work?""",
    generation_config=generation_config,
)

print(interaction)

