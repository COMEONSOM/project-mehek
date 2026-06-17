from services.ai.llm import get_default_client

llm = get_default_client()

response = llm.chat(
    [
        {
            "role": "user",
            "content": "Say hello to Somu in one sentence."
        }
    ]
)

print(response)