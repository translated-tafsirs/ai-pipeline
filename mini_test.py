
import litellm
import os

litellm.drop_params = True

response = litellm.completion(
    model="gemini/gemini-3.5-flash-lite",
    messages=[
        {
            "role": "user",
            "content": "Translate this Arabic sentence into English: السلام عليكم"
        }
    ],
)

print(response.choices[0].message.content)
