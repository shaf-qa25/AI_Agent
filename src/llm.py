# groq connection



import os

from groq import Groq
from dotenv import load_dotenv


load_dotenv()


class GroqLLM:

    def __init__(self, model="openai/gpt-oss-120b"):

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env file.")

        self.client = Groq(api_key=api_key)
        self.model = model

    def generate_response(self, question, context):

        prompt = f"""
        You are an AI assistant for company employees.

        Answer the user's question using ONLY the provided context.

        Rules:
        1. Do not make up information.
        2. If the answer is not present in the context, clearly say that the information is not available in the provided documents.
        3. Keep the answer clear and concise.
        4. Mention the source page when available.
        5. Preserve the exact meaning and qualifications
        used in the context. Do not turn recommendations
        into mandatory requirements. Words such as
        "preferably", "may", "normally", and "must"
        must retain their original meaning.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content
