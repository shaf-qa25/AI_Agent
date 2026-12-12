
from llm import GroqLLM


llm = GroqLLM()

context = """
Eligible employees receive 18 paid leave days per calendar year.
Source: AICompany_Employee_Policy.pdf, Page 3.
"""

question = "How many paid annual leave days do eligible employees receive?"

answer = llm.generate_response(question, context)

print("\nAI Answer:\n")
print(answer)
