from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

def generate_answer(question, context):

    system = (
        "Answer the question using only the context. "
        "Mention the page number. "
        "If the answer is not in the context, "
        "say 'Not found in the document.'"
    )

    user = f"Context:\n{context}\n\nQuestion: {question}"

    response = llm.invoke([
        ("system", system),
        ("human", user)
    ])

    return response.content.strip()


if __name__ == "__main__":

    context = """
    Page 2:
    Object-Oriented Programming (OOP) organizes code
    using classes and objects. A class is a blueprint,
    while an object is an instance of a class.
    """

    question = input("Enter your question: ")

    answer = generate_answer(question, context)

    print("\n===== FINAL ANSWER =====")
    print(answer)