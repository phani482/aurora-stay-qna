
import re
import os
from langchain_openai import ChatOpenAI


def retrieve(query: str, k: int = 5, vectorstore=None) -> list[str]:
    """Search the FAISS vector store and return the top-k relevant chunks.

    Default k=5 provides enough coverage so that table header rows are
    retrieved alongside their data rows, preventing context-free answers.
    """
    results = vectorstore.similarity_search(query, k=k)

    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]


def generate(query: str, retrieved_chunks: list[str], model) -> str:
    """Build a prompt from the query and retrieved chunks and invoke the LLM."""

    rules = """
    1. Use only information explicitly stated in the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or details not present in the retrieved information.
    3. Include every relevant condition, exception, fee, deadline, and limitation needed to answer completely.
    4. Policies can differ by property or rate plan; mention which property or rate plan a rule applies to when the information says so.
    5. Answer the specific question asked and leave out unrelated information.
    6. Keep the answer concise, clear, and easy for hotel staff to relay to a guest.
    7. Never invent amounts, times, or rules. If part of the answer is supported but a needed value is missing, answer the supported part and clearly state which detail is not available in the policy documents.
    8. Only if the retrieved information contains nothing relevant to the question, reply: "The available policy documents do not contain enough information to answer this question."
    9. If the retrieved information conflicts, state the conflict clearly.
    """

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)


def rag(
    query: str,
    k: int = 5,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    """Run the full RAG pipeline: retrieve relevant chunks, then generate an answer."""
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)
    answer = generate(query=query, retrieved_chunks=retrieved_chunks, model=model)

    return answer.content, retrieved_chunks
