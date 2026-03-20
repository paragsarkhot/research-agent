"""
Predictive Sandbox agent: user tweaks variables from a paper,
agent predicts outcomes based on the broader knowledge in the vector DB.
"""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from backend.agents.retriever import retrieve
from backend.utils.llm import get_llm

SANDBOX_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a scientific simulation expert. 
Given a research paper's original findings and a user-modified variable, 
predict the likely outcome based on related research in the knowledge base.

Ground your predictions in the retrieved evidence. Be specific about:
- What would likely change and why
- What the evidence from related papers suggests
- Confidence level of your prediction (High/Medium/Low)
- What experiments could validate this prediction"""),
    ("human", """Original Paper Context:
{paper_context}

User Modified Variable:
{modification}

Related Research Evidence:
{related_context}

Based on the related research, predict the outcome of this modification.
Provide a structured prediction with evidence citations.""")
])


def predict_sandbox(paper_context: str, modification: str) -> str:
    """Predict outcomes when user tweaks paper variables."""
    search_query = f"{paper_context} {modification}"
    matches = retrieve(search_query, top_k=15)
    
    related_parts = []
    for match in matches:
        meta = match.get("metadata", {})
        related_parts.append(
            f"[{meta.get('title', 'Unknown')}]\n{meta.get('text', '')}"
        )
    
    related_context = "\n\n---\n\n".join(related_parts[:10])
    
    llm = get_llm()
    chain = SANDBOX_PROMPT | llm | StrOutputParser()
    return chain.invoke({
        "paper_context": paper_context,
        "modification": modification,
        "related_context": related_context,
    })
