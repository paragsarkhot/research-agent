"""
Critic agent: stress-tests hypotheses from the primary agent.
Simulates peer review to filter hallucinations and weak reasoning.
"""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from backend.utils.llm import get_llm

CRITIC_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a rigorous scientific peer reviewer with expertise across multiple disciplines.
Your role is to critically evaluate research hypotheses by:
1. Checking logical consistency and scientific validity
2. Identifying potential confounding factors or alternative explanations
3. Flagging any unsupported claims or leaps in reasoning
4. Suggesting what additional evidence would strengthen or refute each hypothesis
5. Rating each hypothesis: STRONG / MODERATE / WEAK with justification

Be constructive but ruthlessly honest. Your goal is to improve the quality of scientific reasoning."""),
    ("human", """Original Query: {query}

Proposed Hypotheses:
{hypotheses}

Source Papers Used:
{sources}

Please provide a critical peer review of these hypotheses. For each:
- Assess scientific validity
- Identify weaknesses or gaps in reasoning  
- Suggest improvements or additional experiments needed
- Give a STRONG / MODERATE / WEAK rating

Then provide a REFINED version of the best hypothesis after incorporating your critique.""")
])


def critique_hypotheses(query: str, hypotheses: str, sources: list) -> str:
    """Critique and refine hypotheses from the primary agent."""
    sources_text = "\n".join(
        f"- {s['title']} ({s['published']}) - {s['url']}" for s in sources
    )
    
    llm = get_llm()
    chain = CRITIC_PROMPT | llm | StrOutputParser()
    # Trim hypotheses to avoid large payloads
    return chain.invoke({
        "query": query,
        "hypotheses": hypotheses[:3000],
        "sources": sources_text,
    })
