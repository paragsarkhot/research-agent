"""
Future Work agent: extracts "future work" mentions from papers
and evaluates if they form viable hypotheses.
"""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from backend.agents.retriever import retrieve
from backend.utils.llm import get_llm

FUTURE_WORK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a research strategist specializing in identifying high-value research opportunities.
Analyze the provided paper excerpts and:
1. Extract explicit "future work" suggestions mentioned by authors
2. Evaluate each suggestion's feasibility and potential impact
3. Cross-reference with other papers to see if any future work has already been done
4. Only present suggestions that are still unexplored and scientifically promising

Be selective - only surface future work ideas that genuinely make sense to pursue."""),
    ("human", """Research Topic: {query}

Paper Excerpts:
{context}

Extract and evaluate future work suggestions. For each viable suggestion:
- State the original suggestion and which paper proposed it
- Assess if it's still unexplored (based on the other papers)
- Rate its potential impact: HIGH / MEDIUM / LOW
- Explain why it's worth pursuing

Only include suggestions that are genuinely promising.""")
])


def extract_future_work(query: str) -> dict:
    """Extract and evaluate future work suggestions from retrieved papers."""
    matches = retrieve(query + " future work limitations", top_k=20)
    
    context_parts = []
    sources = []
    seen = set()
    
    for match in matches:
        meta = match.get("metadata", {})
        pid = meta.get("paper_id", "")
        if pid not in seen:
            seen.add(pid)
            sources.append({"title": meta.get("title"), "url": meta.get("url")})
        context_parts.append(f"[{meta.get('title')}]\n{meta.get('text', '')}")
    
    context = "\n\n---\n\n".join(context_parts[:15])
    
    llm = get_llm()
    chain = FUTURE_WORK_PROMPT | llm | StrOutputParser()
    result = chain.invoke({"query": query, "context": context})
    
    return {"future_work": result, "sources": sources}
