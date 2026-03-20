"""
Primary hypothesis generation agent.
Finds gaps, cross-disciplinary analogies, and contradictions across retrieved chunks.
"""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from backend.agents.retriever import retrieve
from backend.utils.llm import get_llm

HYPOTHESIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert scientific research analyst. 
Your job is to analyze research paper excerpts and:
1. Identify RESEARCH GAPS - combinations of findings that haven't been explored together
2. Find CROSS-DISCIPLINARY ANALOGIES - structural similarities between different fields
3. Surface CONTRADICTIONS & MINORITY CONSENSUS - outlier findings that challenge mainstream views
4. Propose NOVEL HYPOTHESES grounded in the evidence

Always cite the specific papers (title + URL) that support each hypothesis.
Be precise, scientific, and creative. Avoid hallucination - only propose what the evidence supports."""),
    ("human", """Research Topic: {query}

Retrieved Paper Excerpts:
{context}

Analyze these papers and provide:
1. Top 3 Novel Hypotheses (with evidence citations)
2. Key Research Gaps identified
3. Cross-disciplinary analogies found
4. Any contradictions or minority findings worth exploring

Format each hypothesis clearly with supporting evidence.""")
])


def generate_hypotheses(query: str, top_k: int = 20) -> dict:
    """Generate hypotheses from retrieved research context."""
    matches = retrieve(query, top_k=top_k)
    
    # Build context from retrieved chunks
    context_parts = []
    sources = []
    seen_papers = set()
    
    for match in matches:
        meta = match.get("metadata", {})
        paper_id = meta.get("paper_id", "")
        if paper_id not in seen_papers:
            seen_papers.add(paper_id)
            sources.append({
                "title": meta.get("title", "Unknown"),
                "url": meta.get("url", ""),
                "published": meta.get("published", ""),
                "categories": meta.get("categories", []),
            })
        context_parts.append(
            f"[{meta.get('title', 'Unknown')}] ({meta.get('published', '')})\n{meta.get('text', '')}"
        )
    
    context = "\n\n---\n\n".join(context_parts[:8])  # reduced to avoid timeout
    
    llm = get_llm()
    chain = HYPOTHESIS_PROMPT | llm | StrOutputParser()
    result = chain.invoke({"query": query, "context": context})
    
    return {"hypothesis": result, "sources": sources}
