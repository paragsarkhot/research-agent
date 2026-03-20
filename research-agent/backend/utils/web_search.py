"""
Web search fallback using DuckDuckGo (free, no API key needed).
Used when user chooses web mode instead of vector DB mode.
"""
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from backend.utils.llm import get_llm

_search = DuckDuckGoSearchRun()

WEB_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a research analyst. Using the web search results provided,
identify research gaps, novel hypotheses, and cross-disciplinary opportunities.
Always cite your sources."""),
    ("human", "Research Topic: {query}\n\nWeb Search Results:\n{results}\n\nProvide research insights and hypotheses.")
])


def web_research(query: str) -> str:
    """Run web search and generate research insights."""
    results = _search.run(query)
    llm = get_llm()
    chain = WEB_PROMPT | llm | StrOutputParser()
    return chain.invoke({"query": query, "results": results})
