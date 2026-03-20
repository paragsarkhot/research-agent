import arxiv
import json
from pathlib import Path

def fetch_papers(query: str, max_results: int = 100) -> list[dict]:
    """Fetch papers from ArXiv and extract TAC (Title, Abstract, Conclusion)."""
    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
    
    papers = []
    for result in client.results(search):
        papers.append({
            "id": result.entry_id,
            "title": result.title,
            "abstract": result.summary,
            "authors": [a.name for a in result.authors],
            "published": str(result.published),
            "categories": result.categories,
            "url": result.pdf_url,
        })
    return papers

if __name__ == "__main__":
    papers = fetch_papers("machine learning cancer detection", max_results=10)
    print(json.dumps(papers[:2], indent=2))
