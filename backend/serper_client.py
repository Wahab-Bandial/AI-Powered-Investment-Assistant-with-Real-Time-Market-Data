# backend/serper_client.py
import os
import httpx
from dotenv import load_dotenv

load_dotenv()
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

async def serper_search(query: str, max_results: int = 6) -> str:
    if not SERPER_API_KEY:
        return "ERROR: SERPER_API_KEY not configured."

    url = "https://google.serper.dev/search"
    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    payload = {"q": query}

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            # Try POST first
            r = await client.post(url, json=payload, headers=headers)
            if r.is_error:
                # Fallback GET
                r = await client.get(url, params={"q": query}, headers=headers)
            try:
                data = r.json()
            except Exception:
                data = {"raw_text": r.text}
    except Exception as e:
        return f"ERROR: Serper request failed for query '{query}': {e}"

    pieces = []

    if isinstance(data, dict):
        # Handle quick answer if exists
        if "answer" in data and data["answer"]:
            pieces.append(f"QUICK_ANSWER: {data['answer']}")

        # Main organic results
        results = data.get("organic", data.get("answers", []))
        if isinstance(results, list) and results:
            for item in results[:max_results]:
                title = item.get("title") or item.get("position") or item.get("snippet") or ""
                snippet = item.get("snippet") or item.get("description") or ""
                link = item.get("link") or item.get("url") or ""
                # truncate snippet if too long
                if snippet and len(snippet) > 300:
                    snippet = snippet[:300] + "..."
                parts = []
                if title:
                    parts.append(f"TITLE: {title}")
                if snippet:
                    parts.append(f"SNIPPET: {snippet}")
                if link:
                    parts.append(f"LINK: {link}")
                if parts:
                    pieces.append(" | ".join(parts))
    else:
        pieces.append(str(data))

    if not pieces:
        return str(data)

    out = "\n\n".join(pieces)
    header = f"SERPER_SEARCH_QUERY: {query}\n\nSERPER_RESULTS:\n"
    return header + out
