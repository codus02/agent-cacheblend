"""Google Custom Search. .env 의 GOOGLE_API_KEY, GOOGLE_CSE_ID 가 모두 있을 때만 쓴다."""
import logging
import os

logger = logging.getLogger(__name__)


def search_enabled():
    return bool(os.getenv("GOOGLE_API_KEY") and os.getenv("GOOGLE_CSE_ID"))


def search(query, num_results=3):
    """결과 snippet 을 줄바꿈으로 이어 돌려준다. 실패하면 빈 문자열."""
    key = os.getenv("GOOGLE_API_KEY")
    try:
        from googleapiclient.discovery import build

        service = build("customsearch", "v1", developerKey=key)
        res = service.cse().list(q=query, cx=os.getenv("GOOGLE_CSE_ID"), num=num_results).execute()
        return "\n".join(item.get("snippet", "") for item in res.get("items", []))
    except Exception as e:
        # 예외 메시지의 요청 URL에 key가 들어 있을 수 있으므로 가리고 남긴다
        logger.warning("search failed (%s): %s", type(e).__name__, str(e).replace(key or "\0", "***"))
        return ""
