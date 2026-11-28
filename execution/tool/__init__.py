"""tool 목록과 호출 파싱·실행.

LLM function calling 이 아니다. Actor 출력 텍스트에서 @calc: 식@, @search: 검색어@ 표식을
찾아 코드가 실행하고, 결과를 다음 agent 프롬프트에 텍스트로 넣는다.
"""
import logging
import re

from execution.tool.calculator import calculate
from execution.tool.search import search, search_enabled

logger = logging.getLogger(__name__)

TOOL_CALL_RE = re.compile(r"@(calc|search):\s*([^@]+?)@")
MAX_TOOL_CALLS = 3            # Actor 호출 1회당 실행할 최대 개수
TOOL_RESULT_MAX_TOKENS = 512  # 프롬프트에 넣을 tool 결과의 최대 길이

TOOLS = {
    "calculator": {"tag": "calc", "run": calculate, "need": "a calculation", "example": "@calc: 17*23@"},
    "search": {"tag": "search", "run": search, "need": "a web search", "example": "@search: your query@"},
}


def enabled_tools(names):
    """요청한 tool 중 실제로 쓸 수 있는 것만 돌려준다."""
    enabled = []
    for name in names:
        if name not in TOOLS:
            raise ValueError(f"unknown tool: {name} (available: {', '.join(TOOLS)})")
        if name == "search" and not search_enabled():
            logger.warning("GOOGLE_API_KEY / GOOGLE_CSE_ID 가 없어 search tool 을 끕니다.")
            continue
        enabled.append(name)
    return enabled


def tool_desc(enabled):
    """Planner 프롬프트용 설명."""
    return ", ".join(f"{name} ({TOOLS[name]['example']})" for name in enabled) or "none"


def tool_usage(enabled):
    """Actor 프롬프트용 사용법."""
    if not enabled:
        return ""
    needs = " or ".join(TOOLS[name]["need"] for name in enabled)
    examples = " or ".join(TOOLS[name]["example"] for name in enabled)
    return f"If you need {needs}, add a line like {examples}."


def run_tool_calls(text, enabled):
    """text 에 든 tool 호출을 실행해 {tool, arg, result, error} 리스트로 돌려준다."""
    by_tag = {TOOLS[name]["tag"]: name for name in enabled}
    records = []
    for tag, arg in TOOL_CALL_RE.findall(text)[:MAX_TOOL_CALLS]:
        name = by_tag.get(tag)
        record = {"tool": name or tag, "arg": arg.strip(), "result": "", "error": None}
        if name is None:
            record["error"] = "tool is disabled"
        else:
            try:
                record["result"] = str(TOOLS[name]["run"](record["arg"]))
            except Exception as e:
                record["error"] = f"{type(e).__name__}: {e}"
        records.append(record)
    return records


def format_tool_results(records):
    return "\n".join(
        f"[{r['tool']}: {r['arg']}] -> {'ERROR: ' + r['error'] if r['error'] else r['result']}"
        for r in records
    )


def truncate(text, tokenizer, max_tokens=TOOL_RESULT_MAX_TOKENS):
    ids = tokenizer(text, add_special_tokens=False).input_ids
    return text if len(ids) <= max_tokens else tokenizer.decode(ids[:max_tokens])
