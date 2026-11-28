"""모델 2개와 benchmark 데이터를 받는다. 이미 받은 것은 건너뛴다.

모델은 HF 기본 캐시(~/.cache/huggingface)에, 데이터는 benchmark/data/ 에 둔다.
Gemma 는 gated 모델이라 환경변수(또는 .env)의 HF_TOKEN 이 필요하다.
"""
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # huggingface_hub 가 HF_TOKEN 을 읽기 전에

from huggingface_hub import snapshot_download  # noqa: E402

from benchmark import humaneval, longbench  # noqa: E402
from execution.llm.local_llm import MODELS  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    jobs = [(f"model {hf_id}", lambda hf_id=hf_id: snapshot_download(hf_id, token=os.getenv("HF_TOKEN")))
            for hf_id, _ in MODELS.values()]
    jobs += [("data humaneval", humaneval.download), ("data longbench", longbench.download)]

    failed = []
    for name, job in jobs:
        print(f"[download] {name} ...", flush=True)
        try:
            job()
            print(f"[ok]       {name}")
        except Exception as e:
            # 하나가 실패해도 나머지는 계속 받는다. 401/403 이면 토큰 또는 모델 페이지의 라이선스 동의를 확인.
            failed.append(name)
            print(f"[FAILED]   {name}: {type(e).__name__}: {e}")
    if failed:
        print("\n받지 못한 항목: " + ", ".join(failed))
        sys.exit(1)
    print("\n모두 받았습니다.")


if __name__ == "__main__":
    main()
