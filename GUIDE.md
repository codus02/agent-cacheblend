# rndix_effai 코드 가이드

로컬 CPU에서 도는 3-agent(Planner / Actor / Critic) workload의 base 코드다.
latency · token 수 · KV cache 크기를 호출 단위로 측정해 이후 최적화의 기준선으로 쓴다.

## 1. 설치와 실행

Anaconda Prompt(또는 conda가 PATH에 있는 PowerShell)에서 프로젝트 폴더로 이동한 뒤:

```powershell
# 1) 가상환경 생성 (Python 3.12)
conda create -n effai python=3.12 -y

# 2) 가상환경 활성화
conda activate effai

# 3) 패키지 설치
pip install -r requirements.txt

# 4) 모델 2개 + benchmark 데이터 다운로드 (최초 1회, 약 7 GB)
#    Gemma 는 gated 모델이다. HF 모델 페이지에서 라이선스에 동의하고 토큰을 설정한다.
$env:HF_TOKEN = "hf_..."          # 또는 .env 파일에 HF_TOKEN=hf_...
python download.py

# 5) 실행
python run.py --model qwen3.5-0.8b --benchmark humaneval --num_samples 1
python run.py --model gemma3-1b --benchmark longbench --context_length 8k --num_samples 2 --max_output_length 256
```

Gemma 모델을 사용하려면 HuggingFace gemma-3-1b-it 모델 사용약관에 동의 후 cmd에서 python -m pip install -U huggingface_hub -> hf auth login -> HuggingFace personal access token 입력을 진행한다.
conda가 PATH에 없으면 `C:\anaconda3\Scripts\conda.exe` 로 부르거나 시작 메뉴의 Anaconda Prompt를 쓴다.
Google 검색 tool을 쓰려면 `.env.example` 을 `.env` 로 복사해 `GOOGLE_API_KEY`, `GOOGLE_CSE_ID` 를 채운다(없으면 calculator만 켜진다).

> 주의: HumanEval은 모델이 생성한 코드를 **sandbox 없이** 이 PC에서 실행한다.

### run.py 인자

| 인자 | 기본값 | 설명 |
|---|---|---|
| `--model` | (필수) | `qwen3.5-0.8b`, `gemma3-1b` 또는 HF id |
| `--benchmark` | (필수) | `humaneval`, `longbench` |
| `--context_length` | `4k` | longbench 전용. context token 수가 (N/2, N] 인 sample만 사용 |
| `--num_samples` | 전체 | 돌릴 sample 수 |
| `--max_output_length` | `512` | LLM 호출 1회당 최대 생성 token 수 |
| `--longbench_tasks` | `hotpotqa,2wikimqa,multifieldqa_en,qasper` | 쉼표 구분 |
| `--tools` | `calculator,search` | Actor가 쓸 tool |
| `--dtype` | 모델별 기본값 | `float32` / `bfloat16` |
| `--num_threads` | torch 기본값 | `torch.set_num_threads` |
| `--output_dir` | `result` | |
| `--seed` | `42` | |

### 출력 (`result/{benchmark}/{model}_{시각}/`)

| 파일 | 내용 |
|---|---|
| `results.jsonl` | sample마다 한 줄. 최종 답, 점수, plan, 종료 사유, 호출별 측정값(`calls`), tool 호출 기록 |
| `summary.json` | 인자, 패키지 버전, 정확도, 종료 사유별 개수, 역할별 평균 token·시간·cache, peak RSS |
| `log.txt` | 실행 로그 |

## 2. 디렉토리와 파일별 기능

```
rndix_effai/
├── run.py                  CLI 진입점. 인자 파싱 → 모델·데이터 로드 → sample 루프 → 결과 저장
├── download.py             모델 2개(HF 캐시)와 benchmark 데이터(benchmark/data/) 다운로드
├── requirements.txt
├── .env.example            GOOGLE_API_KEY, GOOGLE_CSE_ID, HF_TOKEN 양식
│
├── benchmark/              "무엇을 풀고 어떻게 채점하는가"
│   ├── __init__.py         BENCHMARKS = {"humaneval", "longbench"}
│   ├── humaneval.py        문제 load, docstring 예제 → 내부 테스트(auto_check), 코드 추출, pass@1 채점
│   ├── longbench.py        길이 bucket 필터 + task round-robin load, 공식 프롬프트 템플릿, QA F1 채점
│   └── data/               다운로드한 데이터 (git 제외)
│
├── execution/              "어떻게 푸는가"
│   ├── pipeline.py         run_sample(): Planner 1회 → (Actor → tool → Critic) 최대 MAX_ROUNDS=3회
│   ├── agent/              프롬프트 조립 → llm.generate → 출력 파싱만 하는 얇은 클래스
│   │   ├── planner.py      Planner, parse_plan(): ROUNDS / ROUND k ACTOR·CRITIC 줄 파싱 → Plan
│   │   ├── actor.py        Actor: 지시 + 직전 round의 답·피드백·tool 결과 → 후보 답
│   │   └── critic.py       Critic, parse_critic(): VERDICT / FEEDBACK / FINAL ANSWER 파싱
│   ├── llm/
│   │   ├── local_llm.py    LocalLLM: 모델 로드, chunk prefill + greedy decode 루프, 호출별 측정
│   │   └── profiler.py     cache_stats(): layer별 KV cache 크기 / memory_mb(): RSS, peak RSS
│   ├── tool/
│   │   ├── __init__.py     TOOLS dict, @calc:..@ / @search:..@ 파싱·실행, 결과 512 token 절단
│   │   ├── calculator.py   ast 기반 안전한 계산기 (eval 없음)
│   │   ├── search.py       Google Custom Search (key가 있을 때만 활성화)
│   │   └── python_executor.py  코드를 임시 파일로 써서 subprocess로 실행 → (통과 여부, 피드백)
│   └── prompt/
│       ├── __init__.py     PROMPT_SETS = {"humaneval", "longbench"}
│       ├── humaneval_prompt_set.py   역할별 system prompt + user prompt 조립 함수
│       └── longbench_prompt_set.py   Actor/Critic system prompt만 바꾼 하위 클래스
│
└── result/                 실행 결과 (git 제외)
```

## 3. 추론 시 호출 흐름

`python run.py ...` 한 번이 아래 순서로 파일을 거친다. `[ ]` 안이 호출되는 파일이다.

```
 run.py  main()
   │
   ├─ 1. 준비 (1회)
   │     [execution/tool/__init__.py]   enabled_tools()      쓸 수 있는 tool 결정
   │     [execution/llm/local_llm.py]   LocalLLM()           모델·tokenizer 로드 (세 agent가 공유)
   │     [benchmark/{humaneval|longbench}.py]  load()        sample 목록
   │     [execution/prompt/*_prompt_set.py]    PromptSet()   역할별 프롬프트
   │
   └─ 2. sample 마다 ──► [execution/pipeline.py]  run_sample()
         │
         │   task = bench.task_text(sample)
         │
         ▼
   ┌───────────────────────────────────────────────────────────────────────┐
   │ PLANNER  (sample당 1회)                    [execution/agent/planner.py] │
   │   prompt_set.planner_prompt() → llm.generate() → parse_plan()         │
   │   출력: Plan{rounds N(1~3), round별 actor 지시, critic 지시}            │
   └───────────────────────────────────┬───────────────────────────────────┘
                                       │
              ┌────────────────────────▼─────────────────────────┐
              │  for r in 1..N                                   │◄─────────────┐
              └────────────────────────┬─────────────────────────┘              │
                                       │                                        │
   ┌───────────────────────────────────▼───────────────────────────────────┐    │
   │ ACTOR                                        [execution/agent/actor.py] │    │
   │   prompt_set.actor_prompt(task, 지시, 직전 답, 직전 피드백, 직전 tool 결과) │    │
   │   → llm.generate() → 후보 답                                           │    │
   └───────────────────────────────────┬───────────────────────────────────┘    │
                                       │                                        │
   ┌───────────────────────────────────▼───────────────────────────────────┐    │
   │ TOOL 실행 (LLM 호출 없음)                  [execution/tool/__init__.py]  │    │ 직전 round의
   │   run_tool_calls(): @calc:..@ → calculator.py / @search:..@ → search.py│    │ 답·피드백·
   │   bench.auto_check(): HumanEval만 docstring 예제 테스트 실행             │    │ tool 결과를
   │                       → [benchmark/humaneval.py] → python_executor.py  │    │ 다음 Actor에
   │   truncate(): 결과를 512 token으로 절단                                 │    │ 전달
   └───────────────────────────────────┬───────────────────────────────────┘    │
                                       │                                        │
   ┌───────────────────────────────────▼───────────────────────────────────┐    │
   │ CRITIC                                      [execution/agent/critic.py] │    │
   │   prompt_set.critic_prompt(task, 지시, 후보 답, tool 결과, 마지막 round?)  │    │
   │   → llm.generate() → parse_critic()                                   │    │
   │   출력: VERDICT(ACCEPT|REVISE), FEEDBACK, FINAL ANSWER                 │    │
   └───────────────────────────────────┬───────────────────────────────────┘    │
                                       │                                        │
                          VERDICT == ACCEPT ?  ── 아니오, r < N ─────────────────┘
                                       │
                          예, 또는 r == N
                                       ▼
         final answer = bench.extract_answer(FINAL ANSWER)
                        (없거나 쓸 수 없으면 마지막 Actor 답 → termination="fallback_actor")
         │
         ▼
   run.py   bench.score(final_answer, sample)  → results.jsonl 에 한 줄 append
   │
   └─ 3. 전체 종료 후  summarize() → summary.json
```

모든 `llm.generate()` 는 `[execution/llm/local_llm.py]` 한 곳으로 모인다.

```
 LocalLLM.generate(messages, max_new_tokens)
   _encode()            chat template 적용 → 토큰화
   prefill              프롬프트를 PREFILL_CHUNK=512 token씩 잘라 순서대로 forward (KV cache 누적)
   ── 첫 token 결정 ──   여기까지가 ttft_s.  cache_stats() → cache_bytes_prefill
   decode               greedy로 1 token씩 forward, EOS 또는 max_new_tokens까지
   cache_stats()        [execution/llm/profiler.py] → cache_bytes_final, cache_layers
   memory_mb()          [execution/llm/profiler.py] → rss_mb, peak_rss_mb
   return (text, metrics)
```

핵심 규칙:

- sample당 LLM 호출 수는 `1 + 2 × (실행된 round 수)` 로 고정이다. tool은 코드가 실행하므로 호출이 늘지 않는다.
- Planner는 재호출하지 않는다. round 수는 Planner 출력의 `ROUNDS` 를 [1, 3]으로 clamp한 값이다.
- Critic이 `VERDICT: ACCEPT` 를 내면 그 round에서 끝난다.
- Actor는 전체 history가 아니라 **직전 round** 의 답·피드백·tool 결과만 받는다.
- 형식을 어긴 출력은 fallback으로 처리하고 `results.jsonl` 에 남긴다(`plan_parse_failed`, `termination`).
- HumanEval의 정답 테스트(`test`)는 최종 채점에서만 쓰고 어떤 프롬프트에도 들어가지 않는다.

## 4. 어디를 고치면 되는가

| 하고 싶은 일 | 볼 파일 |
|---|---|
| prefill·decode 방식, KV cache 다루기 | `execution/llm/local_llm.py` |
| 측정 항목 추가 | `execution/llm/profiler.py`, `local_llm.py` 의 `metrics` |
| agent 간 연결·반복 구조 변경 | `execution/pipeline.py` |
| 프롬프트 변경 | `execution/prompt/*_prompt_set.py` |
| tool 추가 | `execution/tool/` 에 함수 작성 후 `__init__.py` 의 `TOOLS` 와 `TOOL_CALL_RE` 에 등록 |
| benchmark 추가 | `benchmark/` 에 `load / task_text / extract_answer / auto_check / score` 를 가진 모듈 추가 후 `BENCHMARKS`, `PROMPT_SETS` 에 등록 |
