# agent-cacheblend

**Removing duplicated prefill between agents in a CPU-only multi-agent pipeline, by sharing the document cache across agents on a hybrid (Gated DeltaNet + attention) model.**

On a laptop CPU (Intel i5-1135G7, Qwen3.5-0.8B, LongBench-E 4k), the Actor and Critic wait **250 s → 18.7 s (13.4× faster TTFT)** for their first token, and all 12 samples keep the **same score as the baseline** (F1 61.6 → 61.6). The cost is **306 MB** of extra memory.

[한국어 설명은 아래에 있습니다 ↓](#한국어)

- **TTFT** (Time To First Token): time from the request until the first output token
- **prefill**: the step that reads the whole input and writes it into the cache before generating

---

## 1. Problem

The baseline is a Planner → Actor → Critic pipeline (up to 3 Actor/Critic rounds) running fully on a laptop CPU with batch size 1.
For a LongBench question, **all three agents receive the same task text** (passages + question, 3,670 tokens on average) and each of them reads it from scratch.

| | per sample (baseline, 6 samples) |
|:--|:--|
| LLM time | 1,327 s |
| share of LLM time spent re-prefilling the same document | **47 %** |

A normal prefix cache cannot remove this, because the document is **not** at the start of the prompt:

```
Planner : [chat header][Planner role prompt][ document + question ][ round info ]
Actor   : [chat header][Actor   role prompt][ document + question ][ round info ]
Critic  : [chat header][Critic  role prompt][ document + question ][ round info ]
                         ^ differs              ^ identical
```

Moving the document to the front would make a prefix cache usable, but in our measurements that reordering itself changes the answers. So the prompt order is kept, and only the **document part** of the cache is reused, which is what [CacheBlend](https://arxiv.org/abs/2405.16444) does.

## 2. Why CacheBlend is not enough on this model

Qwen3.5-0.8B is a hybrid model. 18 of its 24 layers are **Gated DeltaNet (GDN)** layers and 6 are full attention layers.

- An **attention** layer stores K/V for every token. A reused document K/V only "misses" the new role prompt a little, and CacheBlend fixes this by recomputing a few tokens.
- A **GDN** layer folds the whole prefix into **one fixed-size recurrent state**. The Planner's role prompt is mixed into that state at every document position and at the document end. The error starts in the GDN layers and reaches the attention K/V through them.

Original CacheBlend only recomputes attention layers. On this model that did not reduce the error, so the correction has to include the GDN layers.

## 3. Method: three stages

| Stage | What it does | What was still wrong |
|:--|:--|:--|
| **Baseline** | Each agent prefills the same document from scratch | The document is read three times |
| **① Document cache sharing** | The Planner's document cache is kept as the *donor*. Actor and Critic prefill only their own role prompt and attach the donor cache: attention K is re-rotated with RoPE to the new position, and the GDN end state is reused as is | The Planner prompt is baked into the reused cache, so 2 of 12 answers change |
| **② GDN correction + selective recomputation** | GDN end states are corrected with a linear formula, and the 10 % document tokens that drift the most are recomputed in the new context | Storing the correction material costs 548 MB |
| **③ Cost reduction (final)** | Only the 30 % candidate tokens keep recomputation material, and prefill computes the LM head for the last token only | – (outputs are token-identical to ②) |

### ② in detail: the delta rule is linear in its start state

For one GDN layer and a fixed document input $(q, k, v, g, \beta)$, the state and the output are affine in the start state $S_0$:

$$S_{\text{end}}(S_0) = M\,S_0 + C, \qquad o_t(S_0) = o_t(0) + u_t\,S_0, \qquad u_t = q_t^\top P_t$$

where $P_t$ is the state transition from the document start to token $t$ and $M = P_n$.
Let $\Delta S_0 = S_0^{\text{target}} - S_0^{\text{donor}}$ be the difference of the GDN states at the end of the two role prompts. Then

$$S_{\text{end}}^{\text{target}} = S_{\text{end}}^{\text{donor}} + M\,\Delta S_0, \qquad o_t^{\text{target}} = o_t^{\text{donor}} + u_t\,\Delta S_0 .$$

- $M$ and $u_t$ come almost for free: during the donor prefill, the same GDN kernel is run once more with $v = 0$ and $S_0 = I$.
- This is exact for GDN layer 0. For higher layers it is a first-order approximation, because it ignores how the layer input changes.

For every reused call:

1. **End-state correction**: all 18 GDN end states become $S^{\text{donor}} + M\,\Delta S_0$.
2. **Token selection (dev score)**: $\text{dev}_t = \lVert u_t\,\Delta S_0\rVert / \lVert o_t\rVert$, averaged over heads and summed over the GDN layers before the first attention layer (layers 0–2). These are the tokens whose early-layer output moves the most, which is the same idea as CacheBlend's KV-deviation criterion.
3. **Recomputation of the top 10 % tokens** from layer 0 up to the last attention layer:
   - GDN layer: corrected core output $o_t^{\text{donor}} + u_t\,\Delta S_0$, then gate, norm and output projection on the new hidden state
   - attention layer: new Q/K/V for the selected tokens, written into the cache, attending over [new role prompt + document]

### ③ in detail: cutting the cost without changing the output

- **Candidate pool (30 %)**: $\Delta S_0$ depends on the target role, so the dev score is unknown at donor time. But $\lVert u_t\,\Delta S_0\rVert \le \lVert u_t\rVert\,\lVert \Delta S_0\rVert$, so $\lVert u_t\rVert / \lVert o_t\rVert$ is an upper-bound proxy that *is* known at donor time. Only the top 30 % tokens by this proxy keep $o_t$ and $u_t$ for the layers above the first attention layer. Layers 0–2 are kept in full because the dev score needs them. Selection then picks the top 10 % inside the pool. In the 12 evaluated calls the pool contained every token that would have been selected without it, and all 36 pipeline calls produced the same tokens as ②.
- **`logits_to_keep=1`**: prefill only needs the next-token logits of the last position, so the LM head (vocab ≈ 250k) is computed for that token only. This is lossless and makes prefill 1.65–2× faster.
- int8 storage was also tried and rejected (KL +11–18 %).

## 4. Results

LongBench-E 4k (hotpotqa, 2wikimqa, multifieldqa_en, qasper), 12 samples, 36 LLM calls per mode.

| Mode | Actor·Critic TTFT | Same score as baseline | F1 | Extra memory |
|:--|--:|--:|--:|--:|
| Baseline | 250.1 s | 12 / 12 | 61.6 | – |
| ① Document cache sharing | 6.3 s | 10 / 12 | 64.9 | 66 MB |
| ② GDN correction + recomputation | 22.1 s | 12 / 12 | 61.6 | 614 MB |
| **③ Final** | **18.7 s** | **12 / 12** | **61.6** | **306 MB** |

| Role TTFT | Baseline | ① | ③ Final |
|:--|--:|--:|--:|
| Planner | 278.6 s | 174.5 s | 174.4 s |
| Actor | 252.7 s | 5.5 s | **19.8 s** |
| Critic | 247.5 s | 7.2 s | **17.6 s** |

- **Extra memory** = the kept donor document cache (≈ 66 MB) + recomputation material (≈ 548 MB in ②, ≈ 240 MB in ③). Peak RSS of ③ was 2,316 MB, against 2,567 MB for the baseline.
- ① is faster than ③, but it changes 2 answers. ③ spends about 12 s more per call on correction and recomputation and gets every baseline answer back.
- ① has a higher F1 only because 2 changed answers happened to score better. That is not an accuracy gain.

**Measurement notes.** Each mode was measured on a different day, so the laptop load differs between runs. In particular, ① does not change the Planner's computation at all, so the Planner difference between Baseline and ① (278.6 s → 174.5 s) is load noise. In ③ the Planner additionally benefits from `logits_to_keep=1` and pays for collecting $u_t$ and $M$. The memory was pinned with `--pin_mb 2600` during measurement.

## 5. Commit history: which commit contains which stage

Each commit adds one stage on top of the previous one. `git checkout <commit>` gives a runnable state of that stage.

| Commit | Stage | Added files | `--mode` available |
|:--|:--|:--|:--|
| [`e521d3f`](https://github.com/codus02/agent-cacheblend/commit/e521d3f) | Baseline (unchanged upstream) | `execution/`, `benchmark/`, `run.py`, `download.py`, ... | (run `run.py`) |
| [`17f0760`](https://github.com/codus02/agent-cacheblend/commit/17f0760) | up to ① Document cache sharing | `cacheblend/{segments,splice,llm,pin_memory}.py`, `run_cacheblend.py`, `compare_runs.py` | `original`, `share` |
| [`f1e8f3e`](https://github.com/codus02/agent-cacheblend/commit/f1e8f3e) | up to ② GDN correction + selective recomputation | `cacheblend/gdn.py` | + `correct` |
| latest `main` | up to ③ Cost reduction (final), and this README | `cacheblend/store.py` | + `final` (default) |

## 6. Repository layout

```
agent-cacheblend/
├─ run.py, download.py, GUIDE.md      baseline (unchanged)
├─ execution/                          baseline: agents, prompts, tools, LocalLLM, pipeline
├─ benchmark/                          baseline: LongBench-E, HumanEval loaders and scoring
├─ cacheblend/                         this work
│  ├─ segments.py    split the prompt into [role prompt | document | round info], chunked prefill
│  ├─ splice.py      RoPE re-rotation, attach the donor document cache          (①)
│  ├─ llm.py         BlendLLM: LocalLLM with donor / reuse paths for each mode  (① → ③)
│  ├─ gdn.py         GDN kernel hook (u_t, M), end-state correction, dev score, recomputation  (②)
│  ├─ store.py       30 % candidate pool for the recomputation material         (③)
│  └─ pin_memory.py  optional: keep the weights resident in RAM on Windows
├─ run_cacheblend.py   run.py + --mode
└─ compare_runs.py     compare two result folders (score, TTFT, generated tokens)
```

### Where the baseline is, and how this work plugs into it

- The baseline is [leesy3891/RnDix_effai](https://github.com/leesy3891/RnDix_effai) at commit `333d178`, committed here **as is** ([`e521d3f`](https://github.com/codus02/agent-cacheblend/commit/e521d3f), same git tree hash `8d7426d`). See [GUIDE.md](GUIDE.md) for the baseline itself.
- No baseline file is edited. `run_cacheblend.py` replaces two names inside `run.py` at runtime and then calls `run.main()`:
  - `run.LocalLLM` → `cacheblend.llm.BlendLLM` (a subclass of `execution/llm/local_llm.py:LocalLLM` that overrides `generate`)
  - `run.run_sample` → a wrapper around `execution/pipeline.py:run_sample` that tells the LLM which task text is shared in this sample
- The agents, prompts, tools, round logic and scoring are all the baseline's. Only how each call fills its cache changes.
- `cacheblend/gdn.py` wraps `transformers`' `torch_chunk_gated_delta_rule` (Qwen3.5) to record $u_t$ and $M$ during the donor prefill.

## 7. How to run

Python 3.12, CPU only.

```bash
pip install -r requirements.txt
python download.py                       # model + LongBench-E data (see GUIDE.md)

# final pipeline (③)
python run_cacheblend.py --mode final --model qwen3.5-0.8b --benchmark longbench \
    --context_length 4k --tools calculator --num_samples 12

# baseline for comparison (either one)
python run.py            --model qwen3.5-0.8b --benchmark longbench --context_length 4k --tools calculator --num_samples 12
python run_cacheblend.py --mode original --model qwen3.5-0.8b --benchmark longbench --context_length 4k --tools calculator --num_samples 12

# compare two result folders
python compare_runs.py result/longbench/<baseline_run> result/longbench/<final_run>
```

| Option (run_cacheblend.py) | Default | Meaning |
|:--|:--|:--|
| `--mode` | `final` | `original` / `share` (①) / `correct` (②) / `final` (③) |
| `--recompute_ratio` | `0.1` | share of document tokens recomputed per reused call (② ③) |
| `--pool_ratio` | `0.3` | share of document tokens that keep recomputation material (③) |
| `--pin_mb` | – | Windows only. Pin this many MB of working set and lock the weights while measuring |

Every other option goes to `run.py` unchanged. Besides `run.py`'s outputs, each run writes `calls_ids.jsonl` (generated token ids of each call), which `compare_runs.py` uses for token-level comparison.

## 8. Limitations

- One model (Qwen3.5-0.8B), one CPU, 12 LongBench-E 4k samples. "Same score" is checked per sample, not with a statistical test.
- The GDN correction is exact only for the first GDN layer; higher layers rely on the first-order approximation.
- The code depends on the internals of `transformers`' Qwen3.5 implementation (cache layout, GDN kernel name). Results were measured with transformers 5.22.2 and torch 2.14.1 (CPU).
- Batch size 1, a single process, no cross-sample cache.

## References

- Yao et al., *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*, EuroSys 2025. [arXiv:2405.16444](https://arxiv.org/abs/2405.16444)
- Yang et al., *Gated Delta Networks: Improving Mamba2 with Delta Rule*, ICLR 2025. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)
- Baseline pipeline: [leesy3891/RnDix_effai](https://github.com/leesy3891/RnDix_effai)

---

<a id="한국어"></a>

# 한국어

**노트북 CPU 기반 Multi-agent에서 hybrid(Gated DeltaNet + attention) 모델의 문서 cache를 agent끼리 공유해, agent 간 중복 prefill을 없앰.**

노트북 CPU(Intel i5-1135G7, Qwen3.5-0.8B, LongBench-E 4k)에서 Actor·Critic이 첫 token을 받기까지 걸리는 시간이 **250 s → 18.7 s (TTFT 13.4× 가속)** 로 줄고, 12문항 모두 **베이스라인과 같은 점수**를 유지함 (F1 61.6 → 61.6). 대신 메모리가 **306 MB** 더 듦.

- **TTFT** (Time To First Token): 요청 후 첫 token이 나올 때까지의 대기 시간
- **prefill**: 답을 쓰기 전에 입력 전체를 읽어 cache에 저장하는 단계

## 1. 문제

베이스라인은 노트북 CPU에서 batch 1로 돌아가는 Planner → Actor → Critic 파이프라인임 (Actor·Critic 최대 3라운드).
LongBench 문항에서는 **세 agent가 같은 task 텍스트**(지문 + 질문, 평균 3,670 token)를 받는데, 각자 처음부터 다시 읽음.

| | 문항당 (베이스라인, 6문항) |
|:--|:--|
| LLM 시간 | 1,327 s |
| 같은 문서를 다시 prefill하는 데 쓴 비율 | **47 %** |

문서가 프롬프트 맨 앞에 있지 **않아서** 일반 prefix cache로는 이 중복을 없앨 수 없음.

```
Planner : [chat header][Planner 역할 지시문][ 문서 + 질문 ][ 라운드 정보 ]
Actor   : [chat header][Actor   역할 지시문][ 문서 + 질문 ][ 라운드 정보 ]
Critic  : [chat header][Critic  역할 지시문][ 문서 + 질문 ][ 라운드 정보 ]
                         ^ 서로 다름            ^ 똑같음
```

문서를 맨 앞으로 옮기면 prefix cache를 쓸 수 있지만, 측정해 보니 순서를 바꾸는 것만으로 답이 바뀜. 그래서 프롬프트 순서는 그대로 두고 cache의 **문서 부분만** 떼어 재사용함. [CacheBlend](https://arxiv.org/abs/2405.16444)와 같은 방식임.

## 2. 이 모델에서 CacheBlend만으로 부족한 이유

Qwen3.5-0.8B는 hybrid 모델임. 24개 층 중 18개가 **Gated DeltaNet(GDN)** 층이고 6개가 full attention 층임.

- **attention** 층은 token마다 K/V를 저장함. 재사용한 문서 K/V는 새 역할 지시문을 조금 "못 본" 상태일 뿐이고, CacheBlend는 일부 token을 다시 계산해 이를 고침.
- **GDN** 층은 앞부분 전체를 **고정 크기 상태 하나**로 접어 넣음. 그래서 Planner 역할 지시문이 모든 문서 위치와 문서 끝 상태에 섞여 들어감. 오차가 GDN 층에서 생기고, GDN 층을 거쳐 attention K/V까지 전달됨.

원래 CacheBlend는 attention 층만 다시 계산하는데, 이 모델에서는 그렇게 해도 오차가 줄지 않았음. 그래서 GDN 층까지 보정해야 함.

## 3. 방법: 3단계

| 단계 | 하는 일 | 남은 문제 |
|:--|:--|:--|
| **Baseline** | 세 agent가 같은 문서를 각자 처음부터 prefill | 같은 문서를 세 번 읽음 |
| **① 문서 cache 공유** | Planner의 문서 cache를 *donor*로 저장함. Actor·Critic은 자기 역할 지시문만 prefill하고 donor cache를 이어 붙임. attention K는 RoPE로 새 위치에 맞게 다시 회전하고, GDN 끝 상태는 그대로 씀 | 재사용한 cache에 Planner 지시문의 영향이 섞여 있어 12문항 중 2문항의 답이 바뀜 |
| **② GDN 보정 + 선택 재계산** | GDN 끝 상태를 선형식으로 보정하고, 가장 많이 어긋난 문서 token 10%만 새 문맥에서 다시 계산함 | 보정 재료를 저장하느라 548 MB가 더 듦 |
| **③ 비용 절감 (최종)** | 후보 token 30%의 재료만 저장하고, prefill 때 마지막 token의 LM head만 계산함 | – (출력은 ②와 token 단위까지 동일) |

### ② 자세히: delta rule은 시작 상태에 대해 선형임

GDN 층 하나에 문서 입력 $(q, k, v, g, \beta)$가 고정되어 있으면, 상태와 출력은 시작 상태 $S_0$에 대해 affine임.

$$S_{\text{end}}(S_0) = M\,S_0 + C, \qquad o_t(S_0) = o_t(0) + u_t\,S_0, \qquad u_t = q_t^\top P_t$$

여기서 $P_t$는 문서 시작부터 token $t$까지의 상태 전이이고 $M = P_n$임.
두 역할 지시문 끝의 GDN 상태 차이를 $\Delta S_0 = S_0^{\text{target}} - S_0^{\text{donor}}$라 하면 다음이 성립함.

$$S_{\text{end}}^{\text{target}} = S_{\text{end}}^{\text{donor}} + M\,\Delta S_0, \qquad o_t^{\text{target}} = o_t^{\text{donor}} + u_t\,\Delta S_0 .$$

- $M$과 $u_t$는 거의 공짜로 얻음. donor prefill 중에 같은 GDN 커널을 $v = 0$, $S_0 = I$로 한 번 더 돌리면 됨.
- GDN 0층에서는 정확함. 그 위 층에서는 층 입력이 바뀌는 것을 무시하므로 1차 근사임.

재사용하는 호출마다 다음을 함.

1. **끝 상태 보정**: GDN 18개 층의 끝 상태를 $S^{\text{donor}} + M\,\Delta S_0$로 바꿈.
2. **token 고르기 (dev 점수)**: $\text{dev}_t = \lVert u_t\,\Delta S_0\rVert / \lVert o_t\rVert$를 head 평균하고, 첫 attention 층 앞의 GDN 층(0~2층)에 걸쳐 더함. 앞쪽 층 출력이 가장 많이 바뀌는 token을 고르는 것이라 CacheBlend의 KV 변화량 기준과 같은 발상임.
3. **상위 10% token 재계산**: 0층부터 마지막 attention 층까지 다시 통과시킴.
   - GDN 층: 보정한 core 출력 $o_t^{\text{donor}} + u_t\,\Delta S_0$에 새 hidden으로 gate, norm, 출력 projection을 다시 계산함
   - attention 층: 고른 token의 Q/K/V를 새로 계산해 cache에 덮어쓰고, [새 역할 지시문 + 문서]를 봄

### ③ 자세히: 출력은 그대로 두고 비용만 줄이기

- **후보 pool (30%)**: $\Delta S_0$는 target 역할마다 달라서 donor 시점에는 dev 점수를 알 수 없음. 하지만 $\lVert u_t\,\Delta S_0\rVert \le \lVert u_t\rVert\,\lVert \Delta S_0\rVert$이므로, donor 시점에 알 수 있는 $\lVert u_t\rVert / \lVert o_t\rVert$를 상한 대용값으로 씀. 이 값이 상위 30%인 token만 첫 attention 층 위 층의 $o_t$, $u_t$를 남김. 0~2층은 dev 점수 계산에 필요하므로 전부 남김. 선택은 pool 안에서 상위 10%를 고름. 평가한 12개 호출에서 pool 없이 골랐을 token이 모두 pool 안에 있었고, 파이프라인 36개 호출의 생성 token도 ②와 모두 같았음.
- **`logits_to_keep=1`**: prefill에서는 마지막 위치의 다음 token logits만 필요하므로 LM head(vocab 약 25만)를 그 token에만 계산함. 무손실이고 prefill이 1.65~2배 빨라짐.
- int8 저장도 시도했지만 KL이 11~18% 나빠져서 제외함.

## 4. 결과

LongBench-E 4k (hotpotqa, 2wikimqa, multifieldqa_en, qasper), 12문항, 모드당 LLM 호출 36회.

| 모드 | Actor·Critic TTFT | 베이스라인과 같은 점수 | F1 | 추가 메모리 |
|:--|--:|--:|--:|--:|
| Baseline | 250.1 s | 12 / 12 | 61.6 | – |
| ① 문서 cache 공유 | 6.3 s | 10 / 12 | 64.9 | 66 MB |
| ② GDN 보정 + 재계산 | 22.1 s | 12 / 12 | 61.6 | 614 MB |
| **③ 최종** | **18.7 s** | **12 / 12** | **61.6** | **306 MB** |

| 역할별 TTFT | Baseline | ① | ③ 최종 |
|:--|--:|--:|--:|
| Planner | 278.6 s | 174.5 s | 174.4 s |
| Actor | 252.7 s | 5.5 s | **19.8 s** |
| Critic | 247.5 s | 7.2 s | **17.6 s** |

- **추가 메모리** = 저장해 둔 donor 문서 cache(약 66 MB) + 재계산 재료(②에서 약 548 MB, ③에서 약 240 MB). ③의 최대 RSS는 2,316 MB로, 베이스라인(2,567 MB)보다 낮음.
- ①이 ③보다 빠르지만 답이 2개 바뀜. ③은 호출마다 보정·재계산에 약 12 s를 더 쓰고 베이스라인 답을 모두 되찾음.
- ①의 F1이 더 높은 건 바뀐 2개 답이 우연히 점수가 더 좋았기 때문이고, 정확도가 오른 것은 아님.

**측정 주의.** 모드마다 측정한 날이 달라 노트북 부하 차이가 섞여 있음. 특히 ①은 Planner 계산을 전혀 바꾸지 않으므로, Baseline과 ①의 Planner 차이(278.6 s → 174.5 s)는 부하 차이임. ③의 Planner는 여기에 더해 `logits_to_keep=1`로 빨라지고 $u_t$, $M$ 수집 비용을 냄. 측정할 때는 `--pin_mb 2600`으로 메모리를 고정함.

## 5. 커밋 기록: 어느 커밋이 어느 단계까지인지

커밋마다 앞 단계 위에 한 단계씩 더함. `git checkout <commit>`을 하면 그 단계까지 실행 가능한 상태가 됨.

| 커밋 | 단계 | 추가된 파일 | 쓸 수 있는 `--mode` |
|:--|:--|:--|:--|
| [`e521d3f`](https://github.com/codus02/agent-cacheblend/commit/e521d3f) | Baseline (upstream 그대로) | `execution/`, `benchmark/`, `run.py`, `download.py`, ... | (`run.py` 실행) |
| [`17f0760`](https://github.com/codus02/agent-cacheblend/commit/17f0760) | ① 문서 cache 공유까지 | `cacheblend/{segments,splice,llm,pin_memory}.py`, `run_cacheblend.py`, `compare_runs.py` | `original`, `share` |
| [`f1e8f3e`](https://github.com/codus02/agent-cacheblend/commit/f1e8f3e) | ② GDN 보정 + 선택 재계산까지 | `cacheblend/gdn.py` | + `correct` |
| 최신 `main` | ③ 비용 절감(최종)까지, 이 README 포함 | `cacheblend/store.py` | + `final` (기본값) |

## 6. 레포 구조

```
agent-cacheblend/
├─ run.py, download.py, GUIDE.md      베이스라인 (수정 없음)
├─ execution/                          베이스라인: agent, 프롬프트, tool, LocalLLM, 파이프라인
├─ benchmark/                          베이스라인: LongBench-E, HumanEval 로더와 채점
├─ cacheblend/                         이 작업
│  ├─ segments.py    프롬프트를 [역할 지시문 | 문서 | 라운드 정보]로 나누기, chunk prefill
│  ├─ splice.py      RoPE 재회전, donor 문서 cache 이어 붙이기                (①)
│  ├─ llm.py         BlendLLM: 모드별 donor / 재사용 경로를 가진 LocalLLM       (① → ③)
│  ├─ gdn.py         GDN 커널 훅(u_t, M), 끝 상태 보정, dev 점수, 재계산       (②)
│  ├─ store.py       재계산 재료용 후보 pool 30%                               (③)
│  └─ pin_memory.py  선택: Windows에서 가중치를 RAM에 고정
├─ run_cacheblend.py   run.py + --mode
└─ compare_runs.py     결과 폴더 두 개 비교 (점수, TTFT, 생성 token)
```

### 베이스라인 코드 위치와 연결 방식

- 베이스라인은 [leesy3891/RnDix_effai](https://github.com/leesy3891/RnDix_effai)의 `333d178` 커밋이고, 여기에 **그대로** 커밋했음 ([`e521d3f`](https://github.com/codus02/agent-cacheblend/commit/e521d3f), git tree 해시 `8d7426d`로 동일). 베이스라인 자체 설명은 [GUIDE.md](GUIDE.md) 참고.
- 베이스라인 파일은 하나도 고치지 않음. `run_cacheblend.py`가 실행 시점에 `run.py` 안의 이름 두 개를 바꾸고 `run.main()`을 부름.
  - `run.LocalLLM` → `cacheblend.llm.BlendLLM` (`execution/llm/local_llm.py:LocalLLM`을 상속해 `generate`만 바꾼 클래스)
  - `run.run_sample` → `execution/pipeline.py:run_sample`을 감싸서, 이번 문항에서 공유되는 task 텍스트가 무엇인지 LLM에 알려 주는 함수
- agent, 프롬프트, tool, 라운드 진행, 채점은 모두 베이스라인 것을 씀. 바뀌는 건 호출마다 cache를 채우는 방식뿐임.
- `cacheblend/gdn.py`는 donor prefill 중에 $u_t$, $M$을 기록하려고 `transformers`의 `torch_chunk_gated_delta_rule`(Qwen3.5)을 감쌈.

## 7. 실행 방법

Python 3.12, CPU만 사용.

```bash
pip install -r requirements.txt
python download.py                       # 모델 + LongBench-E 데이터 (GUIDE.md 참고)

# 최종 파이프라인 (③)
python run_cacheblend.py --mode final --model qwen3.5-0.8b --benchmark longbench \
    --context_length 4k --tools calculator --num_samples 12

# 비교용 베이스라인 (둘 중 하나)
python run.py            --model qwen3.5-0.8b --benchmark longbench --context_length 4k --tools calculator --num_samples 12
python run_cacheblend.py --mode original --model qwen3.5-0.8b --benchmark longbench --context_length 4k --tools calculator --num_samples 12

# 결과 폴더 두 개 비교
python compare_runs.py result/longbench/<baseline_run> result/longbench/<final_run>
```

| 옵션 (run_cacheblend.py) | 기본값 | 뜻 |
|:--|:--|:--|
| `--mode` | `final` | `original` / `share` (①) / `correct` (②) / `final` (③) |
| `--recompute_ratio` | `0.1` | 재사용 호출마다 다시 계산할 문서 token 비율 (② ③) |
| `--pool_ratio` | `0.3` | 재계산 재료를 남길 문서 token 비율 (③) |
| `--pin_mb` | – | Windows 전용. 측정 중 이 크기(MB)만큼 working set을 고정하고 가중치를 잠금 |

나머지 옵션은 그대로 `run.py`로 넘어감. `run.py` 출력 외에 실행마다 `calls_ids.jsonl`(호출별 생성 token id)을 남기고, `compare_runs.py`가 이걸로 token 단위 비교를 함.

## 8. 한계

- 모델 1개(Qwen3.5-0.8B), CPU 1대, LongBench-E 4k 12문항. "같은 점수"는 문항별로 확인한 것이고 통계 검정은 아님.
- GDN 보정은 첫 GDN 층에서만 정확하고, 그 위 층은 1차 근사에 기댐.
- `transformers`의 Qwen3.5 구현 내부(cache 구조, GDN 커널 이름)에 의존함. 결과는 transformers 5.22.2, torch 2.14.1(CPU)에서 측정함.
- batch 1, 단일 프로세스이고, 문항 사이 cache 공유는 없음.

## 참고 자료

- Yao et al., *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*, EuroSys 2025. [arXiv:2405.16444](https://arxiv.org/abs/2405.16444)
- Yang et al., *Gated Delta Networks: Improving Mamba2 with Delta Rule*, ICLR 2025. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)
- 베이스라인 파이프라인: [leesy3891/RnDix_effai](https://github.com/leesy3891/RnDix_effai)
