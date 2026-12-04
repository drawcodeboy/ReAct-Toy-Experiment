# ReAct Toy Experiment
* This codebase is built on <a href="https://github.com/ysymyth/ReAct">ReAct</a>.
* 논문에서는 HotpotQA에서 단계를 7개보다 많이 허용해도 성능이 크게 개선되지 않아서 최대 7단계로 설정했다.
* RTX 4090으로 돌아가는 실험이다. 

```bash
conda create -n react python=3.12
conda activate react
pip install -r requirements.txt

# One Terminal
conda activate react
vllm vllm download-kernels
vllm serve Qwen/Qwen3-8B --max-model-len 8192

# Other Terminal
conda activate react
./scripts/run_hotpotqa_qwen.sh
```

평가 스크립트는 `../.secrets/wikipedia_user_agent`에서 Wikipedia User-Agent를 읽는다. 실행할 때마다 `results/`에 JSON을 저장한다.

## Quantitive Result

<p align="center">
  <img src="results/hotpotqa_qwen3_8b_solve_rate.png" width="500"/>
</p>

## Qualitative Result

**HotpotQA dev, Qwen/Qwen3-8B**

> Who is older Danny Green or James Worthy?

**데이터셋 정답**: James Worthy

| 방법 | 제출 답변 | 결과 |
| --- | --- | --- |
| Naive LLM | Danny Green | 오답 (EM 0) |
| ReAct | James Worthy | 정답 (EM 1) |

Naive LLM은 문서 검색 없이 Danny Green이라고 답했다. ReAct는 첫 검색에서 동명이인 후보들을 찾은 뒤 농구 선수 문서를 골라 두 선수의 생년월일을 비교했다.

| 단계 | ReAct 행동 | 관찰값 |
| --- | --- | --- |
| 1 | `Search[Danny Green]` | 농구 선수, 복서, 배우 등 동명이인 후보가 나왔다. |
| 2 | `Search[Danny Green (basketball)]` | 대니 그린은 1987년 6월 22일생이다. |
| 3 | `Search[James Worthy]` | 제임스 워디는 1961년 2월 27일생이다. |
| 4 | `Finish[James Worthy]` | 먼저 태어난 제임스 워디를 답으로 제출했다. |

## Citation

```bibtex
@inproceedings{yao2023react,
  title = {{ReAct}: Synergizing Reasoning and Acting in Language Models},
  author = {Yao, Shunyu and Zhao, Jeffrey and Yu, Dian and Du, Nan and Shafran, Izhak and Narasimhan, Karthik and Cao, Yuan},
  booktitle = {International Conference on Learning Representations (ICLR) },
  year = {2023},
  html = {https://arxiv.org/abs/2210.03629},
}
```
