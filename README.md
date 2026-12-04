# ReAct Toy Experiment
* This codebase is built on <a href="https://github.com/ysymyth/ReAct">ReAct</a>
* naive LLM vs. ReAct
* ReAct: HotPotQA에서 7 steps보다 크게 설정했을 때, 성능이 크게 개선 되지 않아 논문에서는 7 steps로 설정했다.

```bash
conda create -n react python=3.12
conda activate react
pip install -r requirements.txt

# One terminal
conda activate react
vllm vllm download-kernels
vllm serve Qwen/Qwen3-8B --max-model-len 8192

# The other terminal
conda activate react
./scripts/run_hotpotqa.sh --limit 10
```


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
