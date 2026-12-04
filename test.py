"""Compare direct answering and ReAct on the same HotpotQA dev questions."""

import argparse
import json
import os
import random
import re
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

from wikienv import WikiEnv
from wrappers import HotPotQAWrapper, f1_score, normalize_answer


ROOT = Path(__file__).resolve().parent
ACTION = re.compile(r"^Action(?: \d+)?:\s*(Search|Lookup|Finish)\[([^\r\n]*)\]", re.I | re.M)


def generate(client, args, prompt, stop=None):
    if args.completion:
        response = client.completions.create(
            model=args.model,
            prompt=prompt,
            temperature=0,
            max_tokens=args.max_tokens,
            stop=stop,
        )
        return (response.choices[0].text or "").strip()

    template = {"enable_thinking": False} if args.model.lower().startswith("qwen/") else {}
    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=args.max_tokens,
        stop=stop,
        extra_body={"chat_template_kwargs": template} if template else None,
    )
    return (response.choices[0].message.content or "").strip()


def naive(client, args, question, examples):
    prompt = (
        "Answer the question directly. Give only the short answer.\n\n"
        f"{examples.strip()}\n\n{question}\nAnswer:"
    )
    raw = generate(client, args, prompt)
    answer = re.sub(r"^Answer:\s*", "", raw, flags=re.I).split("\n", 1)[0].strip()
    return {"answer": answer, "raw": raw}


def react(client, args, env, question, examples):
    prompt = (
        "Answer the question using Thought and Action steps. Output exactly one action per turn. "
        "Search[entity] searches Wikipedia, Lookup[keyword] reads the next matching sentence "
        "on the current page, and Finish[answer] submits a short answer. "
        "The environment supplies each Observation.\n\n"
        f"{examples.strip()}\n\n{question}\n"
    )
    trajectory = []
    for step in range(1, args.max_steps + 1):
        continuation = f"Thought {step}:"
        instruction = f"Write {continuation} followed by Action {step}: on its own line."
        raw = generate(
            client, args,
            prompt + (continuation if args.completion else instruction),
            stop=["\nObservation", "\nQuestion:"],
        )
        if args.completion and not raw.startswith(("Thought", "Action")):
            raw = f"{continuation} {raw}"
        match = ACTION.search(raw)
        if match:
            name, argument = match.groups()
            action = f"{name.lower()}[{argument}]"
            observation, _, done, info = env.step(action)
        else:
            action = None
            observation = "Invalid format. Use an Action line with Search, Lookup, or Finish."
            done = False
        trajectory.append({"step": step, "raw": raw, "action": action, "observation": observation})
        if done:
            return {"answer": info["answer"], "status": "finished", "trajectory": trajectory}
        prompt += f"{raw}\nObservation {step}: {observation.strip()}\n"
    return {"answer": None, "status": "step_limit", "trajectory": trajectory}


def score(result, expected):
    answer = result["answer"]
    result["em"] = int(answer is not None and normalize_answer(answer) == normalize_answer(expected))
    result["f1"] = f1_score(answer, expected)[0] if answer is not None else 0.0


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--completion", action="store_true",
                        help="Use text completions for a base model")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--limit", type=positive_int, default=10)
    parser.add_argument("--seed", type=int, default=233)
    parser.add_argument("--max-steps", type=positive_int, default=7) # set up value for HotPotQA.
    parser.add_argument("--max-tokens", type=positive_int, default=256)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    os.chdir(ROOT)
    env = HotPotQAWrapper(WikiEnv(), split="dev")
    if args.limit > len(env):
        parser.error(f"--limit cannot exceed the dev set size ({len(env)})")
    indices = list(range(len(env)))
    random.Random(args.seed).shuffle(indices)
    examples = json.loads((ROOT / "prompts/prompts_naive.json").read_text(encoding="utf-8"))
    client = OpenAI(base_url=args.base_url, api_key=os.getenv("VLLM_API_KEY") or "EMPTY", timeout=120)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "results" / f"hotpotqa_{timestamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    report = {
        "model": args.model, "split": "dev", "seed": args.seed, "limit": args.limit,
        "api": "completion" if args.completion else "chat",
        "max_steps": args.max_steps, "max_tokens": args.max_tokens, "samples": rows,
    }
    for index in indices[:args.limit]:
        question = env.reset(idx=index)
        _, expected = env.data[index]
        direct = naive(client, args, question, examples["webqa_simple6"])
        acted = react(client, args, env, question, examples["webthink_simple6"])
        score(direct, expected)
        score(acted, expected)
        rows.append({
            "index": index, "question": question, "expected": expected,
            "naive": direct, "react": acted,
        })
        report["summary"] = {
            method: {metric: sum(row[method][metric] for row in rows) / len(rows)
                     for metric in ("em", "f1")}
            for method in ("naive", "react")
        }
        temp = output.with_suffix(output.suffix + ".tmp")
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(output)
        print(f"[{len(rows)}/{args.limit}] sample {index}: naive EM={direct['em']}, "
              f"ReAct EM={acted['em']}", flush=True)
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
