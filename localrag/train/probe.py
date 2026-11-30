"""Greedy generation in a subprocess (own MLX memory). Used for the quality probe and for self-anchors.

Input: a JSON file with the adapter path (or null for the base model), the model id and the prompts
(chat messages). Output: one line 'PROBE {json}' with the answers and the real MLX token counts.
"""
from __future__ import annotations

import json
import sys


def main() -> int:
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    with open(sys.argv[1], encoding="utf-8") as fh:
        spec = json.load(fh)
    if spec.get("adapter_path"):
        model, tok = load(spec["model"], adapter_path=spec["adapter_path"])
    else:
        model, tok = load(spec["model"])
    answers, tokens_in, tokens_out = [], 0, 0
    for messages in spec["prompts"]:
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        parts, last = [], None
        for resp in stream_generate(model, tok, prompt, max_tokens=spec.get("max_tokens", 128),
                                    sampler=make_sampler(temp=0.0)):
            parts.append(resp.text)
            last = resp
        answers.append("".join(parts))
        if last is not None:
            tokens_in += last.prompt_tokens
            tokens_out += last.generation_tokens
    sys.stdout.write("PROBE " + json.dumps({"answers": answers, "tokens_in": tokens_in,
                                            "tokens_out": tokens_out}) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
