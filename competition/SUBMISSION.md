# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, openrouter
- Team lead: @infinitylogesh
- Branch of the public fork that holds the final code: work

## What changed and why

LoRA SFT of Gemma 4 26B-A4B with Halo on EgoProactive (the `egoproactive` part of `facebook/wearable-ai`): a coach
that watches a first-person video and, about every 8 seconds, decides whether to stay silent or say the next step.
At each decision the model sees 8 frames, the request and what was said so far, and answers in three lines: what
the person is doing, how they responded to its last line (followed, underway, moved on, not yet, ...), then
silence or the next instruction. Writing the check before the decision is what keeps it from repeating a step the
person is already doing. Part of the training rows use the model's own earlier lines as history, so it learns to
act on what it said, not only on the reference coach's lines. Everything is in `egoproactive/` (row building,
teacher labels, the eval, the Modal launcher, a live demo); Halo itself is unchanged.

## Result

Macro F1 of the speak/silent decision in a free run (the model sees its own earlier lines), 60 held-out eval
videos, 884 decisions, temperature 0, 8 frames per decision at 720x960, max 192 new tokens, vLLM on one H100.

| | Base Gemma 4 26B-A4B | Round 8 adapter |
|---|---|---|
| Mean of seeds 0, 1, 2 | 0.5082 | 0.5928 |
| Seed 0 | 0.5067 | 0.5967 |
| Seed 1 | 0.5089 | 0.5965 |
| Seed 2 | 0.509 | 0.5852 |

## How to reproduce

```bash
python egoproactive/score.py --data ambient-intelligence-labs/egoproactive-coach-r8 --adapter ambient-intelligence-labs/egoproactive-coach-26b-a4b-lora --mode free --seed 0
```

Drop `--adapter` to score the base Gemma 4 26B-A4B. One GPU (measured on H100), the vLLM build of the Halo image, no token.
Training: `halo launch sft egoproactive/configs/sft-gemma4-26b-a4b-ep-lora-v8.yaml -n 1 --save_steps=100 --eval_steps=250 --max_steps=544`.

## What it builds on

- [facebook/wearable-ai](https://huggingface.co/datasets/facebook/wearable-ai), the `egoproactive` part, and its paper "Plan, Watch, Recover" (arXiv 2606.04970): the videos and the reference coach's lines.
- Kyutai's MIRAGE ([blog](https://kyutai.org/blog/2026-12-08-mirage/), [code](https://github.com/kyutai-labs/mirage)): ideas only, no code or data: scoring the exact moment, an explicit speak/silent token, narrate-then-respond data, history kept as text.
- `google/gemma-4-26B-A4B-it`, the base model.

Writeup: https://huggingface.co/spaces/ambient-intelligence-labs/egoproactive-coach

## Limits

It scores only when to speak; in a free run the spoken line names the same step as the reference coach in a small
share of cases, and the model sometimes misnames objects. Trained and tested on one source of videos; the split by
video is our own. Reworded lines and check labels are model-written and were not reviewed one by one. The data is
CC-BY-NC-4.0.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @infinitylogesh, 2026-12-09
