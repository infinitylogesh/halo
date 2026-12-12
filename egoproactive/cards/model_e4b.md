---
base_model: google/gemma-4-E4B-it
library_name: peft
license: gemma
tags: [lora, egocentric, proactive-assistant, halo-competition]
---
# Gemma 4 E4B, EgoProactive coach (LoRA)

Made for the **White Circle Halo Competition** (track `ft-gemma`), trained with
[Halo](https://github.com/whitecircle/halo).

A LoRA adapter (r=32, attention and MLP projections of the language model) for `google/gemma-4-E4B-it`.
At each decision the model sees the last 8 frames of a first-person video, the person's request and what was
seen and said so far, and answers in three lines:

```
$see$<what the user is doing now>
$check$<followed | underway | moved on | not yet | not followed | all done | nothing pending>: <why>
$silent$   or   $interrupt$<the next instruction>
```

## Training

LoRA SFT with Halo, 544 steps of 16 rows on one H100, on 12,233 rows built from the 628 training videos of the
`egoproactive` part of `facebook/wearable-ai`. Config: `egoproactive/configs/sft-gemma4-e4b-ep-lora-v8.yaml`
in the submission repository.

## Results

60 held-out videos, 884 decisions, macro F1 of speak/silent, mean of seeds 0 to 2, temperature 0.

| Protocol | Base | This adapter |
|---|---|---|
| Benchmark protocol (the reference coach's earlier lines as history) | 0.480 | 0.680 |
| Free run (the model's own earlier lines as history) | 0.469 | 0.612 |

## Use

Serve with vLLM (`--enable-lora --lora-modules ep=<this repo>`), or score it with `egoproactive/score.py`.

## Limits

It scores only when to speak; in a free run the line names the same step as the reference coach in a small share
of cases. It sometimes misnames objects, and it was trained and tested on one source of videos. The training data
is CC-BY-NC-4.0.

The untrained E4B writes a malformed answer at about three quarters of the decisions; those count as wrong, as in the benchmark's own scoring.
