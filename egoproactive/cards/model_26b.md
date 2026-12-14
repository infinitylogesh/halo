---
base_model: google/gemma-4-26B-A4B-it
license: gemma
pipeline_tag: image-text-to-text
datasets: [ambient-intelligence-labs/egoproactive-coach-r8]
tags: [egocentric, proactive-assistant, halo-competition]
---
# EgoProactive coach, Gemma 4 26B-A4B

Made for the **White Circle Halo Competition** (track `ft-gemma`), trained with
[Halo](https://github.com/whitecircle/halo).

`google/gemma-4-26B-A4B-it` with a LoRA adapter (r=32, attention projections q/k/v/o of the language model)
merged into its weights, so it serves like the base model. At each decision the model sees the last 8 frames of
a first-person video, the person's request and what was seen and said so far, and answers in three lines:

```
$see$<what the user is doing now>
$check$<followed | underway | moved on | not yet | not followed | all done | nothing pending>: <why>
$silent$   or   $interrupt$<the next instruction>
```

## Training

LoRA SFT with Halo, 544 steps of 16 rows on one H100, on 12,233 rows built from the 628 training videos of the
`egoproactive` part of `facebook/wearable-ai`
([ambient-intelligence-labs/egoproactive-coach-r8](https://huggingface.co/datasets/ambient-intelligence-labs/egoproactive-coach-r8)).
Config: `egoproactive/configs/sft-gemma4-26b-a4b-ep-lora-v8.yaml` in the submission repository; the merge is
`egoproactive/merge.py`.

## Results

60 held-out videos, 884 decisions, macro F1 of speak/silent, mean of seeds 0 to 2, temperature 0. Measured with
the adapter served by vLLM before the merge.

| Protocol | Base | This model |
|---|---|---|
| Benchmark protocol (the reference coach's earlier lines as history) | 0.485 | 0.686 |
| Free run (the model's own earlier lines as history) | 0.508 | 0.593 |

## Use

Serve with vLLM (`vllm serve ambient-intelligence-labs/egoproactive-coach-26b-a4b`), or score it with
`python egoproactive/score.py --data ambient-intelligence-labs/egoproactive-coach-r8 --base_model ambient-intelligence-labs/egoproactive-coach-26b-a4b --mode free --seed 0`.

## Limits

It scores only when to speak; in a free run the line names the same step as the reference coach in a small share
of cases. It sometimes misnames objects, and it was trained and tested on one source of videos. The training data
is CC-BY-NC-4.0.
