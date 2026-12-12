---
license: cc-by-nc-4.0
task_categories: [image-text-to-text]
language: [en]
tags: [egocentric, proactive-assistant, halo-competition]
---
# EgoProactive coach: training rows and eval data

Made for the **White Circle Halo Competition** (track `ft-gemma`). It is the data behind a Gemma 4 LoRA that
watches a first-person video and decides, about every 8 seconds, whether to stay silent or say the next step.

Everything here derives from the `egoproactive` part of
[facebook/wearable-ai](https://huggingface.co/datasets/facebook/wearable-ai) (EgoWearBench, CC-BY-NC-4.0), from
the paper "Plan, Watch, Recover" (arXiv 2606.04970). The frames are stills of its videos and the reference lines
are its annotations, so this dataset carries the same licence.

## Contents

| Path | What |
|---|---|
| `ep_chunks.jsonl` | One row per decision of all 700 videos: `video_id`, `chunk`, `start`, `end`, `label` (1: the reference coach speaks), `answer` (its line), `query`, `domain`, `split` |
| `split.json` | The split by video: 628 train, 60 eval, 12 dev. No video is in two splits |
| `frames/<video_id>/NNNNN.jpg` | Frames at 2 per second, 720x960 |
| `narrations/{train,dev,eval}.jsonl` | One sentence per decision on what the person is doing, written by a teacher model from the frames |
| `train/ep_train_r8_ref.jsonl` | 8,931 training rows whose history is the reference coach's lines |
| `train/ep_train_r8_own.jsonl` | 3,302 training rows whose history is an earlier adapter's own free run |

A training row is a chat: a system prompt, a user turn with 8 frames and the text (request, what was seen and
said so far), and the answer in three lines: `$see$<what the user is doing>`, `$check$<status>: <why>`, then
`$silent$` or `$interrupt$<line>`. Image paths are relative to this folder.

## How it was made

Code: the `egoproactive/` folder of the submission repository (`build_rows.py`, `narrate.py`, `label_checks.py`,
`rewrite_lines.py`).

- Narrations: `qwen/qwen4-35b-a3b` through OpenRouter.
- Check labels: `qwen/qwen4-35b-a3b` and `google/gemini-4-hydrogen` through OpenRouter, and `Qwen/Qwen3.8-27B` on Nebius Token Factory.
- The rewording of the coach's lines: `Qwen/Qwen3.8-27B` on Nebius Token Factory.
- The reference decisions (speak or silent, and when) are unchanged from the source annotations.

## Eval

The eval split is the 60 `eval` videos (884 decisions). `egoproactive/score.py` scores a model on it in one
command. Training used only the 628 train videos; the 12 dev videos were used to compare training rounds.

## Limits

The split is our own: the source releases all 700 videos as one validation set. The reworded lines and the check
labels are model-written and were not reviewed by a person one by one.
