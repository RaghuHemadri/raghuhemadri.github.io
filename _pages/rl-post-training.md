---
layout: page
permalink: /rl-post-training/
title: rl & post-training
description: My work on reinforcement learning, LLM post-training and AI agents, with links to the papers, code and pull requests.
nav: true
nav_order: 1
toc:
  sidebar: left
---

This page collects my work on reinforcement learning (RL), LLM post-training and AI agents. For each item, it tells what problem I worked on, what I built, and where you can see the paper or the code. A "preprint" is not peer reviewed yet. An "open pull request" is not merged yet.

My job at Microsoft is on AI infrastructure, not on model post-training. The work on this page is my own research and open-source work.

## Where to see each skill

| Skill                                         | Where to see it                                                                                                |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Learning from teacher trajectories, DPO       | [R2V Agent](#r2v-agent)                                                                                        |
| Risk-aware decisions and calibration          | [R2V Agent](#r2v-agent) (step-level router)                                                                    |
| RL objectives in distributed training (FSDP)  | [SkyRL #2409](#trajectory-level-gspo-2409)                                                                     |
| Correct batching and inference for RL systems | [SkyRL #2407, #2408, #2430](#other-skyrl-pull-requests)                                                        |
| GRPO training of LLMs                         | [GRPO for IBM Granite](#grpo-for-ibm-granite-2025), [WatchDog](#watchdog-rl-environment-for-ai-oversight-2026) |
| Multi-agent RL                                | [Multi-agent RL with MIT collaborators](#multi-agent-rl-with-mit-collaborators-2022-and-20242025)              |
| Mathematical optimization                     | [IEEE TPAMI paper](/research/#optimization-and-robust-computer-vision-20192021)                                |

## Learning algorithms

### R2V Agent

[R2V Agent: Teaching SLMs When to Ask for Help](https://arxiv.org/abs/2605.16604). Raghu Vamshi Hemadri (first author) and 7 coauthors. arXiv preprint, May 2026. Not peer reviewed yet. [Research code](https://github.com/RaghuHemadri/risk-routing-verifier-objective).

The question. A small language model (SLM) is cheap, but it fails more often than a large model. A large model is reliable, but each call costs more. Can an agent use the small model for most steps and call the large model only at the steps where the small model is likely to fail?

Why earlier methods fall short. Most LLM cascades choose one model for the whole task before the task starts. But in an interactive task, difficulty changes in the middle: a tool call fails, an observation is cut short, or small errors add up. A decision made before the task starts cannot see these changes.

What we built. R2V has four parts: a small student policy, a larger teacher LLM, a process verifier that scores candidate actions at each step, and a router that decides at each step whether to ask the teacher. We train the parts in this order:

1. Behavioral cloning: the student learns from teacher trajectories.
2. Verifier-guided Direct Preference Optimization (DPO) with consistency regularization: the verifier ranks candidate actions, and the student learns from these preference pairs.
3. Router training: we freeze the student and train the router on the student's remaining failures. The router predicts the probability of failure at each step. We calibrate this probability with the Brier score. The training objective uses Conditional Value-at-Risk (CVaR), so it penalizes the worst failures across perturbation seeds and not only the average failure.

R2V trains the student offline (behavioral cloning and DPO). It is not on-policy RL. The router is the main contribution of the paper.

Results. These numbers are from the abstract of arXiv version 1. The paper tests four SLM backbones on three benchmarks.

| Benchmark     | Result with R2V                                                               |
| ------------- | ----------------------------------------------------------------------------- |
| HumanEval+    | 94.3% success, with 0.60% of decisions sent to the teacher LLM                |
| TextWorld     | 98.2% success at 41.7% escalation, up from 64.6% with the small model alone   |
| TerminalBench | 93.3% success with 33.9% LLM calls, about half the cost of a heuristic router |

## Training systems

### SkyRL

[SkyRL](https://github.com/skyrl-project/SkyRL) is an open-source library for RL training of LLMs. In October 2026, I opened four pull requests. All four are open drafts. The maintainers have not reviewed or merged them yet.

#### Trajectory-level GSPO (#2409)

[Pull request #2409](https://github.com/skyrl-project/SkyRL/pull/2409): an opt-in trajectory-level importance ratio for Group Sequence Policy Optimization (GSPO) in step-wise training.

The problem. GSPO uses one importance ratio per sequence. SkyRL computes it as the length-normalized log ratio of one training row:

$$
\log s_i = \frac{\sum_t m_{i,t}\,\big(\log \pi_\theta(y_{i,t}) - \log \pi_{\text{old}}(y_{i,t})\big)}{\sum_t m_{i,t}}
$$

Here $$m_{i,t}$$ is the loss mask. In step-wise training, each turn of a multi-turn trajectory is its own row. So the ratio and the clipping decision are per turn, not per trajectory.

The change. With the new setting `gspo_ratio_level=trajectory`, each worker first runs a forward pass without gradients over its rows. It sums the masked log-ratio terms and the mask over all turns of each trajectory, and it adds these sums across the data-parallel group. Every turn then uses the ratio of its whole trajectory:

$$
\log s_\tau = \frac{\sum_{k \in \tau} \sum_t m_{k,t}\,\big(\log \pi_\theta(y_{k,t}) - \log \pi_{\text{old}}(y_{k,t})\big)}{\sum_{k \in \tau} \sum_t m_{k,t}}
$$

Why the result is exact. GSPO uses the sequence ratio only as a value without a gradient, and the parameters do not change inside a mini-batch. So the extra pass gives the same value as one forward pass over the whole trajectory.

Tests. The pull request adds CPU tests. They show that the new mode gives the same per-token ratios, clip masks, losses and gradients as sequence-level GSPO on the merged conversation. They also test that row order, micro-batch splits, padding rows and two simulated data-parallel ranks do not change the result. A golden test pins the default behavior. A GPU test is included but not run yet.

Limits. The change works with FSDP only. Megatron is not supported yet. The cost of the extra forward pass is not measured yet.

#### Other SkyRL pull requests

- [#2407](https://github.com/skyrl-project/SkyRL/pull/2407): the loss-path forward pass now obeys the token budget per micro-batch (`max_tokens_per_microbatch`) on FSDP and Megatron workers, and it puts the outputs back in input order. The CPU tests failed before the change and pass after it. A mutation test caught 4 of 4 injected bugs.
- [#2408](https://github.com/skyrl-project/SkyRL/pull/2408): keeps the vLLM prefix cache separate for each policy weight version, so a request cannot reuse cached values that were computed with old weights. GPU validation is not done yet.
- [#2430](https://github.com/skyrl-project/SkyRL/pull/2430): gives each ragged batch field its own padding rule. A padded row then stays consistent with its own loss mask, and image inputs still work.

## Agents and environments

### WatchDog: RL environment for AI oversight (2026)

[WatchDog](https://github.com/RaghuHemadri/openenv_hack) is an RL environment that trains an agent to find errors, lies and misdirection in multi-agent conversations. It is built on [OpenEnv](https://github.com/meta-pytorch/OpenEnv) for the OpenEnv hackathon. The repository has a notebook that trains Qwen3-8B with GRPO and LoRA, and the evaluation plots.

### GRPO for IBM Granite (2025)

[This project](https://github.com/RaghuHemadri/sft_grpo_custom_dataset) trains IBM Granite 3.1 2B with Group Relative Policy Optimization (GRPO) on GSM8K (math) and RAGBench (question answering). It uses rule-based rewards for answer format and correctness, DeepSpeed ZeRO-3 and vLLM for generation.

### Groundhog: a computer-use agent team (2026)

[Groundhog](https://github.com/RaghuHemadri/recursive_agents_hack) is a hackathon project. A team of NVIDIA Nemotron agents operates the Azure portal from screenshots and text. The team keeps a shared playbook and edits its own harness as it works.

## Earlier work

I worked on RL before the LLM era. These projects are my early hands-on RL work.

### Multi-agent RL with MIT collaborators (2022 and 2024–2025)

In 2022, I worked with researchers at MIT on cooperative multi-agent RL in the Multi-Agent Particle Environment. I added a context-conditioned reparameterization and a modified policy loss on top of MAPPO baselines. The code is in [MPE-PPO](https://github.com/RaghuHemadri/MPE-PPO). In 2024–2025, I worked with MIT researchers again, on LLMs and vision-language models for multi-agent RL. This work is not published.

### Smaller RL projects (2021–2022)

- [Social Neuro RL](https://github.com/RaghuHemadri/Social-Neuro-RL-using-Unity-environments): multi-agent Unity environments and a Q-learning baseline.
- [Reinforcement Learning with Unity](https://github.com/RaghuHemadri/Reinforcement-Learning-with-Unity): agents trained with Unity ML-Agents.
- [Stock trading with RL](https://github.com/RaghuHemadri/Stock-Trading-using-RL): an experiment with RL agents on historical price data. It makes no claim about real returns.
- Reading lists: [multi-agent RL papers](https://github.com/RaghuHemadri/Multi-Agent-Reinforcement-Learning-Survey-Papers) and [RL resources](https://github.com/RaghuHemadri/Reinforcement-Learning-Reading-List).
- I completed the Udacity Deep Reinforcement Learning Nanodegree.

## What I am exploring now

These are interests, not finished results: reward and verifier design, RL with verifiable rewards (RLVR), on-policy distillation, and infrastructure for agent rollouts and evaluation.
