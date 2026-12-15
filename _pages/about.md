---
layout: about
title: home
title_tag: Raghu Vamshi Hemadri | Reinforcement Learning, LLM Post-training & AI Systems
description: Raghu Vamshi Hemadri is a Senior Software Engineer - ML at Microsoft. His research covers reinforcement learning, LLM post-training, AI agents and ML systems.
permalink: /
subtitle: Senior Software Engineer – ML at Microsoft<br>Reinforcement Learning · LLM Post-training · Agentic AI · ML Systems

profile:
  align: right
  image: prof_pic.jpg
  image_circular: false # crops the image to make it circular
  more_info: >
    <p>San Francisco Bay Area, California</p>
    <p><a href="/cv/">CV</a> · <a href="https://scholar.google.com/citations?user=eb3JyOoAAAAJ">Google Scholar</a> · <a href="https://dblp.org/pid/265/6463.html">DBLP</a></p>
    <p><a href="https://github.com/RaghuHemadri">GitHub</a> · <a href="https://www.linkedin.com/in/raghuhemadri">LinkedIn</a></p>

selected_papers: false # the selected papers are included in the page body below
social: true # includes social icons at the bottom of the page

announcements:
  enabled: true # includes a list of news items
  scrollable: true # adds a vertical scroll bar if there are more than 3 news items
  limit: 6 # leave blank to include all the news in the `_news` folder

latest_posts:
  enabled: true
  scrollable: true # adds a vertical scroll bar if there are more than 3 new posts items
  limit: 3 # leave blank to include all the blog posts
---

I am a Senior Software Engineer – ML at [Microsoft](https://www.microsoft.com/). I work on AI for AI infrastructure, such as AI-assisted kernel authoring and the efficient execution of large models on GPUs and other accelerators.

My research is on reinforcement learning (RL), LLM post-training and reliable AI agents. I want to train agents that make good decisions, check their own actions and run efficiently at scale. In my recent paper, [R2V Agent](/rl-post-training/#r2v-agent), a small language model learns from a large teacher model and asks the teacher for help only at risky steps. I proposed changes to [SkyRL](/rl-post-training/#skyrl), an open-source RL library for LLMs.

I started research before the LLM era. As an undergraduate at NIT Warangal, I worked on non-convex optimization with researchers at IISc Bangalore and on AI for social impact at Skylark Labs. I then spent three years at Oracle, where I built production ML systems for log analysis. In 2026, I received my M.S. in Computer Engineering from NYU Tandon, where Prof. Siddharth Garg advised my research. I worked on AI for chip design at Synopsys and Tesla.

My papers appeared at NeurIPS, AAAI, IEEE TPAMI and other venues. Outside work, I play badminton and follow cricket.

## highlights

- First-author paper at NeurIPS 2025: [VeriLoC](https://proceedings.neurips.cc/paper_files/paper/2025/hash/141ad4ee52ba0b1db87483cb8f173c4e-Abstract-Conference.html).
- First-author paper at AAAI 2022 ([CENSER](https://doi.org/10.1609/aaai.v36i11.21449)) and a paper in IEEE TPAMI ([2022](https://doi.org/10.1109/TPAMI.2021.3122259)).
- [Myron M. Rosenthal Award for Best MS Academic Achievement in Electrical and Computer Engineering](https://engineering.nyu.edu/life-tandon/student-life/commencement/2026/awards), NYU Tandon, 2026, and three named endowment prizes at NIT Warangal, 2021 ([details](/honors/)).
- First-listed inventor on a published U.S. patent application, [US 2025/0291700 A1](https://patents.google.com/patent/US20250291700A1/en) (Oracle, 2025).

## reinforcement learning and post-training

- [R2V Agent](/rl-post-training/#r2v-agent) (2026, arXiv preprint, first author). A small language model (SLM) agent learns from teacher trajectories with behavioral cloning and verifier-guided Direct Preference Optimization (DPO). A calibrated router then decides at each step whether the agent must ask the teacher LLM for help. On HumanEval+, R2V reaches 94.3% success while it sends 0.60% of its decisions to the teacher.
- [SkyRL pull requests](/rl-post-training/#skyrl) (2026, open drafts, not merged yet). I proposed a trajectory-level importance ratio for Group Sequence Policy Optimization (GSPO) in multi-turn training, with tests that show it matches sequence-level GSPO on the full conversation. I also proposed three fixes for batch padding, token-budget micro-batching and the inference prefix cache.
- [Earlier RL work](/rl-post-training/#earlier-work). Multi-agent RL code with MIT collaborators (2022), GRPO training of a 2B-parameter LLM on math and question answering (2025), an RL environment for AI oversight (2026), and Unity ML-Agents projects (2021).

## selected publications

{% include selected_papers.liquid %}

All papers are on the [publications](/publications/) page. The [research](/research/) page explains each research area in plain words.

## research path

| Years           | Role                                                  | Main work                                                             |
| --------------- | ----------------------------------------------------- | --------------------------------------------------------------------- |
| 2026–now        | Senior Software Engineer – ML, Microsoft              | AI for AI infrastructure                                              |
| 2026            | AI Intern, Tesla                                      | AI for chip design                                                    |
| 2025            | Machine Learning Research Intern, Synopsys            | GPU optimization and AI for design verification                       |
| 2024–2026       | M.S. student and research assistant, NYU Tandon       | LLMs for hardware design (NeurIPS 2025)                               |
| 2022, 2024–2025 | Research collaborator, MIT                            | Multi-agent reinforcement learning                                    |
| 2021–2024       | Member of Technical Staff, Oracle                     | Log anomaly detection and engineering automation (patent application) |
| 2019–2021       | Machine Learning Researcher (part-time), Skylark Labs | Face recognition for child rescue (AAAI 2022)                         |
| 2019            | Research Intern, IISc Bangalore                       | Non-convex optimization for matrix recovery (IEEE TPAMI)              |
| 2017–2021       | B.Tech. student, NIT Warangal                         | Electronics and communication engineering                             |

The [experience](/experience/) page gives more detail.

## honors and service

- Myron M. Rosenthal Award for Best MS Academic Achievement in Electrical and Computer Engineering, NYU Tandon, 2026.
- David Chang and Cecilia M. Chang Student Leadership Award, NYU Tandon ECE, 2025.
- Salek Chand Memorial Scholarship, Kalicharan Memorial Scholarship and Chodavarapu Devalsharma Memorial Fund prize, NIT Warangal, 2021.
- Reviewer for NeurIPS 2026 and ICLR 2027.

The [honors and service](/honors/) page has links to the official records.
