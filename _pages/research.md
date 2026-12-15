---
layout: page
permalink: /research/
title: research
description: An overview of my research areas, from optimization and computer vision to LLMs for hardware design and reinforcement learning for AI agents.
nav: true
nav_order: 2
toc:
  sidebar: left
---

My research started with optimization and computer vision in 2019. It then moved to production ML systems, to LLMs for hardware design, and to reinforcement learning (RL) and post-training for AI agents. This page explains each area in plain words. The [publications](/publications/) page has the full list, and the [projects](/projects/) and [repositories](/repositories/) pages have the code.

For each paper, I say whether I am the first author or a coauthor. The numbers come from the abstract of the paper, and I name the metric and the baseline.

## Reinforcement learning, post-training and agents

This is my main research interest now. My recent work trains a small language model agent to learn from a large teacher model and to ask the teacher for help only at risky steps ([R2V Agent](/rl-post-training/#r2v-agent), first author, arXiv 2026). I also proposed a trajectory-level GSPO objective and other fixes to the open-source RL library [SkyRL](/rl-post-training/#skyrl). The [RL & post-training](/rl-post-training/) page describes this work and my earlier multi-agent RL projects.

## LLMs for hardware design (2024–2026)

I did this work at NYU Tandon with Prof. Siddharth Garg, Prof. Ramesh Karri and their groups.

### VeriLoC

[VeriLoC: Line-of-Code Level Prediction of Hardware Design Quality from Verilog Code](https://proceedings.neurips.cc/paper_files/paper/2025/hash/141ad4ee52ba0b1db87483cb8f173c4e-Abstract-Conference.html). NeurIPS 2025, first author. [arXiv](https://arxiv.org/abs/2506.07239), [code](https://github.com/ML4EDA/VeriLoC).

Chip designers write hardware in Verilog. Slow design tools tell them later whether the design meets its timing and whether its wires can be routed without congestion. VeriLoC asks: can we predict these problems directly from the Verilog code, and can we point to the lines of code that cause them? Earlier methods predicted quality for a whole module and did not look at single lines.

VeriLoC gets embeddings for each line and each module from a Verilog code-generation LLM. It then trains classifiers and regressors on these embeddings. The paper reports F1 scores of 0.86 to 0.95 for line-level congestion and timing prediction. It also reduces the mean average percentage error from 14% to 18% (earlier state-of-the-art methods) to 4%.

My M.S. thesis continues this work: "Early Stage Line Level Quality-of-Results Estimation from RTL Using Hardware-Specialized LLMs" (NYU Tandon, 2026).

### Other papers in this area

In these papers, I am a coauthor. The first author led each project.

- [TrojanLoC](https://research.tue.nl/p/en/research-outputs/trojanloc-llm-based-framework-for-rtl-trojan-localization-and-cla) (ICCAD 2026, accepted): uses LLMs to find and classify hardware Trojans in RTL code.
- [VeriDispatcher](https://arxiv.org/abs/2511.22749) (arXiv 2025): predicts how hard an RTL generation task is for each of 10 LLMs before inference, then sends the task only to suitable models. On RTLLM, it improves accuracy by up to 18% while it uses only 40% of the commercial model calls. On VerilogEval, it keeps the accuracy and uses 25% fewer commercial calls.
- [PrefixLLM](https://arxiv.org/abs/2412.02594) (arXiv 2024): turns prefix circuit synthesis into structured text generation. Compared with the state of the art, it reduces circuit area by 3.70% under the same delay limit.

## Optimization and robust computer vision (2019–2021)

### Low-rank plus sparse matrix decomposition

[Iteratively Reweighted Minimax-Concave Penalty Minimization for Accurate Low-rank Plus Sparse Matrix Decomposition](https://doi.org/10.1109/TPAMI.2021.3122259). Praveen Kumar Pokala, Raghu Vamshi Hemadri and Chandra Sekhar Seelamantula. IEEE Transactions on Pattern Analysis and Machine Intelligence, 44(12), 2022. Published online in October 2021. I am the second author. The work began during my 2019 research internship at IISc Bangalore.

Many problems split a data matrix into a low-rank part and a sparse part. For example, in a video, the background is low rank and the moving objects are sparse. The usual method uses convex penalties (the nuclear norm and the $$\ell_1$$ norm). These penalties are easy to optimize, but they shrink large values and so bias the result. The paper uses non-convex penalties instead: a weighted minimax-concave penalty for the sparse part and a weighted matrix gamma norm for the low-rank part. Each penalty has an equivalent form that lets the algorithm update its weights in each iteration. The paper also analyzes the convergence of the algorithm.

This is not RL work. But it trained me to design objectives and to analyze how an optimization algorithm behaves. I use these skills when I work on training objectives today.

### Other early papers

- [Face recognition under low light and occlusion](https://doi.org/10.1109/CONIT51480.2021.9498351) (CONIT 2021, coauthor): compares two low-rank recovery methods, RPCA and WSNM, on face images with poor light and occlusion. [arXiv preprint, 2020](https://arxiv.org/abs/2007.12362).
- [Jaya algorithm based intelligent color reduction](https://doi.org/10.1007/978-981-13-8196-6_18) (Springer, 2020, first author): combines the Jaya optimization algorithm with K-means clustering to reduce the number of colors in an image.
- [Attendance management system](https://doi.org/10.1109/ICCCI50826.2021.9402659) (ICCCI 2021, coauthor): face recognition for classroom attendance.

The NIT Warangal ECE department listed the TPAMI paper and the CONIT paper under "Best student papers and other achievements" in its academic reports. The [honors](/honors/#research-recognition) page links to these reports.

## AI for social impact (2019–2022)

### CENSER

[ChildrEN SafEty and Rescue (CENSER) System for Trafficked Children from Brothels in India](https://doi.org/10.1609/aaai.v36i11.21449). Raghu Vamshi Hemadri, Amarjot Singh and Ajeet Singh. AAAI 2022, Special Track on AI for Social Impact. First author. [Code](https://github.com/RaghuHemadri/CENSER).

I did this work as a part-time machine learning researcher at Skylark Labs. The nonprofit Guria works to find trafficked children. CENSER encodes a child's photo with a memory-augmented ScatterNet-ResNet hybrid network. It then searches three databases to help establish the child's identity: photos at different ages, photos of family members (kinship) and sketches. The system also predicts whether a person is a minor. The paper reports that Guria used the system.

This site shows no images or case data of children.

## Generative models for communication (2020–2024)

### AEVBComm

[AEVBComm: an intelligent communication system based on β-VAE](https://doi.org/10.1007/s40012-024-00401-9). CSI Transactions on ICT, 12(4), 2024. First author, with Akshay Rayaluru, Rahul Jashvantbhai Pandya and Sridhar Iyer. An earlier version is on [arXiv (2020)](https://arxiv.org/abs/2005.09391). [Code](https://github.com/RaghuHemadri/AEVBComm).

A communication system has a transmitter that encodes and modulates a message and a receiver that decodes it. AEVBComm learns both ends together as a convolutional variational autoencoder (VAE) with an adjustable β term. The paper reports that the continuous latent space of the VAE gives a lower block error rate than a standard autoencoder and traditional methods, and that a larger latent space lowers the error further, in normal and noisy channels.

## Inventions

### Code-derived patterns for log anomaly detection

[US 2025/0291700 A1](https://patents.google.com/patent/US20250291700A1/en): "Detecting anomalies in log messages using code-derived message patterns to guide structured message classification." Raghu Vamshi Hemadri (first-listed inventor), Arjun Upadhyay, Girish Adiga Sathyanarayana, Sandesh Rao and Angelo Pruscino. Assignee: Oracle International Corporation. Filed March 18, 2024. Published September 18, 2025. This is a published patent application, not a granted patent.

Log messages alone often do not tell a system which messages are normal. The invention uses the source code that writes each type of log message. From that code, it derives message patterns. A pattern-matching model and an anomaly detection model learn from past log messages, feedback on them, and these code-derived patterns. When a new message arrives, the system matches it to a pattern and uses the match to decide whether to raise an anomaly alert.
