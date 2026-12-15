---
layout: page
permalink: /repositories/
title: repositories
description: My GitHub repositories and my contributions to other open-source projects.
nav: false
nav_order: 9
---

## Contributions to other projects

- [SkyRL](https://github.com/skyrl-project/SkyRL), 2026. Four open draft pull requests. They are not reviewed or merged yet. [#2409](https://github.com/skyrl-project/SkyRL/pull/2409) adds a trajectory-level GSPO ratio for step-wise training. [#2407](https://github.com/skyrl-project/SkyRL/pull/2407) makes the loss-path forward pass obey the token budget per micro-batch. [#2408](https://github.com/skyrl-project/SkyRL/pull/2408) keeps the prefix cache separate for each weight version. [#2430](https://github.com/skyrl-project/SkyRL/pull/2430) gives each ragged batch field its own padding rule. [Details](/rl-post-training/#skyrl).
- [ML4EDA/VeriLoC](https://github.com/ML4EDA/VeriLoC), 2025. Three merged pull requests for the code of my NeurIPS 2025 paper: [#3](https://github.com/ML4EDA/VeriLoC/pull/3), [#4](https://github.com/ML4EDA/VeriLoC/pull/4) and [#6](https://github.com/ML4EDA/VeriLoC/pull/6).
- [HTIR compiler](https://github.com/subhashkotaru/htir-compiler), 2026. Three merged pull requests that add framework adapters, packaging and a results feature: [#1](https://github.com/subhashkotaru/htir-compiler/pull/1), [#2](https://github.com/subhashkotaru/htir-compiler/pull/2) and [#4](https://github.com/subhashkotaru/htir-compiler/pull/4).
- [AutoResearchClaw issue #68](https://github.com/aiming-lab/AutoResearchClaw/issues/68), 2026. An issue report, not a code change: experiments that an LLM generates fail when a config file or a dependency is missing, so the tool needs better error recovery.

{% if site.data.repositories.github_users %}

## GitHub users

<div class="repositories d-flex flex-wrap flex-md-row flex-column justify-content-between align-items-center">
  {% for user in site.data.repositories.github_users %}
    {% include repository/repo_user.liquid username=user %}
  {% endfor %}
</div>

---

{% if site.repo_trophies.enabled %}
{% for user in site.data.repositories.github_users %}
{% if site.data.repositories.github_users.size > 1 %}

  <h4>{{ user }}</h4>
  {% endif %}
  <div class="repositories d-flex flex-wrap flex-md-row flex-column justify-content-between align-items-center">
  {% include repository/repo_trophies.liquid username=user %}
  </div>

---

{% endfor %}
{% endif %}
{% endif %}

{% if site.data.repositories.github_repos %}

## GitHub Repositories

<div class="repositories d-flex flex-wrap flex-md-row flex-column justify-content-between align-items-center">
  {% for repo in site.data.repositories.github_repos %}
    {% include repository/repo.liquid repository=repo %}
  {% endfor %}
</div>
{% endif %}
