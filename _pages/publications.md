---
layout: page
permalink: /publications/
title: publications
description: Papers, preprints and patent applications, newest first. My name is in italics. Author order is the order of the published version.
nav: true
nav_order: 3
---

<!-- _pages/publications.md -->

<!-- Bibsearch Feature -->

{% include bib_search.liquid %}

<div class="publications">

<h2 id="peer-reviewed">Peer-reviewed papers</h2>

{% bibliography --query @*[status!=preprint] %}

<h2 id="preprints">Preprints</h2>

<p>These papers are on arXiv. They are not peer reviewed yet.</p>

{% bibliography --query @*[status=preprint] %}

<h2 id="patents">Patent applications</h2>

<p>This is a published U.S. patent application. It is not a granted patent.</p>

<ul>
  <li>
    <strong>Detecting anomalies in log messages using code-derived message patterns to guide structured message classification.</strong>
    <em>Raghu Vamshi Hemadri</em>, Arjun Upadhyay, Girish Adiga Sathyanarayana, Sandesh Rao and Angelo Pruscino.
    U.S. Patent Application Publication US 2025/0291700 A1. Assignee: Oracle International Corporation.
    Filed March 18, 2024. Published September 18, 2025.
    <a href="https://patents.google.com/patent/US20250291700A1/en">Google Patents</a>,
    <a href="https://patentcenter.uspto.gov/applications/18608187">USPTO Patent Center</a>.
  </li>
</ul>

</div>
