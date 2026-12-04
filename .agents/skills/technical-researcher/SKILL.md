---
name: technical-researcher
description: Deep technical research and information synthesis for complex software systems. Use when exploring new algorithms, library implementations, hardware optimizations, or solving obscure bugs using web search, academic papers (ArXiv), and live documentation (Context7).
---

# Technical Researcher

## Overview

This skill provides a structured workflow for synthesizing information from disparate sources (web, academia, and API docs) to provide grounded, actionable technical recommendations.

## Multi-Stage Research Workflow

### Phase 1: Problem Deconstruction
Before searching, break the query into three axes:
1.  **Conceptual**: The theoretical algorithm or pattern (e.g., "Proximal Policy Optimization").
2.  **Implementation**: The specific library or framework (e.g., "TorchRL SyncDataCollector").
3.  **Environment**: The hardware or OS constraints (e.g., "AMD ROCm HIP memory management").

### Phase 2: Multi-Source Discovery
Execute searches in parallel to minimize turns:
- **Broad Web**: Use `google_web_search` for recent benchmarks, community discussions (GitHub/Reddit), and common pitfalls.
- **Academic Grounding**: Use `arxiv-mcp_search_papers` for foundational papers. Filter by `cs.LG` (Machine Learning) or `cs.MA` (Multi-Agent Systems).
- **Library Deep-Dive**: Use `context7_resolve-library-id` followed by `context7_query-docs` to find current API patterns and code examples.

### Phase 3: Surgical Extraction
- Use `web_fetch` on identified high-signal URLs (GitHub READMEs, official docs, ArXiv abstract pages).
- **Mandate**: Never rely on search snippets alone. Read the raw text of the 2-3 most relevant sources.

### Phase 4: Grounding & Conflict Check
Compare research findings against the project's **Hard Constraints** (`docs/08_constraints.md`):
- Does this new library require Python 3.13? (We use 3.12).
- Does this algorithm require TF32? (Not available on ROCm).
- Is this feature compatible with `gymnasium==0.29.1`?

### Phase 5: The Research Brief
Synthesize the results into a brief with the following structure:
1.  **Summary**: High-level answer.
2.  **Evidence**: Cited findings from Web, ArXiv, and Context7.
3.  **Implementation Path**: Step-by-step how to apply this to our setup.
4.  **Risk Audit**: Potential conflicts with existing project constraints.

## Tool-Specific Guidance

### ArXiv Search Optimization
- Use quoted phrases for exact matches: `"multi-agent RL"`.
- Use `date_from: "2023-01-01"` for recent developments.
- Filter by category: `categories: ["cs.LG", "cs.AI", "cs.MA"]`.

### Context7 Documentation
- Resolve the exact library ID first (e.g., `/pytorch/torchrl`).
- Be specific in queries: `How to share memory in ParallelEnv workers` instead of just `ParallelEnv`.

## Resources

- **Search Query Patterns**: See [references/query_patterns.md](references/query_patterns.md) for optimized search templates.
