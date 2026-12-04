---
name: doc-updater
description: Specialized guidance for maintaining documentation integrity and synchronization. Use when updating design docs, diagrams, constraints, or roadmaps in the 'docs/' directory to ensure cross-file consistency.
---

# Documentation Updater

## Overview

This skill ensures that the platform's documentation remains a synchronized "Source of Truth". It prevents technical contradictions between layers and ensures diagrams, constraints, and roadmaps are always current.

## Core Procedures

### 1. The Ripple Effect (Cross-File Sync)
Whenever a technical decision changes (e.g., port numbers, IPC mechanism, algorithms), you MUST check and update the following files in order:
1.  **Primary Design**: The specific layer doc (e.g., `04_environment_layer.md`).
2.  **Infrastructure**: `02_docker_infrastructure.md` (Compose, volumes, ports).
3.  **Diagrams**: Mermaid diagrams in `01_architecture_overview.md` and `07_data_flow.md`.
4.  **Constraints**: `08_constraints.md` (Decision logs and hard limits).
5.  **Roadmap**: `09_roadmap.md` (Update tasks and sprint goals).

### 2. Diagram Standards
- Use **Mermaid** syntax only.
- Keep diagrams simple; focus on data direction and process boundaries.
- Ensure component names match the directory structure (e.g., `nautilus_layer/actor.py`).

### 3. Constraint Preservation
- Never delete a Hard Constraint without documenting the rationale in the Decision Log (ADR).
- Use 🔴 (Hard), 🟡 (Operational), and 🟢 (Known Risk) emoji tags for clarity.

## Consistency Checklist

- [ ] Do the ports in `docker-compose.yml` match `docs/02` and `docs/04`?
- [ ] Is the PyTorch device string consistent across all files (`torch.device("cuda")`)?
- [ ] Does the `README.md` Document Map accurately reflect all files in `docs/`?
- [ ] Are all ADR numbers sequential and unique?

## Resources

- **Consistency Map**: See [references/consistency_map.md](references/consistency_map.md) for a dependency graph of documentation files.
