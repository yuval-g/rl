# Documentation Consistency Map

This map shows which files must be reviewed when a specific architectural component is modified.

| Component Change | Files to Update |
| :--- | :--- |
| **Bridge Protocol** (TCP/UDS/gRPC) | `04_env` (Primary), `02_docker`, `01_arch` (Diagram), `08_constraints`, `09_roadmap` |
| **Scaling Swarm** (Agent count) | `03_nautilus`, `02_docker` (ulimits), `06_obs` (Logging strategy), `08_constraints` |
| **PPO Algorithm** (On/Off-policy) | `05_torchrl` (Primary), `07_data_flow` (Sequence), `08_constraints` |
| **Hardware/GPU** (ROCm/CUDA) | `02_docker`, `05_torchrl` (Precision), `08_constraints` |
| **Observability** (MLflow/Postgres) | `06_obs` (Primary), `02_docker`, `08_constraints` |
| **New Pluggable** (Reward/Feature) | `04_env`, `README.md`, `.gemini/GEMINI.md` |

## Hierarchy of Truth
1.  **GEMINI.md**: Global mandates.
2.  **docs/08_constraints.md**: Technical boundaries.
3.  **docs/01-07**: Detailed layer designs.
4.  **docs/09_roadmap.md**: Execution sequence.
