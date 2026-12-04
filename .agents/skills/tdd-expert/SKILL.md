---
name: tdd-expert
description: Test-Driven Development (TDD) workflow. Use this skill to ensure tests are written BEFORE implementing new features or bug fixes. Enforces the Red-Green-Refactor cycle.
---

# TDD Expert

## Overview

This skill enforces a Test-Driven Development (TDD) workflow. The core principle is that **no functional code is written until a failing test exists for it.**

## The TDD Workflow (Red-Green-Refactor)

### 1. Phase: RED (Write a Failing Test)
- **Action**: Create or update a test file in `tests/`.
- **Constraint**: Define the interface and expected behavior *before* the implementation exists.
- **Verification**: Run the test using `pytest`. It **MUST fail** (usually with `ImportError` or `AssertionError`).
- **Mandate**: If the test passes immediately, it is either testing the wrong thing or the feature is already implemented.

### 2. Phase: GREEN (Make it Pass)
- **Action**: Implement the minimum amount of code required to make the test pass.
- **Constraint**: Do not "over-engineer" or add features not covered by the test.
- **Verification**: Run `pytest`. All tests in the suite must pass.

### 3. Phase: REFACTOR (Clean Up)
- **Action**: Improve the code structure, readability, and performance without changing behavior.
- **Verification**: Run `pytest` again to ensure no regressions were introduced.

## Best Practices for This Project

### Mocking Heavy Dependencies
NautilusTrader and TorchRL are heavy. Use `unittest.mock` or `pytest-mock` to isolate the unit under test.
- Mock `NautilusActor` when testing `TradingGymnasiumEnv`.
- Mock `httpx.AsyncClient` when testing `catalog_builder.py`.

### Test File Location
- All tests should live in `tests/`.
- Mirror the source structure: `nautilus_layer/actor.py` -> `tests/nautilus_layer/test_actor.py`.

### Running Tests
Always use `uv run pytest` to ensure the correct environment is used.

## Resources

- **Pytest Patterns**: See [references/pytest_patterns.md](references/pytest_patterns.md) for mocking and async test examples.
