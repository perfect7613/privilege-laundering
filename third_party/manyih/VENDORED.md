# Vendored ManyIH code

Source: https://github.com/JHU-CLSP/ManyIH at commit `3287f82436fff86d7506b7737dbd3b5e2e524d01` (MIT, see `LICENSE`).

Copied unmodified:

- `manyih/__init__.py`
- `manyih/coding/__init__.py`, `evaluate.py`, `eval_utils.py`, `prompts.py`
- `manyih/coding/styles/*.py` (style registry and deterministic checkers)

Not copied: API clients, viewers, evaluator CLI and the bundled data. The MBPP problems are fetched from the same pinned commit by `scripts/fetch_manyih.py` and checked against a SHA-256 hash.

We use the style checkers to grade the code family of the scoped-authority task, and `extract_code_from_response` plus `check_correctness_per_assertion` to grade functional correctness. `eval_utils` executes model-generated code with `exec()`; run code grading only inside the Modal container or another sandbox.
