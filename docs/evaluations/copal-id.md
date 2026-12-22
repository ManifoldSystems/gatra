# COPAL-ID evaluation

[COPAL-ID](https://huggingface.co/datasets/haryoaw/COPAL) (CC-BY-SA-4.0) tests
Indonesian causal commonsense with local cultural context. Upstream ships only
`test` (559 items) and `test_colloquial` (the same items rewritten in informal
Jakarta-style Indonesian), so it is an evaluation set only and must never enter
training or validation bins.

`scripts/evaluate_copal.py` downloads both CSVs at a pinned revision into the
Git-ignored `data/raw/copal/` and checks their sha256 before scoring. Each item
becomes `<premise> karena` (cause) or `<premise> maka` (effect), following the
XCOPA-id prompt in lm-evaluation-harness. The script scores both choices by the
log-probability of their tokens and reports:

- `acc`: higher summed log-probability wins.
- `acc_norm`: higher log-probability per UTF-8 byte of the choice wins.

Metrics are reported for all items, cause/effect, and the upstream
Terminology/Culture/Language labels. Chance is 50%. A smoke run with an
untrained 256-byte checkpoint scored 49–55%, as expected.

```bash
uv run python scripts/evaluate_copal.py \
  --checkpoints checkpoints/<run>/latest.pt --out docs/evaluations/copal-id/<run>
```

No trained checkpoint has been scored yet. Checkpoints live on the server.
