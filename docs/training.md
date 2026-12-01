# Training

## Feedback and training

- Under each answer: **Helpful**, or **Not helpful** with an optional correction. **Clear** removes feedback.
- A correction is classified by grounding: the share of its content words found in the sources the model saw.
  - `style` (grounded, score ≥ 0.5): used to train the adapter. It teaches phrasing and grounding.
  - `knowledge` (not in the sources): indexed as a retrieval document under the built-in source
    **User corrections**. It is never trained on, so facts come from retrieval, not from the weights.
  - `unknown` (fewer than 5 content words left after removing the question's words): saved, not trained.
- Thumbs-up answers are used as training targets, capped at one per correction. Thumbs-down without a correction
  is never used.

### Training

- **Train adapter** needs at least 15 style corrections and 25 examples. These thresholds are in `config.yaml`.
- Chat pauses (HTTP 423) while training runs. Indexing and training never run together.
- Training also adds refusal examples (same question, unrelated sources, target "not found") and the base
  model's own answers to up to 8 of your prompts, so the adapter keeps base behaviour where you gave no correction.
- Every fifth correction is held out. The adapter is scored against the base model on held-out corrections
  the base model gets wrong.
- An adapter is marked **ready** only if all three checks pass:
  1. Its best validation loss is at least 3% below the base model's.
  2. A quality probe passes (four held-out prompts; non-empty greedy answers, no heavy repetition).
  3. The held-out check passes, or reports no signal.

  These are checks, not measures of answer quality. Read the answers before relying on an adapter.
- Activate an adapter from the Training panel. `v000` is the base model. Activation reloads the model.
  Adapters trained for a different base model are refused.
