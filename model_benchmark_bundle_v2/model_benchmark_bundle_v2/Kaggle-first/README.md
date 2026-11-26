# Kaggle-first track

Recommended sequence:
1. **Flint 40B IQ3_S** — MoE/quality versus memory test; guard requires 22GB aggregate.
2. **Nemotron 74B-A9B** — only when session GPU memory totals at least 32GB and RAM at least 48GB.
3. **Flint Abliterated Q4_K_M** — refusal/creative comparison; gate requires 30GB aggregate.
4. Run E4B and Saluki as controls if useful.

All six model notebooks are included. The notebook detects the session's hardware and refuses to download the checkpoint if it fails the model-specific memory gate. Aggregate VRAM on multiple GPUs is a feasibility check, not a guarantee of split inference.
