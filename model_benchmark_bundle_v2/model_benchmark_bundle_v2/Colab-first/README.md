# Colab-first track

Recommended sequence:
1. **Nemotron E4B** — baseline, should fit typical 16GB T4/L4 allocations.
2. **Underdog Saluki 27B IQ2** — try when 12GB+ GPU memory and sufficient RAM is available.
3. **Qwen Super Adapter 27B Q5** — requires 24GB+ aggregate GPU memory, preferably A100 40/80GB.
4. **Flint IQ3** — optional high-memory run; guard requires 22GB aggregate.

The folder still contains all six notebooks: each is protected by its own memory gate and can be run on Colab if hardware permits. A notebook will not begin downloading weights if the gate fails.
