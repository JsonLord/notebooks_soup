# Cross-Platform Model Benchmark Bundle v2

This bundle is organized into **Colab-first** and **Kaggle-first** tracks. Every model notebook runs the same test harness and same prompt IDs, so you can compare outputs side-by-side rather than testing each model with a different set of tasks.

## Platform folders
- `Colab-first/` — notebooks for all models; recommended order is E4B → Saluki → Qwen → Flint IQ3 if the assigned GPU passes the guard.
- `Kaggle-first/` — notebooks for all models; recommended order is Flint IQ3 → Nemotron 74B → Flint abliterated, plus smaller controls.

Every notebook:
1. writes the shared test assets,
2. detects GPU(s) and system RAM,
3. **blocks model download if the model-specific VRAM/RAM threshold is not met**,
4. builds llama.cpp CUDA,
5. downloads only the selected model file(s),
6. starts an OpenAI-compatible llama-server,
7. runs the identical benchmark and stress test.

The GPU guard checks aggregate VRAM for multi-GPU feasibility. This is not a guarantee that split inference will work: model placement, CUDA/runtime compatibility, fragmentation, and context/KV cache still matter.

## Models / minimum gates
| Model | Quant | Approx minimum aggregate VRAM | System RAM | Best initial platform |
|---|---|---:|---:|---|
| Nemotron E4B | Q4_K_M | 7 GB | 12 GB | Colab |
| Underdog Saluki 27B | IQ2-mix | 12 GB | 20 GB | Colab |
| Qwen Super Adapter 27B | Q5_K_M | 24 GB | 32 GB | Colab A100 / Kaggle multi-GPU |
| Flint 40B-A2.5B | IQ3_S | 22 GB | 32 GB | Kaggle dual-GPU / high-memory |
| Flint abliterated | Q4_K_M | 32 GB | 40 GB | Kaggle high-memory |
| Nemotron 74B-A9B | 24GB quant | 36 GB | 48 GB | Kaggle multi-GPU |

Thresholds are conservative estimates, not vendor guarantees. If a guard blocks a model, do not bypass it unless you understand the memory risk. It intentionally checks before download.

## Identical test suite
- Agentic tool calling: calculator, search/open policy, task dependency sequence, recovery
- Research/RAG: synthetic Greyhaven retrieval, citation/source-grounding and evidence-vs-inference
- Creative writing: literary fantasy, dialogue-only, continuity constraints, medieval battle aftermath, gothic horror, absurdist comedy, sci-fi, style-range, morally complex surgeon, original myth
- Creative diversity: same prompt repeated five times, designed to compare premise, imagery, plot, voice and endings
- Useful assistance: time planning, coding/JSONL, uncertainty reasoning
- Long-context recall: fact retrieval from two-project dossier
- Mixed concurrency stress: tool-ish/research, creativity and assistance prompts

All outputs are saved as JSONL with case IDs and variant numbers. Use `compare_outputs.py` to create a long side-by-side report from result files, and `diversity_analysis.py` for lexical diversity proxies.

## Platform notes
- Colab Pro GPU allocation is not guaranteed. Check the runtime accelerator before starting.
- Kaggle GPU allocation varies by session. Dual GPU memory is not equivalent to one GPU, but llama.cpp layer splitting may distribute weights.
- Context is intentionally 8K for the standardized comparison. If a model needs smaller context, note it and rerun all models at the same context for a fair subset comparison.
- A model may pass memory gate but still fail load due to CUDA backend support, quant support, chat-template compatibility, or fragmented VRAM.
- Model cards and license terms apply. Saluki's model card lists CC BY-NC 4.0.

## Recommended workflow
1. Start with E4B on Colab to validate the environment.
2. Run Saluki on Colab; then Qwen only if A100/high-memory is available.
3. Run Flint IQ3 on Kaggle if the guard passes.
4. Run Nemotron 74B and abliterated Flint only on the most capable session.
5. Run all creative prompts for every model; do not cherry-pick.
6. Use the manual scorecard for quality. Automated diversity proxies are diagnostic only.
7. Compare same prompt IDs with `compare_outputs.py`.

## Shared scripts
- `prompts.json`
- `benchmark.py`
- `gpu_guard.py`
- `stress.py`
- `diversity_analysis.py`
- `compare_outputs.py`
- `scorecard.md`
