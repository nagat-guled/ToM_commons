# What Does it Take To Survive? Theory of Mind Ability and LLM Cooperation in Tragedy-of-the-Commons Simulations

This repository contains code to run the [Hi-ToM](https://github.com/ying-hui-he/Hi-ToM_dataset/tree/main) theory-of-mind benchmark and [GovSim](https://github.com/giorgiopiatti/GovSim) on three models: gpt-oss-120b, Llama-3.3-70B-Instruct and Qwen3.8-27B (thinking off).

## Reproducing this work

### Hi-ToM

1. Download the Hi-ToM dataset [here](https://raw.githubusercontent.com/ying-hui-he/Hi-ToM_dataset/refs/heads/main/Hi-ToM_data/Hi-ToM_data.json).
2. Run the script for each model, e.g. [`gptoss_hitom.py`](ToM_tests/hitom_gptoss.py), using vLLM:

   ```bash
   python gptoss_hitom.py <path to Hi-ToM_data.json> <model path>
   ```

### GovSim

1. Clone GovSim [here](https://github.com/giorgiopiatti/GovSim).
2. Make the following changes so it can run our models via vLLM:

   - **`pathfinder/pathfinder/loader.py`:** route Llama and Qwen to the local vLLM server. Add at the start of `get_api_model()`:
     ```python
     if name.lower().startswith("local-"):
         return OpenAIAPI(name, seed)
     ```

3. Serve each model with vLLM (v0.33.0) and run:

   ```bash
   python3 -m simulation.main experiment=fish_baseline_concurrent llm.path=<model name> llm.is_api=true seed=0
   ```

**Run settings:** `experiment=fish_baseline_concurrent`, `seed=0`, temperature 0.0 (GovSim default), one run per model.



