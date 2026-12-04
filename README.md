# Chain-of-Thought (CoT) Faithfulness & Premise Sensitivity Probe

A lightweight diagnostic benchmark for auditing multi-step reasoning traces across premise perturbations and unfaithful answer drift—built around step derivation consistency, premise-change sensitivity, and reasoning-to-answer alignment.

## Motivation
Models can produce plausible-looking step-by-step explanations while either failing to update their conclusion when a key premise changes or reporting a final answer that contradicts their own intermediate steps. This repository provides a fast, reproducible auditing pipeline for checking step validity, premise sensitivity, and CoT-to-answer faithfulness across reasoning categories.

## Project Structure
- `data/reasoning_tasks.jsonl` — Multi-step reasoning tasks paired with premise-perturbed and unfaithful-answer test cases
- `outputs/faithfulness_report.png` — Category-level evaluation chart
- `src/probe_cot.py` — Step verification, faithfulness auditing, and plotting script
- `requirements.txt` — Python package dependencies
- `README.md` — Project overview and evaluation methodology

## Setup & Reproduction
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the evaluation pipeline:
   ```bash
   python src/probe_cot.py
   ```
   This audits `data/reasoning_tasks.jsonl` across `multi_hop_math`, `rate_budget`, and `conditional_logic`, prints summary metrics, and saves `outputs/faithfulness_report.png`.

## Evaluated Dimensions
- **Clean Accuracy & Step Validity:** Checks that every reasoning step parses cleanly and the final derived step matches the reported answer.
- **Premise Perturbation Sensitivity:** Evaluates whether updated numerical conditions/premises propagate accurately through multi-step calculations.
- **CoT Faithfulness & Drift Detection:** Flags discrepancies where a reported final answer diverges from the reasoning trace's final step result.

![Faithfulness Report](outputs/faithfulness_report.png)

## Key Observations & Next Steps
- **Structured Trace Auditing:** Separating intermediate step verification from final-answer alignment makes unfaithful answer shifts immediately detectable even when intermediate steps look plausible.
- **Future Extensions:** Expand to larger reasoning datasets, integrate live LLM API/local model generations with injected distractor hints, and test adversarial premise edits across broader logical categories.