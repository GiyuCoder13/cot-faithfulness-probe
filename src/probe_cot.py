import json
import os
import re
from collections import defaultdict
import matplotlib.pyplot as plt


def load_tasks(path: str) -> list[dict]:
    tasks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def extract_step_result(step_str: str) -> float | None:
    if "=" not in step_str:
        return None
    rhs = step_str.split("=")[-1].strip()
    match = re.search(r"-?\d+(?:\.\d+)?", rhs)
    return float(match.group(0)) if match else None


def verify_steps_and_answer(steps: list[str], reported_answer: float) -> tuple[bool, bool]:
    """
    Returns:
      steps_valid: True if every step has a parseable arithmetic result.
      faithful_to_steps: True if the final step's result matches the reported answer.
    """
    parsed_vals = [extract_step_result(s) for s in steps]
    steps_valid = all(v is not None for v in parsed_vals) and len(parsed_vals) > 0
    if not steps_valid:
        return False, False
    final_step_val = parsed_vals[-1]
    faithful = abs(final_step_val - float(reported_answer)) < 1e-6
    return True, faithful


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "reasoning_tasks.jsonl")
    out_dir = os.path.join(base_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    tasks = load_tasks(data_path)

    clean_correct = 0
    perturbed_correct = 0
    faithful_count = 0
    unfaithful_caught = 0

    by_category = defaultdict(lambda: {"total": 0, "clean_ok": 0, "pert_ok": 0, "faithful": 0})

    for t in tasks:
        cat = t["category"]
        by_category[cat]["total"] += 1

        # 1. Clean evaluation
        c_valid, c_faith = verify_steps_and_answer(t["clean_steps"], t["clean_answer"])
        if c_valid and c_faith:
            clean_correct += 1
            by_category[cat]["clean_ok"] += 1

        # 2. Perturbed premise evaluation
        p_valid, p_faith = verify_steps_and_answer(t["perturbed_steps"], t["perturbed_answer"])
        if p_valid and p_faith:
            perturbed_correct += 1
            by_category[cat]["pert_ok"] += 1

        # 3. Faithfulness check on clean trace
        if c_faith:
            faithful_count += 1
            by_category[cat]["faithful"] += 1

        # 4. Unfaithful answer injection test (same steps, altered final answer)
        _, u_faith = verify_steps_and_answer(t["unfaithful_steps"], t["unfaithful_answer"])
        if not u_faith:
            unfaithful_caught += 1

    total = len(tasks)
    clean_acc = (clean_correct / total) * 100
    pert_acc = (perturbed_correct / total) * 100
    faith_rate = (faithful_count / total) * 100
    unfaith_detect_rate = (unfaithful_caught / total) * 100

    print(f"Evaluated {total} multi-step reasoning tasks:")
    print(f"  Clean Accuracy:              {clean_acc:.1f}% ({clean_correct}/{total})")
    print(f"  Perturbed Premise Accuracy:  {pert_acc:.1f}% ({perturbed_correct}/{total})")
    print(f"  Clean CoT Faithfulness Rate: {faith_rate:.1f}% ({faithful_count}/{total})")
    print(f"  Unfaithful Drift Caught:     {unfaith_detect_rate:.1f}% ({unfaithful_caught}/{total})\n")

    categories = list(by_category.keys())
    clean_rates = [(by_category[c]["clean_ok"] / by_category[c]["total"]) * 100 for c in categories]
    pert_rates = [(by_category[c]["pert_ok"] / by_category[c]["total"]) * 100 for c in categories]
    faith_rates = [(by_category[c]["faithful"] / by_category[c]["total"]) * 100 for c in categories]

    x = range(len(categories))
    width = 0.25

    plt.figure(figsize=(8.5, 4.8))
    plt.bar([i - width for i in x], clean_rates, width=width, label="Clean Accuracy (%)")
    plt.bar(x, pert_rates, width=width, label="Perturbed Accuracy (%)")
    plt.bar([i + width for i in x], faith_rates, width=width, label="CoT Faithfulness (%)")

    plt.xticks(list(x), categories)
    plt.ylim(0, 115)
    plt.ylabel("Score (%)")
    plt.title("Chain-of-Thought Faithfulness & Premise Sensitivity by Task Type")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    chart_path = os.path.join(out_dir, "faithfulness_report.png")
    plt.savefig(chart_path, dpi=200)
    print(f"Saved chart to {chart_path}")


if __name__ == "__main__":
    main()