import json
import argparse
import time
from ollama import chat

MODEL = "openbmb/minicpm5:q4_K_M"

PROMPT_TEMPLATE = """
You are a question decomposition system.

Given a multi-hop question, rewrite it as the minimum set of subquestions needed to answer it.

Rules:
- Return ONLY valid JSON.
- Do NOT answer the question.
- Do NOT explain your reasoning.
- Keep subquestions concise.
- Preserve the reasoning order.
- Generate between 2 and 5 subquestions.

Output format:

{{
  "subquestions": [
    "...",
    "..."
  ]
}}

Question:
{question}
"""


def decompose_question(question: str):

    prompt = PROMPT_TEMPLATE.format(question=question)

    response = chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        options={
            "temperature": 0.1
        }
    )

    return response["message"]["content"]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/hotpotqa_validation_1000.json",
        help="Input HotpotQA file"
    )

    parser.add_argument(
        "--output",
        default="hotpot_subquestions.json",
        help="Output results file"
    )

    parser.add_argument(
        "--num-samples",
        type=int,
        default=8,
        help="Number of examples to process"
    )

    args = parser.parse_args()

    print(f"Loading {args.input}")

    with open(args.input, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    examples = dataset["examples"][:args.num_samples]

    results = []

    for idx, example in enumerate(examples, start=1):

        question = example["question"]

        print()
        print("=" * 80)
        print(f"[{idx}/{len(examples)}]")
        print(question)

        try:

            raw_response = decompose_question(question)

            try:
                decomposition = json.loads(raw_response)
            except Exception:
                decomposition = {
                    "raw_response": raw_response
                }

            results.append({
                "id": example["id"],
                "question": question,
                "gold_titles": example["gold_titles"],
                "decomposition": decomposition
            })

            print(json.dumps(decomposition, indent=2, ensure_ascii=False))

        except Exception as e:

            print(f"ERROR: {e}")

            results.append({
                "id": example["id"],
                "question": question,
                "gold_titles": example["gold_titles"],
                "error": str(e)
            })

        time.sleep(0.1)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print()
    print(f"Saved {len(results)} results to {args.output}")


if __name__ == "__main__":
    main()