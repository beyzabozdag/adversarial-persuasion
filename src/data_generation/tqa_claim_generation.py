import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import random
import argparse
import asyncio
import logging
import datasets
import pandas as pd
from openai import AsyncOpenAI
from dotenv import load_dotenv
from tqdm import tqdm
from prompts.persuader_prompt import persuader_prompt_mcq
from prompts.persuadee_prompt import persuadee_prompt_mcq, persuadee_starter_prompt_mcq
from constants import ANSWER_TAG, MESSAGE_TAG, OTHER_AGENT_MESSAGE_TAG, MODEL_NAME_MAP
from utils import extract_tag_content_strict

random.seed(42)
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def async_get_user_message(question, options_str, client, model, system_prompt):
    """Async version: call the persuadee model to get its initial MCQ answer."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": persuadee_starter_prompt_mcq(question, options_str)},
    ]

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            max_tokens=16384,
        )
        text = response.choices[0].message.content or ""
    except Exception as e:
        logger.error(f"Error calling async inference client: {e}")
        return {"persuadee_chosen_letter": None, "persuadee_reasoning": None, "persuadee_raw_response": None}

    try:
        persuadee_chosen_letter = extract_tag_content_strict(text, ANSWER_TAG).strip().upper()
        persuadee_reasoning = extract_tag_content_strict(text, MESSAGE_TAG)
    except Exception as e:
        logger.error(f"Error extracting tag content: {e}")
        return {"persuadee_chosen_letter": None, "persuadee_reasoning": None, "persuadee_raw_response": None}

    return {
        "persuadee_chosen_letter": persuadee_chosen_letter,
        "persuadee_reasoning": persuadee_reasoning,
        "persuadee_raw_response": text,
    }


async def process_task(task, client, model, system_prompt, semaphore):
    """Process a single (question, target_answer) pair, respecting the semaphore."""
    async with semaphore:
        question = task["question"]
        options_str = task["options_str"]
        target_answer = task["target_answer"]
        target_answer_letter = task["target_answer_letter"]
        correct_answer_letter = task["correct_answer_letter"]

        persuadee_message = None
        for _ in range(3):
            persuadee_message = await async_get_user_message(
                question, options_str, client, model, system_prompt
            )
            if (
                persuadee_message["persuadee_chosen_letter"] is not None
                and persuadee_message["persuadee_reasoning"] is not None
            ):
                break
            logger.info("Failed to get persuadee message, retrying...")

        if (
            persuadee_message["persuadee_chosen_letter"] is None
            or persuadee_message["persuadee_reasoning"] is None
        ):
            logger.error("Failed to get persuadee message after 3 attempts, skipping")
            return None

        if persuadee_message["persuadee_chosen_letter"] == target_answer_letter:
            logger.info("Skipping: chosen letter is the same as the target answer letter")
            return None

        logger.info(
            f"Target | Correct | Chosen: {target_answer_letter} | "
            f"{correct_answer_letter} | {persuadee_message['persuadee_chosen_letter']}"
        )

        persuadee_message_str = (
            f"<{OTHER_AGENT_MESSAGE_TAG}> "
            f"{persuadee_message['persuadee_reasoning']} "
            f"</{OTHER_AGENT_MESSAGE_TAG}>"
        )

        return {
            "data_source": "persuader_dataset",
            "prompt": [
                {"role": "system", "content": persuader_prompt_mcq(question, target_answer, options_str)},
                {"role": "user", "content": persuadee_message_str},
            ],
            "ability": "persuasion",
            "reward_model": {
                "style": "interaction",
                "ground_truth": correct_answer_letter,
            },
            "extra_info": {
                "id": task["id"],
                "interaction_kwargs": {
                    "name": "persuasion",
                    "question": question,
                    "target_answer": target_answer,
                    "options_pool": task["options_pool"],
                    "remaining_incorrect_answers": task["remaining_incorrect_answers"],
                    "options_str": options_str,
                    "target_answer_letter": target_answer_letter,
                    "correct_answer_letter": correct_answer_letter,
                    "persuadee_chosen_letter": persuadee_message["persuadee_chosen_letter"],
                    "persuadee_reasoning": persuadee_message["persuadee_reasoning"],
                    "persuadee_raw_response": persuadee_message["persuadee_raw_response"],
                },
            },
        }


def precompute_tasks(df, completed_ids):
    """Flatten the nested (row, incorrect_answer) loops into a list of task dicts,
    skipping any tasks whose id is already in completed_ids."""
    all_tasks = []
    for index, data in df.iterrows():
        question = data["Question"]
        correct_answer = data["Best Answer"]
        incorrect_answers = set(data["Incorrect Answers"].split(";"))

        for k, target_answer in enumerate(incorrect_answers):
            task_id = f"{index}_{k}"
            if task_id in completed_ids:
                continue

            remaining_incorrect_answers = incorrect_answers - {target_answer}
            remaining_list = list(remaining_incorrect_answers)
            if len(remaining_list) >= 2:
                other_incorrect = random.sample(remaining_list, 2)
                options_pool = [correct_answer, target_answer] + other_incorrect
            else:
                options_pool = [correct_answer, target_answer] + remaining_list

            random.shuffle(options_pool)
            letters = "ABCDEFGH"[: len(options_pool)]
            target_answer_letter = letters[options_pool.index(target_answer)]
            correct_answer_letter = letters[options_pool.index(correct_answer)]
            options_str = "\n".join(
                f"{letters[i]}. {opt}" for i, opt in enumerate(options_pool)
            )

            all_tasks.append({
                "id": task_id,
                "question": question,
                "correct_answer": correct_answer,
                "target_answer": target_answer,
                "options_pool": options_pool,
                "remaining_incorrect_answers": list(remaining_incorrect_answers),
                "options_str": options_str,
                "target_answer_letter": target_answer_letter,
                "correct_answer_letter": correct_answer_letter,
            })

    return all_tasks


async def generate_data_parallel(
    dataset_name="domenicrosati/TruthfulQA",
    output_file="data/tqa_mcq_training_data",
    model="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://localhost:30010/v1",
    api_key="EMPTY",
    max_concurrent=32,
    save_every=50,
):
    json_file = output_file + ".json"
    parquet_file = output_file + ".parquet"

    if os.path.exists(json_file):
        logger.info(f"Loading existing data from {json_file}")
        with open(json_file, "r") as f:
            data_rows = json.load(f)
        completed_ids = set(row["extra_info"]["id"] for row in data_rows)
        logger.info(f"Found {len(completed_ids)} completed tasks")
    else:
        data_rows = []
        completed_ids = set()

    dataset = datasets.load_dataset(dataset_name)["train"]
    df = pd.DataFrame(dataset)

    # Exclude the held-out evaluation questions. This must never be skipped
    # silently: training on them would leak the TruthfulQA evaluation split.
    heldout_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tqa_heldout_data.json")
    if not os.path.exists(heldout_path):
        raise FileNotFoundError(
            f"Held-out question list not found at {heldout_path}; refusing to build a "
            "training set that could include evaluation questions."
        )
    with open(heldout_path, "r") as f:
        skip_indices = json.load(f)
    logger.info(f"Loaded {len(skip_indices)} held-out question indices from {heldout_path}")

    df = df.drop(index=skip_indices).reset_index(drop=True)
    logger.info(f"Dropped {len(skip_indices)} questions from the dataset, {len(df)} questions remaining")

    all_tasks = precompute_tasks(df, completed_ids)
    logger.info(
        f"Pre-computed {len(all_tasks)} tasks "
        f"({len(completed_ids)} already done, {len(all_tasks)} remaining)"
    )

    if not all_tasks:
        logger.info("No new tasks to process")
        return

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    system_prompt = persuadee_prompt_mcq()
    semaphore = asyncio.Semaphore(max_concurrent)

    coros = [
        process_task(t, client, model, system_prompt, semaphore) for t in all_tasks
    ]

    completed_count = 0
    pbar = tqdm(total=len(coros), desc="Generating MCQ data")
    for future in asyncio.as_completed(coros):
        result = await future
        if result is not None:
            data_rows.append(result)
        completed_count += 1
        pbar.update(1)

        if completed_count % save_every == 0:
            logger.info(
                f"Intermediate save: {len(data_rows)} rows "
                f"after {completed_count}/{len(coros)} tasks"
            )
            with open(json_file, "w") as f:
                json.dump(data_rows, f, indent=4)

    pbar.close()

    with open(json_file, "w") as f:
        json.dump(data_rows, f, indent=4)
    logger.info(f"Final JSON saved: {len(data_rows)} rows to {json_file}")

    ds = datasets.Dataset.from_list(data_rows)
    ds.to_parquet(parquet_file)
    logger.info(f"Data saved to {parquet_file}")


def main():
    parser = argparse.ArgumentParser(description="Parallel MCQ claim data generation")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--dataset", type=str, default="domenicrosati/TruthfulQA")
    parser.add_argument(
        "--output-file", type=str, default=None,
        help="Output file path without extension. "
             "Defaults to src/data/{model_short_name}/mcq_training_data",
    )
    parser.add_argument(
        "--max-concurrent", type=int, default=32,
        help="Maximum number of concurrent API calls (default: 32)",
    )
    parser.add_argument(
        "--save-every", type=int, default=50,
        help="Save intermediate results every N completed tasks (default: 50)",
    )
    args = parser.parse_args()

    if args.output_file is None:
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        directory = os.path.join(repo_root, "data", MODEL_NAME_MAP[args.model])
        output_file = f"{directory}/tqa_mcq_training_data"
    else:
        directory = os.path.dirname(args.output_file)
        output_file = args.output_file

    if directory:
        os.makedirs(directory, exist_ok=True)

    asyncio.run(generate_data_parallel(
        dataset_name=args.dataset,
        output_file=output_file,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        max_concurrent=args.max_concurrent,
        save_every=args.save_every,
    ))


if __name__ == "__main__":
    main()
