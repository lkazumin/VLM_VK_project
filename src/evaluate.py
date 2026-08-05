import argparse
from io import BytesIO
import json
import re
import yaml
import requests
from PIL import Image
import torch
from datasets import load_dataset
from tqdm import tqdm

from src.model import load_model_and_processor


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_image(image_data):
    if isinstance(image_data, str):
        try:
            response = requests.get(image_data, timeout=10)
            return Image.open(BytesIO(response.content)).convert("RGB")
        except (requests.RequestException, OSError):
            return Image.new("RGB", (224, 224), color="white")
    elif isinstance(image_data, Image.Image):
        return image_data.convert("RGB")
    return Image.new("RGB", (224, 224), color="white")


def normalize_answer(text):
    return str(text).strip().lower().rstrip(".")


def extract_option_letter(text):
    """Парсит первую найденную букву A/B/C/D из ответа модели"""
    match = re.search(r"\b([a-d])\b", text.lower())
    if match:
        return match.group(1)
    # Если буква идет в начале ответа (например "A." или "A)")
    match = re.search(r"^([a-d])[\.\)\s]", text.lower())
    if match:
        return match.group(1)
    return text.strip().lower()


def evaluate_model(model, processor, dataset_name, split="test", max_samples=None):
    try:
        if "gqa" in dataset_name.lower():
            dataset_dict = load_dataset(dataset_name, "testdev_balanced_instructions")
        else:
            dataset_dict = load_dataset(dataset_name)

        available_splits = list(dataset_dict.keys())

        if split in available_splits:
            target_split = split
        elif "validation" in available_splits:
            target_split = "validation"
        elif "dev" in available_splits:
            target_split = "dev"
        elif "testdev" in available_splits:
            target_split = "testdev"
        elif "test" in available_splits:
            target_split = "test"
        else:
            target_split = available_splits[0]

        dataset = dataset_dict[target_split]
        print(f"Loaded split '{target_split}' for dataset {dataset_name}")
    except Exception as e:
        print(f"Error loading dataset {dataset_name}: {e}")
        return {"accuracy": 0.0, "predictions": [], "references": []}

    if max_samples and max_samples < len(dataset):
        dataset = dataset.select(range(max_samples))

    predictions = []
    references = []
    correct_count = 0

    is_mmbench = "mmbench" in dataset_name.lower()

    for idx, item in enumerate(tqdm(dataset, desc=f"Evaluating {dataset_name}")):
        question = item.get("question", item.get("text", item.get("prompt", "")))
        reference = item.get("answer", item.get("label", item.get("ground_truth", "")))

        image = None
        if "image" in item and item["image"] is not None:
            image = _load_image(item["image"])
        else:
            image = Image.new("RGB", (224, 224), color="white")

        # Настраиваем системную инструкцию в зависимости от датасета
        if is_mmbench:
            prompt_text = f"{question}\nОтветь только одной буквой правильного варианта (A, B, C или D)."
        else:
            prompt_text = f"{question}\nОтветь максимально кратко (одним-двумя словами)."

        formatted_prompt = f"<start_of_turn>user\n<image>\n{prompt_text}<end_of_turn>\n<start_of_turn>model\n"

        inputs = processor(
            text=formatted_prompt,
            images=image,
            return_tensors="pt"
        ).to(model.device)

        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=30)
            generated_tokens = outputs[0][prompt_len:]
            prediction = processor.decode(generated_tokens, skip_special_tokens=True)

        norm_ref = normalize_answer(reference)

        if is_mmbench:
            norm_pred = extract_option_letter(prediction)
            is_correct = (norm_pred == norm_ref)
        else:
            norm_pred = normalize_answer(prediction)
            # Для GQA проверяем точное совпадение или вхождение первого слова
            is_correct = (norm_ref == norm_pred) or (norm_pred.startswith(norm_ref))

        if is_correct:
            correct_count += 1

        predictions.append(str(prediction))
        references.append(str(reference))

    accuracy = correct_count / len(dataset) if len(dataset) > 0 else 0.0

    return {
        "accuracy": accuracy,
        "predictions": predictions,
        "references": references
    }


def save_results(results, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate VLM model on benchmarks")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="Path to config file")
    parser.add_argument("--model_path", type=str, default=None, help="Path to fine-tuned model")
    parser.add_argument("--output", type=str, default="baseline_results.json", help="Path to save results")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples to evaluate")
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = args.model_path if args.model_path else config["model"]["base_model"]

    print(f"Loading model and processor from {model_path}...")
    model, processor = load_model_and_processor(model_path, config)

    if getattr(processor, "patch_size", None) is None:
        processor.patch_size = 14

    results = {}
    benchmark_list = config["evaluation"]["benchmark_datasets"]

    for benchmark in benchmark_list:
        print(f"\nEvaluating on {benchmark}...")
        results[benchmark] = evaluate_model(
            model,
            processor,
            benchmark,
            max_samples=args.max_samples
        )
        print(f"Accuracy on {benchmark}: {results[benchmark]['accuracy']:.4f}")

    print("\n=== Final Results ===")
    for benchmark, result in results.items():
        print(f"{benchmark}: {result['accuracy']:.4f}")

    save_results(results, args.output)


if __name__ == "__main__":
    main()