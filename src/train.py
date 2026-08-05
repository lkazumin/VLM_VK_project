import os
import argparse
import yaml
import torch
from transformers import Trainer, TrainingArguments
import wandb

from src.dataset import LLaVADataset, VLMDataCollator
from src.model import load_model_and_processor, setup_lora


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train():
    parser = argparse.ArgumentParser(description="Train VLM model with QLoRA")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="Path to config file")
    args = parser.parse_args()

    config = load_config(args.config)

    # Инициализация WandB
    wandb.init(
        project=config["wandb"]["project"],
        entity=config["wandb"].get("entity"),
        config=config,
        name=f"qlora-{config['model']['base_model'].split('/')[-1]}"
    )

    # Загрузка VLM модели и процессора
    print("Loading model and processor...")
    model, processor = load_model_and_processor(
        config["model"]["base_model"],
        config
    )

    model = setup_lora(model, config)

    # Подготовка обучающего датасета
    print("Loading training dataset...")
    train_dataset = LLaVADataset(
        dataset_name=config["dataset"]["train_dataset"],
        processor=processor,
        max_samples=config["dataset"].get("max_samples"),
        sample_size=config["dataset"].get("sample_size"),
        max_length=config["dataset"].get("max_length", 512)
    )

    # Инициализация коллейтора данных
    data_collator = VLMDataCollator(
        processor=processor,
        max_length=config["dataset"].get("max_length", 512)
    )

    # Проверка поддержки fp16/bf16 под T4 GPU
    use_fp16 = config["training"].get("fp16", True) if torch.cuda.is_available() else False
    use_bf16 = config["training"].get("bf16", False) and torch.cuda.is_bf16_supported()

    # Параметры обучения (TrainingArguments)
    training_args = TrainingArguments(
        output_dir=config["training"]["output_dir"],
        num_train_epochs=config["training"]["num_train_epochs"],
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        per_device_eval_batch_size=config["training"].get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        learning_rate=float(config["training"]["learning_rate"]),
        warmup_steps=config["training"]["warmup_steps"],
        logging_steps=config["training"]["logging_steps"],
        save_steps=config["training"]["save_steps"],
        save_total_limit=config["training"]["save_total_limit"],
        fp16=use_fp16,
        bf16=use_bf16,
        report_to="wandb",
        logging_first_step=True,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        optim="paged_adamw_8bit"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator
    )

    print("\nStarting QLoRA Training...")
    trainer.train()

    output_dir = os.path.join(config["training"]["output_dir"], "final_adapter")
    print(f"\nSaving LoRA weights and processor to {output_dir}...")

    trainer.model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)

    wandb.finish()
    print("Training completed successfully!")


if __name__ == "__main__":
    train()