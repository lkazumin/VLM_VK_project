import torch
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def get_quantization_config(config):
    """Формирование конфига 4-битного квантования (QLoRA)"""
    if config.get("quantization", {}).get("load_in_4bit", False):
        dtype_str = config["quantization"].get("bnb_4bit_compute_dtype", "float16")

        # Гарантируем корректный torch.dtype даже при передаче строки
        if isinstance(dtype_str, str):
            compute_dtype = getattr(torch, dtype_str.replace("torch.", ""), torch.float16)
        else:
            compute_dtype = dtype_str

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type=config["quantization"].get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=config["quantization"].get("bnb_4bit_use_double_quant", True)
        )
    return None


def load_model_and_processor(model_name, config=None):
    """
    Загрузка мультимодальной модели (LlavaForConditionalGeneration)
    и мультимодального процессора (AutoProcessor)
    """
    device_map = "auto" if torch.cuda.is_available() else None

    processor = AutoProcessor.from_pretrained(
        model_name,
        trust_remote_code=True
    )

    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    processor.tokenizer.padding_side = "right"

    quantization_config = get_quantization_config(config) if config else None

    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = LlavaForConditionalGeneration.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map=device_map,
        torch_dtype=torch_dtype,
        trust_remote_code=True
    )

    if getattr(processor, "patch_size", None) is None:
        processor.patch_size = 14

    return model, processor


def setup_lora(model, config):
    """Наложение LoRA-адаптеров на обучаемые слои"""
    lora_cfg = config["lora"]

    lora_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"]
    )

    # Подготавливаем модель к k-bit обучению
    model = prepare_model_for_kbit_training(model)

    # Замораживаем енкодер картинок (vision_tower), если он случайно раскоммичен
    if hasattr(model, "vision_tower"):
        for param in model.vision_tower.parameters():
            param.requires_grad = False

    # Накладываем PEFT LoRA
    model = get_peft_model(model, lora_config)

    print("\n=== Trainable Parameters Overview ===")
    model.print_trainable_parameters()

    return model