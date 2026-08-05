import argparse
import os
import yaml
import torch
import gradio as gr

from src.model import load_model_and_processor
from peft import PeftModel


def load_config(config_path="configs/train_config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def initialize_vlm(config_path, adapter_path=None):
    """
    Загрузка VLM модели с опциональным наложением обученного LoRA адаптера
    """
    config = load_config(config_path)
    base_model_name = config["model"]["base_model"]

    print(f"Loading base model and processor: {base_model_name}...")
    model, processor = load_model_and_processor(base_model_name, config)

    # 🛠 Фикс патч-сайза для LlavaProcessor
    if getattr(processor, "patch_size", None) is None:
        processor.patch_size = 14

    if adapter_path and os.path.exists(adapter_path):
        print(f"Loading LoRA adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, processor


def generate_response(image, question, model, processor, max_new_tokens=200):
    if image is None:
        return "⚠️ Пожалуйста, загрузите изображение."

    if not question or not question.strip():
        return "⚠️ Пожалуйста, введите вопрос."

    # 🛠 Используем ровно тот формат промпта, на котором модель обучалась
    prompt = f"<start_of_turn>user\n<image>\n{question}<end_of_turn>\n<start_of_turn>model\n"

    inputs = processor(
        text=prompt,
        images=image.convert("RGB"),
        return_tensors="pt"
    ).to(model.device)

    prompt_length = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True
        )

    generated_tokens = outputs[0][prompt_length:]
    response = processor.decode(generated_tokens, skip_special_tokens=True).strip()

    return response


def create_interface(model, processor):
    with gr.Blocks(title="🤖 VK VLM Russian Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🤖 VLM Russian Demo (deepvk / Gemma-2B)")
        gr.Markdown("Загрузите изображение и задайте вопрос на русском языке к Visual-Language модели.")

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="pil", label="Изображение")
                question_input = gr.Textbox(
                    label="Ваш вопрос",
                    placeholder="Например: Что изображено на фото?",
                    lines=2
                )
                submit_btn = gr.Button("🚀 Отправить", variant="primary")

            with gr.Column(scale=1):
                output_text = gr.Textbox(label="Ответ модели", lines=8)

        gr.Examples(
            examples=[
                [None, "Опиши подробно, что изображено на картинке."],
                [None, "Какого цвета главный объект на фото?"],
                [None, "Прочитай текст на изображении, если он есть."]
            ],
            inputs=[image_input, question_input]
        )

        def respond(img, q):
            return generate_response(img, q, model, processor)

        submit_btn.click(
            fn=respond,
            inputs=[image_input, question_input],
            outputs=[output_text]
        )

        question_input.submit(
            fn=respond,
            inputs=[image_input, question_input],
            outputs=[output_text]
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Run Gradio Web UI for VLM")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="Path to config")
    parser.add_argument("--adapter", type=str, default=None, help="Path to trained LoRA adapter")
    args = parser.parse_args()

    model, processor = initialize_vlm(args.config, args.adapter)

    demo = create_interface(model, processor)
    print("\nLaunching Gradio Demo...")
    demo.launch(share=True)


if __name__ == "__main__":
    main()