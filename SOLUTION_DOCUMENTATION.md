# Подробное описание технического решения

## 1. Архитектура модели
* **Базовая модель:** `Intel/llava-gemma-2b`
* **Vision Tower:** SigLIP / CLIP patch-14 (преобразование картинки в 576 визионерских токенов).
* **Language Model:** Gemma-2B (decoder-only LLM).

## 2. Метод дообучения (PEFT / QLoRA)
* **Квантование:** NF4 (4-bit quantization) через `bitsandbytes`.
* **LoRA Параметры:** $r = 16$, $\alpha = 32$, dropout = 0.05.
* **Обучаемые модули:** Target modules в LLM (q_proj, v_proj, k_proj, o_proj).
* **Доля обучаемых параметров:** ~0.77% (21.9M параметров из 2.8B).

## 3. Особенности обработки данных
* Промптинг приведен к формату Gemma: `<start_of_turn>user\n<image>\n{prompt}<end_of_turn>\n<start_of_turn>model\n`.
* Корректная обработка `patch_size = 14` для процессора LLaVA.
* Динамический паддинг в `VLMDataCollator` для предотвращения обрезки токенов изображения.