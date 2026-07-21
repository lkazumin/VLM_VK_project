# VLM Russian Fine-Tuning Project

Проект дообучения Visual-Language Model (VLM) на русскоязычных датасетах от VK для практики от VK и Центрального университета.

## Обзор

Цель проекта — дообучить LLaVA-Gemma-2B на русскоязычном инструкционном датасете deepvk/LLaVA-Instruct-ru с использованием QLoRA и оценить качество на бенчмарках deepvk/MMBench-ru и deepvk/GQA-ru.

## Архитектура проекта

Проект поддерживает гибкий workflow: локальное редактирование кода в IDE + выполнение обучения в Google Colab (GPU T4) с логированием в Weights & Biases.

## Стек технологий

- **PyTorch** — фреймворк для глубокого обучения
- **Hugging Face transformers** — работа с моделями
- **PEFT (QLoRA/LoRA)** — параметр-эффективное дообучение
- **BitsAndBytes** — 4-битное квантование
- **Datasets** — загрузка и обработка данных
- **W&B** — логирование метрик и VRAM
- **Gradio** — интерактивный демо-интерфейс

## Структура проекта

```
VLM_VK_project/
├── README.md
├── requirements.txt
├── configs/
│   └── train_config.yaml
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── notebooks/
│   └── colab_runner.ipynb
└── app.py
```

## Quick Start (Локально)

### Установка зависимостей

```bash
pip install -r requirements.txt
```

### Настройка W&B

```bash
wandb login
```

### Запуск обучения

```bash
python src/train.py --config configs/train_config.yaml
```

### Оценка модели

```bash
# Baseline оценка
python src/evaluate.py --config configs/train_config.yaml --output baseline_results.json

# Оценка fine-tuned модели
python src/evaluate.py --config configs/train_config.yaml --model_path checkpoints/final_model --output finetuned_results.json
```

### Запуск демо

```bash
python app.py
```

## Google Colab Workflow

Откройте `notebooks/colab_runner.ipynb` в Google Colab и выполните ячейки последовательно:

1. Монтирование Google Drive и клонирование репозитория
2. Установка зависимостей
3. Авторизация в WandB
4. Baseline оценка
5. Fine-tuning
6. Валидация после обучения
7. Сравнение результатов
8. Копирование результатов на Google Drive

## Модели и данные

- **Базовая модель**: Intel/llava-gemma-2b
- **Чекпоинт для сравнения**: deepvk/llava-gemma-2b-lora
- **Обучающий датасет**: deepvk/LLaVA-Instruct-ru (144k образцов)
- **Бенчмарки**: deepvk/MMBench-ru, deepvk/GQA-ru

## Конфигурация

Все гиперпараметры задаются в `configs/train_config.yaml`:

- **Model**: базовая модель, LoRA параметры (r=16, lora_alpha=32)
- **Dataset**: названия датасетов, max_length, sample_size
- **Training**: batch_size, gradient_accumulation_steps, learning_rate, epochs
- **Quantization**: 4-bit квантование для экономии VRAM
- **WandB**: project_name, entity, log_model

## CLI Аргументы

### train.py
- `--config`: путь к конфигурационному файлу (по умолчанию: configs/train_config.yaml)

### evaluate.py
- `--config`: путь к конфигурационному файлу
- `--model_path`: путь к модели (переопределяет config)
- `--output`: путь для сохранения результатов JSON
- `--max_samples`: максимальное количество образцов для оценки

## Результаты

*Таблица будет обновлена после проведения экспериментов*

| Модель | MMBench-ru Accuracy | GQA-ru Accuracy |
|--------|---------------------|-----------------|
| Baseline | - | - |
| Fine-tuned | - | - |
| deepvk/llava-gemma-2b-lora | - | - |

## Лицензия

MIT License