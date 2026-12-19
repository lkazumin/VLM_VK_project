# Дообучение VLM для русского языка на данных VK

Адаптация мультимодальной модели **Intel/llava-gemma-2b** к русскоязычным задачам Visual Question Answering и Image Captioning с помощью 4-bit QLoRA. Проект включает подготовку данных, обучение, оценку на MMBench-ru / GQA-ru и демонстрацию в Gradio.

**English summary:** Russian vision-language model fine-tuning with QLoRA, benchmark evaluation and a Gradio demo.

## Задачи проекта

1. Оценить исходную модель `Intel/llava-gemma-2b` на русскоязычных мультимодальных бенчмарках.
2. Подготовить открытые данные VK / deepvk для обучения.
3. Дообучить LoRA-адаптеры в 4-bit режиме.
4. Сравнить accuracy до и после обучения.
5. Предоставить интерфейс для интерактивной проверки модели.

## Данные

- **Обучение:** [`deepvk/LLaVA-Instruct-ru`](https://huggingface.co/datasets/deepvk/LLaVA-Instruct-ru) — русскоязычные визуально-текстовые инструкции.
- **Оценка:** [`deepvk/MMBench-ru`](https://huggingface.co/datasets/deepvk/MMBench-ru) — множественный выбор и понимание сцен.
- **Оценка:** [`deepvk/GQA-ru`](https://huggingface.co/datasets/deepvk/GQA-ru) — визуальные вопросы и пространственное мышление.

Датасеты загружаются через Hugging Face при запуске соответствующих скриптов. Для обучения и полноценной оценки рекомендуется CUDA-совместимый GPU.

## Результаты исходного эксперимента

QLoRA-дообучение проводилось в течение 2 эпох.

| Бенчмарк / accuracy | Baseline | Fine-Tuned | Абсолютный прирост | Относительный прирост |
| :--- | :---: | :---: | :---: | :---: |
| `deepvk/MMBench-ru` | 0.2100 | **0.3500** | +0.1400 | +66.6% |
| `deepvk/GQA-ru` | 0.1500 | **0.1800** | +0.0300 | +20.0% |

### Ограничение воспроизводимости

В исходном запуске не были сохранены JSON-файлы с предсказаниями и точный размер оценочной выборки. Поэтому таблица отражает записанные результаты эксперимента, но не является самостоятельно проверяемым отчётом. Для повторной проверки используйте команды ниже с фиксированным `--max_samples`; скрипт сохранит accuracy, предсказания и эталонные ответы в указанный JSON.

## Установка

```bash
git clone https://github.com/lkazumin/VLM_VK_project.git
cd VLM_VK_project
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Оценка baseline

Быстрый контрольный прогон на первых 100 примерах каждого бенчмарка:

```bash
python src/evaluate.py \
  --config configs/train_config.yaml \
  --max_samples 100 \
  --output baseline_results.json
```

Для полной оценки уберите `--max_samples`.

## Обучение QLoRA

```bash
python src/train.py --config configs/train_config.yaml
```

Параметры модели, LoRA, квантования, данных и логирования находятся в `configs/train_config.yaml`.

## Оценка дообученной модели

```bash
python src/evaluate.py \
  --config configs/train_config.yaml \
  --model_path checkpoints/final_adapter \
  --max_samples 100 \
  --output fine_tuned_results.json
```

Сравнивать baseline и fine-tuned следует на одинаковом числе и порядке примеров.

## Gradio Web UI

```bash
python app.py --adapter checkpoints/final_adapter
```

## Структура

```text
.
├── configs/train_config.yaml  # Параметры обучения и оценки
├── notebooks/                 # Эксперименты
├── src/
│   ├── train.py               # QLoRA-дообучение
│   ├── evaluate.py            # Оценка и сохранение предсказаний
│   ├── dataset.py             # Подготовка данных
│   └── model.py               # Загрузка модели и процессора
├── app.py                     # Gradio-демо
└── SOLUTION_DOCUMENTATION.md  # Техническое описание
```

## Веса модели

Обученные веса QLoRA-адаптера: **[скачать с Google Drive](https://drive.google.com/drive/folders/1oUAkrwL247ase9bKvkUXEcrNjwJqYGyS?usp=sharing)**.
