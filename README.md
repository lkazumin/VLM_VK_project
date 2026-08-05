# Дообучение VLM для русского языка на данных VK

## Описание проекта
Данный проект посвящен адаптации и Fine-Tuning мультимодальной архитектуры **Intel/llava-gemma-2b** под задачу визуально-текстового понимания на русском языке (Visual Question Answering & Image Captioning).

### Цель проекта
Повысить точность понимания русского языка и качество ответов мультимодальной модели Gemma-2B при работе с изображениями с помощью техники QLoRA.

### Задачи
1. **Базовая оценка (Baseline):** Замерить качество исходной модели `Intel/llava-gemma-2b` на русскоязычных мультимодальных бенчмарках (`MMBench-ru` и `GQA-ru`).
2. **Подготовка данных:** Интегрировать открытые датасеты от VK / deepvk для обучения.
3. **Fine-Tuning (QLoRA):** Провести эффективное 4-битное дообучение LoRA-адаптеров на русскоязычном датасете инструкций.
4. **Валидация:** Измерить прирост метрик accuracy после обучения.
5. **Демонстрация:** Разработать веб-интерфейс (Gradio) для тестирования модели в реальном времени.

## Использование данных VK 
В проекте использована экосистема открытых данных VK:
* **Обучение:** Датасет [`deepvk/LLaVA-Instruct-ru`](https://huggingface.co/datasets/deepvk/LLaVA-Instruct-ru) — русскоязычные визуально-текстовые диалоги и инструкции.
* **Бенчмарки (Оценка):**
  * [`deepvk/MMBench-ru`](https://huggingface.co/datasets/deepvk/MMBench-ru) — оценка множественного выбора и понимания сцен.
  * [`deepvk/GQA-ru`](https://huggingface.co/datasets/deepvk/GQA-ru) — пространственное мышление и VQA.

## Результаты обучения и сравнение

В результате QLoRA дообучения (2 эпохи) модель продемонстрировала уверенный прирост точности:

| Бенчмарк / Метрика | Baseline (До) | Fine-Tuned (После) | Абсолютный прирост | Относительный прирост |
| :--- | :---: | :---: | :---: |:---------------------:|
| **`deepvk/MMBench-ru`** | 0.2100 (21.0%) | **0.3500 (35.0%)** | **+0.1400 (+14.0%)** |     **+66.6%**      |
| **`deepvk/GQA-ru`** | 0.1500 (15.0%) | **0.1800 (18.0%)** | **+0.0300 (+3.0%)** |     **+20.0%**      |

## Инструкция по запуску

### 1. Установка окружения
```bash
git clone [https://github.com/Ikazumin/VLM_VK_project.git](https://github.com/Ikazumin/VLM_VK_project.git)
cd VLM_VK_project
pip install -r requirements.txt
````
### 2. Запуск базовой оценки (Baseline)

```Bash
python src/evaluate.py --config configs/train_config.yaml --output baseline_results.json
```

### 3. Запуск обучения (QLoRA)

```Bash
python src/train.py --config configs/train_config.yaml
```

### 4. Оценка обученной модели

```Bash
python src/evaluate.py --config configs/train_config.yaml --model_path checkpoints/final_adapter --output fine_tuned_results.json
```

### 5. Запуск Gradio Web UI

```Bash
python app.py --adapter checkpoints/final_adapter
```

## Веса модели (Model Checkpoints)

Обученные веса QLoRA-адаптера доступны для скачивания:
**[Скачать](https://drive.google.com/drive/folders/1oUAkrwL247ase9bKvkUXEcrNjwJqYGyS?usp=sharing)**