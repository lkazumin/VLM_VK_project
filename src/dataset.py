from io import BytesIO
import requests
from PIL import Image
from torch.utils.data import Dataset
from datasets import load_dataset


class LLaVADataset(Dataset):
    def __init__(
            self,
            dataset_name,
            processor=None,
            split="train",
            max_samples=None,
            sample_size=None,
            max_length=512
    ):
        # Безопасная загрузка датасета и определение сплита
        try:
            dataset_dict = load_dataset(dataset_name)
            available_splits = list(dataset_dict.keys())

            if split in available_splits:
                target_split = split
            elif "train" in available_splits:
                target_split = "train"
            else:
                target_split = available_splits[0]

            self.dataset = dataset_dict[target_split]
        except Exception as e:
            print(f"Failed to load dataset {dataset_name}: {e}")
            self.dataset = []

        # Срез данных
        effective_limit = sample_size or max_samples
        if effective_limit and len(self.dataset) > effective_limit:
            self.dataset = self.dataset.select(range(effective_limit))

        self.processor = processor
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    @staticmethod
    def _load_image(image_data):
        """Безопасная загрузка изображения (URL или PIL)"""
        if isinstance(image_data, str):
            try:
                response = requests.get(image_data, timeout=10)
                return Image.open(BytesIO(response.content)).convert("RGB")
            except (requests.RequestException, OSError):
                return Image.new("RGB", (224, 224), color="white")
        elif isinstance(image_data, Image.Image):
            return image_data.convert("RGB")
        return Image.new("RGB", (224, 224), color="white")

    @staticmethod
    def format_conversations(conversations):
        """Форматирует роли под промпт для LLaVA"""
        text_parts = []
        for conv in conversations:
            role = conv.get("from", conv.get("role", "")).lower()
            value = conv.get("value", conv.get("content", ""))

            if role in ["human", "user"]:
                if "<image>" not in value:
                    value = "<image>\n" + value
                text_parts.append(f"USER: {value}")
            elif role in ["gpt", "assistant"]:
                text_parts.append(f"ASSISTANT: {value}")

        return "\n".join(text_parts)

    def __getitem__(self, idx):
        item = dict(self.dataset[idx])

        image = None
        if "image" in item and item["image"] is not None:
            image = self._load_image(item["image"])

        conversations = item.get("conversations", item.get("messages", []))
        formatted_prompt = self.format_conversations(conversations)

        return {
            "image": image,
            "prompt": formatted_prompt,
            "id": item.get("id", idx)
        }


class VLMDataCollator:
    """Collator для токенизации текста и обработки картинок через processor"""

    def __init__(self, processor, max_length=512):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, batch):
        images = [item["image"] for item in batch if item["image"] is not None]
        prompts = [item["prompt"] for item in batch]

        if images and len(images) == len(batch):
            inputs = self.processor(
                text=prompts,
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length
            )
        else:
            inputs = self.processor(
                text=prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length
            )

        # Создаём маску labels
        labels = inputs["input_ids"].clone()

        # Маскируем паддинг-токены значением -100, чтобы не учить Loss на паддинге
        pad_token_id = self.processor.tokenizer.pad_token_id
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100

        inputs["labels"] = labels
        return inputs