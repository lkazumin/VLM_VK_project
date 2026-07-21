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
        self.dataset = load_dataset(dataset_name, split=split)

        if sample_size and sample_size < len(self.dataset):
            self.dataset = self.dataset.select(range(sample_size))
        elif max_samples and max_samples < len(self.dataset):
            self.dataset = self.dataset.select(range(max_samples))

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

    def __getitem__(self, idx):
        item = self.dataset[idx]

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


class VLMDataCollator:
    """Collator для токенизации текста и обработки картинок через processor"""

    def __init__(self, processor, max_length=512):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, batch):
        images = [item["image"] for item in batch if item["image"] is not None]
        prompts = [item["prompt"] for item in batch]

        if images:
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

        inputs["labels"] = inputs["input_ids"].clone()
        return inputs