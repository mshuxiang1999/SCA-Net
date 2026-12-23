from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .artifacts import SemanticArtifacts
from .words import encode_captions


class PrecomputedRetrievalDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        tokenizer: Any,
        artifacts: SemanticArtifacts | None,
        max_words: int = 64,
        vocabulary: list[str] | None = None,
    ) -> None:
        root = Path(root)
        self.images = np.load(root / f"{split}_ims.npy", mmap_mode="r")
        self.captions = (root / f"{split}_caps.txt").read_text(encoding="utf-8").splitlines()
        self.tokenizer = tokenizer
        self.artifacts = artifacts
        self.max_words = max_words
        self.vocab_words = set(artifacts.text_vocab if artifacts else (vocabulary or []))
        if self.images.ndim != 3 or not len(self.images) or not self.captions:
            raise ValueError("Expect nonempty image and caption arrays")
        self.captions_per_image = len(self.captions) // len(self.images)
        if self.captions_per_image * len(self.images) != len(self.captions):
            raise ValueError("Caption count must be an integer multiple of image count")
        if artifacts is not None and len(artifacts.visual_doc_topic) != len(self.images):
            raise ValueError("visual_doc_topic rows do not match split image count")
        if artifacts is not None and len(artifacts.text_doc_topic) != len(self.captions):
            raise ValueError("text_doc_topic rows do not match split caption count")

    def __len__(self) -> int:
        return len(self.captions)

    def __getitem__(self, caption_id: int) -> dict[str, Any]:
        image_id = caption_id // self.captions_per_image
        words, encoded = encode_captions(
            self.tokenizer, [self.captions[caption_id]], self.vocab_words, self.max_words
        )
        result = {
            "image": torch.from_numpy(np.asarray(self.images[image_id]).copy()).float(),
            "input_ids": encoded["input_ids"][0],
            "image_id": image_id,
            "caption_id": caption_id,
        }
        if self.artifacts is not None:
            owners = encoded.word_ids(batch_index=0)
            topics = self.artifacts.topic_ids_for_words(words[0], owners)
            result.update(
                word_topic_ids=topics,
                image_theta=self.artifacts.visual_doc_topic[image_id].cpu(),
                text_theta=self.artifacts.text_doc_topic[caption_id].cpu(),
            )
        return result


def collate_batch(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    images = [item["image"] for item in items]
    image_lengths = torch.tensor([len(image) for image in images], dtype=torch.long)
    input_ids = [item["input_ids"] for item in items]
    text_lengths = torch.tensor([len(ids) for ids in input_ids], dtype=torch.long)
    result = {
        "images": pad_sequence(images, batch_first=True),
        "image_lengths": image_lengths,
        "input_ids": pad_sequence(input_ids, batch_first=True, padding_value=0),
        "attention_mask": pad_sequence(
            [torch.ones_like(ids) for ids in input_ids], batch_first=True, padding_value=0
        ),
        "text_lengths": text_lengths,
        "image_ids": torch.tensor([item["image_id"] for item in items], dtype=torch.long),
        "caption_ids": torch.tensor([item["caption_id"] for item in items], dtype=torch.long),
    }
    if "word_topic_ids" in items[0]:
        result.update(
            word_topic_ids=pad_sequence([i["word_topic_ids"] for i in items],
                                        batch_first=True, padding_value=-1),
            image_theta=torch.stack([i["image_theta"] for i in items]),
            text_theta=torch.stack([i["text_theta"] for i in items]),
        )
    return result


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_batch,
        drop_last=shuffle,
    )
