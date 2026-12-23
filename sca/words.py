"""Shared caption filtering and occurrence alignment for SCA-Net."""
import re

_WORD_RE = re.compile(r"[A-Za-z]+")


def _paper_words(caption, vocab):
    words = [m.group(0).lower() for m in _WORD_RE.finditer(caption)]
    return [w for w in words if w in vocab] if vocab else words


def encode_captions(tokenizer, captions, vocab, limit=64):
    if not tokenizer.is_fast:
        raise ValueError("Word alignment requires a fast tokenizer.")
    words = [_paper_words(line, vocab) for line in captions]
    # Preserve raw text if filtering removed every concept in a caption.
    inputs = [row or [line] for row, line in zip(words, captions)]
    batch = tokenizer(inputs, is_split_into_words=True, padding=True,
                      truncation=True, max_length=limit, add_special_tokens=False,
                      return_tensors="pt")
    if (batch["attention_mask"].sum(1) == 0).any():
        raise ValueError("A caption has no tokens after tokenization.")
    return words, batch
