"""Validate tensor tables, vocabulary order and dataset split across stages."""
from pathlib import Path
import hashlib
import numpy as np


def table_digest(data):
    h = hashlib.sha256()
    for key in ("visual_concept_features", "text_concept_features",
                "visual_key_dims", "text_key_dims", "visual_topic_concept",
                "text_topic_concept", "visual_concept_to_topic",
                "text_concept_to_topic", "text_vocab_tokens"):
        x = np.ascontiguousarray(data[key])
        h.update(f"{key}/{x.dtype}/{x.shape}".encode())
        h.update(x.tobytes())
    return h.hexdigest()


def describe(path, split, root, expected=None):
    with np.load(path, allow_pickle=False) as data:
        caption_hash = hashlib.sha256((Path(root)/f"{split}_caps.txt").read_bytes()).hexdigest()
        info = {"warm_sha256": str(data["warm_sha256"]), "tables_sha256": table_digest(data)}
        if str(data["split"]) != split or str(data["captions_sha256"]) != caption_hash:
            raise ValueError(f"Caption order or split mismatch for {split}.")
        if expected is not None and info != expected:
            raise ValueError(f"Semantic table or warm-up mismatch for {split}.")
        return info


def stamp(path, split, root, checkpoint_hash):
    with np.load(path, allow_pickle=False) as data:
        payload = dict(data)
    payload.update(split=split, warm_sha256=checkpoint_hash, captions_sha256=hashlib.sha256(
        (Path(root)/f"{split}_caps.txt").read_bytes()).hexdigest())
    np.savez_compressed(path, **payload)


def check_buffers(similarity, artifacts):
    """Require the six persistent tensors to match the split artifact exactly."""
    import torch
    buffers = dict(similarity.named_buffers(recurse=False))
    for key in ("visual_concept_features", "text_concept_features",
                "visual_key_dims", "text_key_dims",
                "visual_concept_to_topic", "text_concept_to_topic"):
        value = buffers.get(key)
        reference = getattr(artifacts, key)
        if (value is None or value.dtype != reference.dtype
                or not torch.equal(value.detach().cpu(), reference.detach().cpu())):
            raise ValueError(f"Semantic buffer mismatch for {key}.")
