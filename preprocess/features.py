"""Offline extraction. Only training data may determine the two vocabularies."""
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import pairwise_distances_argmin

from sca.words import _paper_words, encode_captions


def make_vocab(captions, min_count, max_df):
    tf, df = Counter(), Counter()
    for line in captions:
        words = _paper_words(line, set())
        tf.update(words)
        df.update(set(words))
    vocab = sorted(w for w, count in tf.items() if count >= min_count
                   and df[w] <= max_df * len(captions) and w not in ENGLISH_STOP_WORDS)
    if not vocab:
        raise ValueError("No concepts retained. Check captions, min-count and max-df.")
    return vocab


def arrays(root, split):
    root = Path(root)
    captions = (root / f"{split}_caps.txt").read_text(encoding="utf-8").splitlines()
    regions = np.load(root / f"{split}_ims.npy", mmap_mode="r")
    blocks = np.load(root / f"{split}_blocks.npy", mmap_mode="r")
    if regions.ndim != 3 or min(regions.shape) < 1:
        raise ValueError(f"{split}: expected [images, regions, width]")
    if blocks.shape != (len(regions), 16, regions.shape[-1]):
        raise ValueError(f"{split}: expect 16 aligned block descriptors per image")
    if not captions or len(captions) % len(regions) or any(not c.strip() for c in captions):
        raise ValueError(f"{split}: check caption order and empty lines")
    return captions, regions, blocks


def tensor(data, device):
    return torch.as_tensor(np.array(data, copy=True), dtype=torch.float32, device=device)


@torch.no_grad()
def image_means(encoder, regions, batch_size, device):
    encoder.eval()
    rows = []
    for start in range(0, len(regions), batch_size):
        r = encoder(tensor(regions[start:start + batch_size], device))
        rows.append(r.mean(dim=1).cpu().numpy())
    return np.concatenate(rows)


def text_counts(captions, vocab):
    ids = {word: j for j, word in enumerate(vocab)}
    rows, cols = [], []
    for n, line in enumerate(captions):
        for word in _paper_words(line, set()):
            if word in ids:
                rows.append(n)
                cols.append(ids[word])
    values = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(captions), len(vocab)))


@torch.no_grad()
def text_features(encoder, tokenizer, captions, vocab, batch_size, device):
    encoder.eval()
    ids = {w: i for i, w in enumerate(vocab)}
    names = set(vocab)
    width = encoder.projection.out_features
    sums = torch.zeros(len(vocab), width)
    counts = torch.zeros(len(vocab), dtype=torch.long)
    globals_ = []
    for start in range(0, len(captions), batch_size):
        raw = captions[start:start + batch_size]
        words, inputs = encode_captions(tokenizer, raw, names)
        mask = inputs["attention_mask"].to(device)
        h = encoder(inputs["input_ids"].to(device), mask)
        lengths = mask.sum(1, keepdim=True)
        means = (h * mask.unsqueeze(-1)).sum(1) / lengths
        globals_.append(means.cpu().numpy())
        h = h.cpu()
        for t, sequence in enumerate(words):
            if not sequence:
                continue
            indexed = enumerate(inputs.word_ids(batch_index=t))
            for a, group in groupby(indexed, key=lambda pair: pair[1]):
                if a is None:
                    continue
                positions = [j for j, _ in group]
                word_id = ids[sequence[a]]
                sums[word_id] += h[t, positions].mean(0)
                counts[word_id] += 1
    if (counts == 0).any():
        raise ValueError("A concept occurs only beyond truncation. Filter it from the vocabulary.")
    concepts = sums / counts[:, None]
    return concepts.numpy(), np.concatenate(globals_)


@torch.no_grad()
def encode_blocks(encoder, block_batch, device):
    encoder.eval()
    x = encoder(tensor(block_batch, device))
    return x.flatten(0, 1).cpu().numpy()


def visual_vocabulary(encoder, blocks, num_centers, batch_size, device, seed):
    if len(blocks) * 16 < num_centers:
        raise ValueError("More clusters than training blocks.")
    step = max(batch_size, (num_centers + 15) // 16)
    estimator = MiniBatchKMeans(n_clusters=num_centers, batch_size=step * 16,
                                random_state=seed, n_init=1)
    order = np.random.default_rng(seed).permutation(len(blocks))
    for i in range(0, len(blocks), step):
        estimator.partial_fit(encode_blocks(encoder, blocks[order[i:i+step]], device))
    centers = estimator.cluster_centers_
    sums = np.zeros_like(centers, dtype=np.float64)
    counts = np.zeros(num_centers, dtype=np.int64)
    for i in range(0, len(blocks), step):
        x = encode_blocks(encoder, blocks[i:i+step], device)
        labels = pairwise_distances_argmin(x, centers)
        np.add.at(sums, labels, x)
        np.add.at(counts, labels, 1)
    if np.any(counts == 0):
        raise ValueError("Empty visual cluster. Check duplicate features or lower --visual-concepts.")
    return (sums / counts[:, None]).astype(np.float32)


def visual_counts(encoder, blocks, centers, batch_size, device):
    result = np.zeros((len(blocks), len(centers)), dtype=np.float32)
    for i in range(0, len(blocks), batch_size):
        x = encode_blocks(encoder, blocks[i:i+batch_size], device)
        labels = pairwise_distances_argmin(x, centers).reshape(-1, 16)
        np.add.at(result, (np.arange(i, i+len(labels))[:, None], labels), 1)
    return result
