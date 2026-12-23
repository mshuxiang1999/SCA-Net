"""Fit the initial score, encode the training set once, and build split tables."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from scipy import sparse
import torch
from transformers import AutoTokenizer

from sca.binding import stamp, describe
from sca.data import PrecomputedRetrievalDataset, make_loader
from sca.warmup import InitialScore, digest, restore, warm_up
from preprocess import features as f
from preprocess.build_semantics import fit, transform


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--bert-model", default="bert-base-uncased")
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--embed-dim", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--learning-rate", type=float, default=5e-4)
    p.add_argument("--bert-learning-rate", type=float, default=5e-5)
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--visual-concepts", type=int, default=400)
    p.add_argument("--min-count", type=int, default=2)
    p.add_argument("--max-df", type=float, default=0.95)
    p.add_argument("--num-topics", type=int, default=100)
    p.add_argument("--idf-top-k", type=int, default=3)
    p.add_argument("--key-dimensions", type=int, default=100)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--lda-iterations", type=int, default=30)
    args = p.parse_args()
    if min(args.warmup_epochs, args.min_count, args.visual_concepts, args.lda_iterations) < 1:
        p.error("Epochs, counts, clusters and LDA iterations must be positive.")
    if args.num_topics < 3 or not 0 < args.max_df <= 1:
        p.error("Use at least three topics and 0 < max-df <= 1.")
    if not 1 <= args.idf_top_k <= args.key_dimensions <= args.embed_dim:
        p.error("Require 1 <= idf-top-k <= key-dimensions <= embed-dim.")
    return args


def main():
    a = parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    captions, regions, blocks = f.arrays(a.data_root, "train")
    a.image_dim = regions.shape[-1]
    vocab = f.make_vocab(captions, a.min_count, a.max_df)
    vocab_path = out / "text_vocab.json"
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(a.bert_model, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("A fast BERT tokenizer is required for word alignment.")
    data = PrecomputedRetrievalDataset(a.data_root, "train", tokenizer, None, vocabulary=vocab)
    loader = make_loader(data, a.batch_size, True, a.workers)
    model = InitialScore(vars(a)).to(device)
    path = out / "warm.pt"
    warm_up(model, loader, vars(a), device, path)
    sha = digest(path)
    restore(model, path, sha)
    model.eval().requires_grad_(False)

    ct, gt = f.text_features(model.text_encoder, tokenizer, captions, vocab, a.batch_size, device)
    gv = f.image_means(model.image_encoder, regions, a.batch_size, device)
    cv = f.visual_vocabulary(model.image_encoder, blocks, a.visual_concepts,
                             a.batch_size, device, a.seed)
    matrices = dict(visual_concept_features=cv, text_concept_features=ct,
                    image_global_features=gv, text_global_features=gt)
    paths = {name: out / (name + ".npy") for name in matrices}
    for name, array in matrices.items():
        np.save(paths[name], array)
    del matrices, ct, gt, gv, data, loader
    binding = None
    for split in ("train", "dev", "test"):
        captions, regions, blocks = f.arrays(a.data_root, split)
        if regions.shape[-1] != a.image_dim:
            raise ValueError(f"{split}: backbone width differs from training.")
        visual = out / f"{split}_visual_counts.npy"
        text = out / f"{split}_text_counts.npz"
        np.save(visual, f.visual_counts(model.image_encoder, blocks, cv, a.batch_size, device))
        sparse.save_npz(text, f.text_counts(captions, vocab))
        target = out / f"{split}.npz"
        tables = argparse.Namespace(visual_counts=visual, text_counts=text, output=target)
        if split == "train":
            options = dict(vars(a), **paths, text_vocab=vocab_path, **vars(tables))
            fit(argparse.Namespace(**options))
        else:
            tables.source_artifact = out / "train.npz"
            tables.lda_models = out / "train.joblib"
            transform(tables)
        stamp(target, split, a.data_root, sha)
        binding = describe(target, split, a.data_root, binding)
    manifest = {"config": vars(a), "binding": binding}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(binding))


if __name__ == "__main__":
    main()
