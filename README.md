# SCA-Net

PyTorch implementation of **Semantic-aware Cross-modal Alignment via Adaptive Dimension Filtering and Expanding for Image-Text Retrieval**. This repository covers the Faster R-CNN/BERT configuration with precomputed visual descriptors.

## Quick start

Run from the repository root using Python 3.10 or later. Install a PyTorch build appropriate for your device.

```bash
python -m pip install -r requirements.txt
```

With the input files below and access to bert-base-uncased, run the following commands. Use an empty output directory per run. Repeating the training launcher overwrites outputs with the same names.

```bash
bash scripts/train_f30k.sh
bash scripts/test_f30k.sh
```

## Which checkpoint defines the coordinates?

The Faster R-CNN/BERT training script has two optimization loops. The first trains the unfiltered score for five epochs. The second starts from that state and trains the combined score for 20 epochs. Extraction between the loops uses the training split in evaluation mode.

| Operation | Entry point | State used |
| --- | --- | --- |
| Save the last warm-up state | `sca/warmup.py` lines 57–62 | Image map, BERT, text projection with bias, attention scale |
| Extract both concept and both global arrays | `prepare.py` lines 68–83 | Reload `warm.pt` once for all four arrays |
| Initialize joint training | `train.py` lines 55–65 and 75–88 | Check the file digest and restore before creating Adam |
| Save each joint checkpoint | `train.py` lines 110–122 | Compare the six buffers with the training artifact before saving |
| Evaluate the selected model | `evaluate.py` lines 28–41 | Check the split, load the joint state, compare the same six buffers, then encode |

### Using a consistent checkpoint and split tables

Run the preparation step once per training run and keep all of its outputs together. Training restores the full text encoder, including the projection weight and bias, from the same checkpoint used for feature extraction.

The checkpoint digest links the split files to the saved warm-up state. A second digest covers the nine shared arrays, including the vocabulary. The buffer checks compare values in memory with the six corresponding arrays. They verify table consistency. They do not measure whether applying IDF again with a later encoder would reproduce the same ranking.

## Inputs

Use one row per image in the two feature arrays and one caption per nonempty line in UTF-8. All captions for an image must be contiguous, with the same number of captions per image within a split. Keep the order of images identical in the three files. For each of train, dev and test, supply these three files in data/f30k_precomp/.

| File pattern | Shape or format | Content |
| --- | --- | --- |
| SPLIT_caps.txt | N times captions per image | Plain captions, typically five per image |
| SPLIT_ims.npy | [N, M, D] float32 | M fixed-length region descriptors per image, typically 36 |
| SPLIT_blocks.npy | [N, 16, D] float32 | Uniform 4 by 4 block descriptors in image order |

Replace SPLIT with the name of the split, e.g. train_ims.npy. Supply real block and region descriptors from the same pretrained visual backbone, feature layer, preprocessing and output width D. Use the same box feature extractor with the 16 uniform grid boxes to obtain the block descriptors. Region proposals alone do not determine the grid features. The input checks validate shapes and caption order. The data provider must also verify the correspondence between image IDs and feature rows. The detector is external. The repository does not bundle datasets or trained weights.

The [SCAN features](https://www.kaggle.com/datasets/kuanghueilee/scan-features) and [alternative download](https://drive.google.com/drive/u/0/folders/1os1Kr7HeTbh8FajBNegW8rjJf6GIhFqC) are references for precomputed region inputs. Check the availability of compatible grid descriptors separately. To use MS-COCO, point the commands below to its own data, artifact and run directories, keeping splits independent. The evaluation script scores the specified split as a whole.

## Run the stages separately

### 1. Warm up and prepare semantic tables

```bash
python prepare.py --data-root data/f30k_precomp --output-dir artifacts/f30k \
  --bert-model bert-base-uncased --warmup-epochs 5 --batch-size 128
```

Use a local BERT directory with a fast tokenizer in place of the model ID for offline operation. Keep its path and tokenizer available during training and evaluation. The tokenizer must support word alignment. The vocabulary uses lowercase alphabetic words, removes English stop words and retains at least two occurrences with document frequency at most 95%. Captions are filtered using the training vocabulary with a raw-caption fallback and truncated to 64 tokens without special tokens. Zero-count concepts after truncation raise an error.

The model uses unfiltered cross-attention and bidirectional hardest-negative ranking on training pairs for five epochs. Each epoch updates BERT, its linear projection, the attention scale and the image projection when required. The image map is the identity when D equals the embedding width. Adam uses 5e-5 for BERT and 5e-4 for the other parameters, with a margin of 0.2 and gradient norm clipping at 2.0. The shuffled training loaders drop incomplete batches.

The last warm-up state is warm.pt. Extraction reloads it in evaluation mode with gradients disabled. Text concepts average contextual subwords per occurrence and then occurrences per type. Visual concepts use mini-batch k-means over projected blocks with a centroid refinement pass. Global features average valid tokens or regions. Only training data determine the vocabulary, visual centers, LDA models and IDF indices. Development and test counts use those vocabularies and their own document mixtures.

| Default | Value |
| --- | --- |
| Projected width | 1024 |
| Visual concepts | 400 |
| Topics per modality | 100 |
| LDA seed and iterations | 42 and 30 |
| Top products per document and retained coordinates per topic | 3 and 100 |
| Instance topics per side | 3 |
| Initial, instance and fragment coefficients | 0.5, 0.1 and 0.1 |

The output directory contains warm.pt, four feature matrices, text_vocab.json, count matrices, train.joblib, train.npz, dev.npz, test.npz and manifest.json. The manifest records the configuration and SHA-256 digests. Keep these files together. Only load trusted model and joblib files. The low-level preprocess/build_semantics.py functions operate on numerical arrays. Use prepare.py to generate complete, checkpoint-bound split files for training.

### 2. Joint training

```bash
python train.py --data-root data/f30k_precomp \
  --train-artifacts artifacts/f30k/train.npz --val-artifacts artifacts/f30k/dev.npz \
  --warm-checkpoint artifacts/f30k/warm.pt --output-dir runs/f30k \
  --epochs 20 --batch-size 128
```

The default schedule uses 5 + 20 optimization epochs. Train checks table and checkpoint digests, restores the epoch-five weights including the text projection and starts a fresh Adam optimizer. The six persistent semantic buffers stay fixed. Index sets select current values and both encoders use the same coordinate order as extraction at initialization. Joint updates can change the learned features. Scoring groups pairs with matching lengths and uses activation checkpointing for larger batches. Use --workers 0 for single-process loading.

### 3. Evaluate

```bash
python evaluate.py --checkpoint runs/f30k/best.pt --data-root data/f30k_precomp \
  --artifacts artifacts/f30k/test.npz --split test
```

best.pt is selected by development Rsum, the sum of R@1, R@5 and R@10 in both directions. last.pt stores the final epoch. Inference uses the selected joint weights and buffers with the split-specific mixtures. It does not refit LDA or rerun IDF. Only a split caption file and region array, matching split tables, the selected checkpoint and BERT model resources are needed for evaluation.

## Text alignment

The same fast tokenizer, caption filter and 64-token limit apply to extraction, warm-up, training and evaluation. A retained word occurrence can have several WordPieces. Extraction averages their contextual embeddings once per occurrence. At retrieval time, all pieces inherit the original word's topic through the tokenizer's word IDs. Each piece keeps its own embedding for attention. When no word survives filtering, the raw caption is encoded and its pieces use the dominant document topic. Padding is excluded from the score.

## License

See LICENSE.
