"""Score equal-length pairs in small groups, without padding the attention."""
import torch
from torch.utils.checkpoint import checkpoint


def pair_matrix(score, images, words, image_lengths, text_lengths, metadata=None, chunk=128):
    # Grouping keeps both softmax directions independent of padding.
    nr, nt = images.size(0), words.size(0)
    result, position = [], []
    index_r, index_t = {}, {}
    for i, size in enumerate(image_lengths.tolist()):
        index_r.setdefault(size, []).append(i)
    for j, size in enumerate(text_lengths.tolist()):
        index_t.setdefault(size, []).append(j)
    device = images.device

    def scorer(r, t):
        def compute(i, j, x, y):
            args = [x[i, :r], y[j, :t]]
            if metadata is not None:
                vi, vt, ids = metadata
                args.extend([vi[i], vt[j], ids[j, :t]])
            return torch.vmap(score)(*args)
        return compute

    for r, rows in index_r.items():
        for t, cols in index_t.items():
            fn = scorer(r, t)
            left = torch.tensor(rows, device=device).repeat_interleave(len(cols))
            right = torch.tensor(cols, device=device).repeat(len(rows))
            position.append(left * nt + right)
            for i, j in zip(left.split(chunk), right.split(chunk)):
                if torch.is_grad_enabled() and nr * nt > chunk:
                    # Gather inside the checkpoint so large expanded tensors can be freed.
                    values = checkpoint(fn, i, j, images, words, use_reentrant=False)
                else:
                    values = fn(i, j, images, words)
                result.append(values)
    values = torch.cat(result)
    return values.new_zeros(nr * nt).scatter(0, torch.cat(position), values).view(nr, nt)
