"""Initial similarity training and exact encoder transfer to SCA."""
from pathlib import Path
import hashlib

import torch
from torch import nn

from .encoders import BertWordEncoder, ImageRegionEncoder
from .similarity import SCASimilarity
from .losses import HardestTripletRankingLoss


class InitialScore(nn.Module):
    """Use the same unfiltered score as the joint model, independently of IDF."""
    temperature = SCASimilarity.temperature
    initial_similarity = SCASimilarity.initial_similarity

    def __init__(self, config):
        super().__init__()
        d = config["embed_dim"]
        self.image_encoder = ImageRegionEncoder(config["image_dim"], d)
        self.text_encoder = BertWordEncoder(config["bert_model"], d)
        self.log_temperature = nn.Parameter(torch.tensor(9.0).log())

    def forward(self, batch):
        r = self.image_encoder(batch["images"])
        h = self.text_encoder(batch["input_ids"], batch["attention_mask"])
        from .pairs import pair_matrix
        return pair_matrix(self.initial_similarity, r, h,
                           batch["image_lengths"], batch["text_lengths"])


def warm_up(model, loader, config, device, path):
    if len(loader) == 0 or loader.batch_size < 2:
        raise ValueError("Use a batch size between two and the number of captions.")
    bert = list(model.text_encoder.bert.parameters())
    ids = {id(p) for p in bert}
    others = [p for p in model.parameters() if id(p) not in ids]
    optimizer = torch.optim.Adam([
        {"params": bert, "lr": config["bert_learning_rate"]},
        {"params": others, "lr": config["learning_rate"]},
    ])
    criterion = HardestTripletRankingLoss(config["margin"])
    model.train()
    for epoch in range(config["warmup_epochs"]):
        total = 0.0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            scores = model(batch)
            loss = criterion(scores)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach().item()
        print(f"warm-up {epoch+1}  loss {total/len(loader):.6f}", flush=True)
    torch.save({
        "image": model.image_encoder.state_dict(),
        "text": model.text_encoder.state_dict(),
        "log_scale": model.log_temperature.detach().cpu(),
        "config": config, "epoch": config["warmup_epochs"],
    }, path)


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024**2), b""):
            sha.update(block)
    return sha.hexdigest()


@torch.no_grad()
def restore(model, path, expected_digest):
    if not expected_digest or digest(path) != expected_digest:
        raise ValueError("The semantic tables and warm-up checkpoint do not match.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.image_encoder.load_state_dict(state["image"], strict=True)
    model.text_encoder.load_state_dict(state["text"], strict=True)
    target = model.similarity if hasattr(model, "similarity") else model
    target.log_temperature.copy_(state["log_scale"])
    for key, encoder in [("image", model.image_encoder), ("text", model.text_encoder)]:
        for name, value in encoder.state_dict().items():
            if not torch.equal(value.cpu(), state[key][name]):
                raise ValueError(f"Transfer failed for {key}.{name}")
    return state["config"]
