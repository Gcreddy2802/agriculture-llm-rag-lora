"""Train on the guide questions, using a separate evaluation file only for scoring."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model

from agri.model import ADAPTER, MODEL, REVISION
from agri.reader import label_ids, load_base, prompt
from agri.retrieval import GUIDE, load_guide

SEED = 42
EPOCHS = 4
BATCH = 4


def examples(items):
    rng = random.Random(SEED)
    rows = []
    for item in items:
        alternatives = [p for p in items if p.crop == item.crop and p != item]
        options = [item, *rng.sample(alternatives, 2)]
        rng.shuffle(options)
        rows.append((prompt(item.question, options), options.index(item) + 1))
        rows.append((prompt(item.question, rng.sample(alternatives, 3)), 0))
    return rows


def train(checkpoint):
    if not torch.cuda.is_available():
        raise RuntimeError("Select a free GPU runtime in Colab before training.")
    torch.manual_seed(SEED)
    tokenizer, model = load_base("cuda")
    labels = label_ids(tokenizer)
    rows = examples(load_guide())
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], layers_to_transform=list(range(26, 30)),
        layers_pattern="layers",
    )
    fingerprint = hashlib.sha256(GUIDE.read_bytes()).hexdigest()
    checkpoint.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(checkpoint.glob("epoch-*/state.json"))
    if checkpoints:
        folder = checkpoints[-1].parent
        state = json.loads(checkpoints[-1].read_text())
        if state["guide_sha256"] != fingerprint or state["revision"] != REVISION:
            raise ValueError("Checkpoint belongs to another guide or model revision.")
        model = PeftModel.from_pretrained(model, folder, is_trainable=True)
    else:
        state = {"model": MODEL, "revision": REVISION, "guide_sha256": fingerprint,
                 "seed": SEED, "examples": len(rows), "loss": []}
        model = get_peft_model(model, config)
    model.train()
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    state["trainable_parameters"] = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(params, lr=0.0005)
    if checkpoints:
        optimizer.load_state_dict(torch.load(folder / "optimizer.pt", weights_only=True))
    for epoch in range(len(state["loss"]), EPOCHS):
        rng = random.Random(SEED + epoch)
        batch_rows = rng.sample(rows, len(rows))
        losses = []
        for i in range(0, len(rows), BATCH):
            batch = batch_rows[i:i+BATCH]
            inputs = tokenizer([x[0] for x in batch], padding=True, return_tensors="pt").to("cuda")
            targets = torch.tensor([x[1] for x in batch], device="cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs, logits_to_keep=1).logits[:, -1, labels]
            loss = torch.nn.functional.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        state["loss"].append(sum(losses) / len(losses))
        folder = checkpoint / f"epoch-{epoch+1:02d}"
        model.save_pretrained(folder)
        torch.save(optimizer.state_dict(), folder / "optimizer.pt")
        (folder / "state.json").write_text(json.dumps(state, indent=2))
        print(f"Epoch {epoch+1}/{EPOCHS} · loss {state['loss'][-1]:.4f}", flush=True)
    model.save_pretrained(ADAPTER)
    (ADAPTER / "training.json").write_text(json.dumps(state, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    train(parser.parse_args().checkpoint)
