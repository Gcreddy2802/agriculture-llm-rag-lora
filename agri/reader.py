"""A constrained causal-LM reader. The output is a passage ID or abstention."""

from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from agri.model import ADAPTER, BASE


def prompt(question, passages):
    options = "\n".join(f"{i}. {p.passage}" for i, p in enumerate(passages, 1))
    return (
        "Choose the passage answering the question. Use 0 if none answers it.\n"
        f"Question: {question}\n{options}\nAnswer:"
    )


def label_ids(tokenizer):
    ids = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(4)]
    if any(len(tokens) != 1 for tokens in ids):
        raise ValueError("Choice labels must be single tokens")
    return [tokens[0] for tokens in ids]


def load_base(device):
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        BASE, local_files_only=True, torch_dtype=torch.float32
    ).to(device)
    return tokenizer, model


class Reader:
    def __init__(self, adapter=ADAPTER, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer, model = load_base(self.device)
        self.model = PeftModel.from_pretrained(model, Path(adapter)) if adapter else model
        self.model.eval()
        self.labels = label_ids(self.tokenizer)

    @torch.inference_mode()
    def choose(self, question, passages):
        if not passages:
            return None
        inputs = self.tokenizer(prompt(question, passages), return_tensors="pt").to(self.device)
        logits = self.model(**inputs, logits_to_keep=1).logits[0, -1]
        choice = logits[self.labels[:len(passages) + 1]].argmax().item()
        return passages[choice - 1] if choice else None
