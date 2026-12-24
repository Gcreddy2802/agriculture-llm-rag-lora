"""Score each candidate using the causal model's yes/no token logits."""

from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from agri.model import ADAPTER, BASE


def prompt(question, passages):
    return ("Does this passage answer the question? 1 for yes, 0 for no.\n"
            f"Question: {question}\nPassage: {passages[0].passage}\nAnswer:")


def label_ids(tokenizer):
    ids = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(2)]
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
        inputs = self.tokenizer([prompt(question, [p]) for p in passages], padding=True,
                                return_tensors="pt").to(self.device)
        logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, self.labels[:2]]
        scores = logits[:, 1] - logits[:, 0]
        return passages[scores.argmax().item()]
