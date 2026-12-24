from pathlib import Path

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
BASE = Path("models/base")
ADAPTER = Path("models/adapter")

def download():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, local_dir=BASE, allow_patterns=[
        "config.json","generation_config.json","tokenizer.json","tokenizer_config.json",
        "special_tokens_map.json","model.safetensors","merges.txt","vocab.json"
    ])

if __name__=="__main__":
    download()
