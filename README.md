# Field Notes · Agriculture RAG and LoRA

**Chandrashekar Reddy Gujjula** · A small, source-linked vegetable gardening assistant.

[Open in Google Colab](https://colab.research.google.com/github/Gcreddy2802/agriculture-llm-rag-lora/blob/main/Colab.ipynb)

The project uses 41 manually curated, paraphrased passages and 82 training examples. It focuses on Minnesota home vegetable gardening. It does not diagnose diseases, prescribe chemicals or forecast weather. The model is [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), pinned to revision `12fd25f77366fa6b3b4b768ec3050bf629380bac` under Apache 2.0.

## Run in the cloud

Open the notebook and choose a free GPU runtime. Run the cells in order and approve the Google Drive mount when prompted. The notebook installs packages, checks the data, downloads the model, trains four epochs, evaluates the adapter and opens an interactive question box. Checkpoints are under `MyDrive/FieldNotes/checkpoints`. Rerun the notebook to resume from the last completed epoch. Free GPU availability varies.

The notebook saves `fieldnotes-results.zip` in the same Drive folder and offers a browser download. Only the adapter, its training metadata and the evaluation report are included. The base weights and optimizer checkpoints are large and remain outside Git.

## How it works

1. A crop filter and a TF-IDF index retrieve up to three passages from [the guide](data/guide.tsv).
2. The language model receives the question and the passages. Its next-token logits select a passage number or zero for abstention. It cannot add unsupported text to a passage.
3. LoRA trains rank-eight updates to the query and value projections of the last four layers. Each guide question has a positive and a missing-answer example. The model learns from the four permitted output tokens.
4. The notebook displays the selected passage with the corresponding source. The same reader powers the optional Streamlit interface.

The [evaluation set](data/evaluation.tsv) has 24 supported paraphrases and eight out-of-scope questions. It measures retrieval recall at three, exact passage selection and abstention. It compares retrieval alone, the frozen base and the adapter. This is a small hand-authored benchmark over known topics. It cannot establish agronomic reliability or generalization to new crops. Scope checks can miss unfamiliar requests.

**Status** — Cloud training and evaluation pending. Results will be recorded after the run.

## Sources

The reference notes are original summaries of University of Minnesota Extension guides. The original pages remain with their publishers.

- [Tomatoes](https://extension.umn.edu/vegetables/growing-tomatoes)
- [Peppers](https://extension.umn.edu/vegetables/growing-peppers)
- [Peas](https://extension.umn.edu/vegetables/growing-peas)
- [Carrots and parsnips](https://extension.umn.edu/vegetables/growing-carrots-and-parsnips)
- [Cucumbers](https://extension.umn.edu/vegetables/growing-cucumbers)
- [Radishes](https://extension.umn.edu/vegetables/growing-radishes)

## Optional dashboard

On a separate machine with sufficient memory, install `requirements.txt`, run `python -m agri.model`, extract the results archive in the repository root and run `python -m streamlit run dashboard.py`. The cloud notebook provides an interactive alternative without local inference.
