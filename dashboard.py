import json
from pathlib import Path

import streamlit as st

from agri.model import ADAPTER, BASE
from agri.retrieval import CROPS, Index

st.set_page_config(page_title="Field Notes", page_icon="🌱")
st.title("Field Notes")
st.caption("Minnesota vegetable gardening · University of Minnesota Extension")
st.write("Ask about one crop at a time. " + ", ".join(CROPS).capitalize() + ".")
st.info("The reader selects a relevant passage from a small guide. Check its source before applying it.")


@st.cache_resource
def load_reader():
    from agri.reader import Reader
    return Reader()


index = Index()
available = (ADAPTER / "adapter_model.safetensors").exists() and (BASE / "model.safetensors").exists()
compare = st.checkbox("Compare with the LoRA reader", disabled=not available)
question = st.text_input("Your question", "When should I transplant peppers outdoors?", max_chars=300)
if st.button("Find an answer", type="primary"):
    candidates = index.retrieve(question)
    answer = candidates[0][0] if candidates else None
    if answer:
        st.subheader(answer.topic.capitalize())
        st.write(answer.passage)
        st.link_button("Read the source guide", answer.source)
        if compare:
            with st.spinner("Scoring the passages…"):
                selected = load_reader().choose(question, [p for p, _ in candidates])
            st.subheader("LoRA comparison")
            st.write(selected.passage)
            st.link_button("Read the LoRA selection’s source", selected.source)
    else:
        st.warning("No supported answer found. Try a question about sowing, spacing or harvesting.")
    with st.expander("Retrieved passages"):
        for item, score in candidates:
            st.write(f"{item.topic} · similarity {score:.2f}")
            st.caption(item.passage)
if Path("reports/colab-summary.json").exists():
    with st.expander("Evaluation results"):
        st.json(json.loads(Path("reports/colab-summary.json").read_text())["revised_run"])
