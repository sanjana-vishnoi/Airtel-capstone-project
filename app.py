import json
import numpy as np
import pandas as pd
import streamlit as st
from guards import guard
from mock_llm import FALLBACK, REFUSAL, hash_embed
from rag import answer, make_chunks

@st.cache_resource
def load_resources():
    with open("outputs/rag_choice.json", "r", encoding="utf-8") as f:
        choice = json.load(f)
    kb_df = pd.read_csv("data/kb_articles.csv", dtype=str, keep_default_na=False)
    chunks = make_chunks(kb_df, choice["strategy"])
    chunk_vecs = np.vstack([hash_embed(c["text"]) for c in chunks])
    return choice, chunks, chunk_vecs

def main():
    st.set_page_config(page_title="Airtel Care Console", layout="centered")
    st.title("Airtel Care Console")

    choice, chunks, chunk_vecs = load_resources()

    if "history" not in st.session_state:
        st.session_state["history"] = []

    user_query = st.text_input("Ask the care desk", key="question")
    if st.button("Ask", key="ask"):
        decision = guard(user_query)
        if decision != "allow":
            msg = f"Blocked: {decision}"
            st.warning(msg)
            st.session_state["history"].append({"question": user_query, "reply": msg})
        else:
            reply, top_chunks = answer(
                user_query,
                chunks,
                chunk_vecs,
                k=int(choice["k"]),
                threshold=float(choice["threshold"]),
            )
            st.session_state["history"].append({"question": user_query, "reply": reply})
            if reply in (FALLBACK, REFUSAL):
                st.error(reply)
            else:
                st.success(reply)
                with st.expander("Sources"):
                    for c in top_chunks:
                        st.write(f"{c['article_id']} (sim={c['similarity']:.3f}): {c['text']}")

    st.sidebar.header("Session History")
    for item in st.session_state["history"]:
        st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['reply']}")
        st.sidebar.divider()

if __name__ == "__main__":
    main()

