import streamlit as st
import requests

st.set_page_config(page_title="PaperQA",page_icon="📚")
st.title("PaperQA")
st.caption("Ask about research abstracts • Expand a source to inspect the evidence")
k=st.sidebar.slider("Passages to retrieve",1,10,3)
if st.sidebar.button("Clear history"):
    st.session_state.history=[]
def show(row):
    with st.chat_message("user"):
        st.text(row["question"])
    with st.chat_message("assistant"):
        st.caption(row["mode"])
        st.text(row["answer"])
        for i,h in enumerate(row["sources"],1):
            with st.expander(f"[{i}] {h['title']} · {h['score']:.3f}"):
                st.write(h["text"])
                st.link_button("View paper","https://arxiv.org/abs/"+h["pid"])
for row in st.session_state.setdefault("history",[]):
    show(row)
if q:=st.chat_input("What does BERT use during pretraining?",max_chars=1200):
    try:
        with st.spinner("Looking up evidence…"):
            r=requests.post("http://127.0.0.1:8000/ask",json=dict(question=q,k=k),timeout=210)
            r.raise_for_status()
            row=dict(question=q,**r.json())
            st.session_state.history.append(row)
            show(row)
    except requests.RequestException as e:
        st.error(f"Check the API terminal. {e}")
