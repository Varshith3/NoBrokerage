import streamlit as st
from main import retrieve_data

st.set_page_config(page_title="NoBrokerage", layout="wide")
st.title("NoBrokerage Property Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

# display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# input box
if prompt := st.chat_input("Ask for properties... e.g. 3BHK flat in Pune under 1.2 Cr"):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching properties..."):
            answer = retrieve_data(prompt) 
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
