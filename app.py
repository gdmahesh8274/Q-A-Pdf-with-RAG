import os
import uuid
import tempfile
import streamlit as st

from RAG_Utility import process_document, answer_question

# Page configuration
st.set_page_config(
    page_title="Mana RAG",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Aesthetic UI
st.markdown("""
<style>

.block-container {
    max-width: 850px;
    padding-top: 3rem;
}

h1 {
    font-size: 3rem !important;
    font-weight: 700 !important;
    letter-spacing: -2px;
}

.stButton button {
    border-radius: 12px;
    min-height: 42px;
}

[data-testid="stChatMessage"] {
    border-radius: 16px;
    padding: 12px;
}

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128,128,128,0.15);
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# Create a new conversation
def new_chat():

    chat_id = uuid.uuid4().hex

    st.session_state.chats[chat_id] = {
        "title": "New conversation",
        "messages": [],
        "vectordb": None,
        "document_name": None
    }

    st.session_state.active_chat = chat_id


# Initialize session state
if "chats" not in st.session_state:
    st.session_state.chats = {}
    new_chat()


# Sidebar
with st.sidebar:

    st.title("Mana RAG")
    st.caption("Intelligent document assistant")

    if st.button("＋ New Chat", use_container_width=True):
        new_chat()
        st.rerun()

    st.divider()

    st.subheader("Chat History")

    for chat_id, saved_chat in reversed(
        list(st.session_state.chats.items())
    ):

        if st.button(
            saved_chat["title"],
            key=f"chat_{chat_id}",
            use_container_width=True,
            type="primary" if chat_id ==
            st.session_state.active_chat else "secondary"
        ):

            st.session_state.active_chat = chat_id
            st.rerun()

    st.divider()

    current_chat = st.session_state.chats[
        st.session_state.active_chat
    ]

    if current_chat["document_name"]:

        st.caption("Active document")

        st.success(current_chat["document_name"])

    if st.button("Clear Chat", use_container_width=True):

        current_chat["messages"] = []
        st.rerun()

    if st.button("Delete Chat", use_container_width=True):

        if current_chat["vectordb"] is not None:
            current_chat["vectordb"].delete_collection()

        del st.session_state.chats[
            st.session_state.active_chat
        ]

        if st.session_state.chats:
            st.session_state.active_chat = next(
                reversed(st.session_state.chats)
            )
        else:
            new_chat()

        st.rerun()

    st.divider()

    st.caption("Powered by Groq · LangChain · ChromaDB")


# Active conversation
chat = st.session_state.chats[
    st.session_state.active_chat
]


# Main interface
st.title("Mana RAG")

st.caption(
    "Your documents. Your questions. Instant insights."
)

st.divider()


# Welcome screen
if not chat["messages"]:

    st.markdown("### What would you like to explore?")

    st.write(
        "Attach a PDF using the attachment button "
        "below and start asking questions."
    )

    st.caption(
        "Summarize documents, explore information "
        "and discover insights."
    )


# Display previous messages
for message in chat["messages"]:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input with PDF attachment
prompt = st.chat_input(
    "Ask anything about your document...",
    accept_file=True,
    file_type=["pdf"],
    key=f"input_{st.session_state.active_chat}"
)


if prompt is not None:

    question = prompt.text.strip()

    # Process attached PDF
    if prompt.files:

        uploaded_file = prompt.files[0]

        try:

            with st.spinner("Analyzing your document..."):

                with tempfile.TemporaryDirectory() as folder:

                    file_path = os.path.join(
                        folder,
                        "document.pdf"
                    )

                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    new_db = process_document(file_path)

                if chat["vectordb"] is not None:
                    chat["vectordb"].delete_collection()

                chat["vectordb"] = new_db
                chat["document_name"] = uploaded_file.name
                chat["title"] = uploaded_file.name[:35]
                chat["messages"] = []

            st.success(
                f"Document ready: {uploaded_file.name}"
            )

        except Exception:
            st.error("Unable to process this PDF.")
            st.stop()


    # Check document availability
    if chat["vectordb"] is None:

        st.warning("Please attach a PDF first.")
        st.stop()


    # Generate answer
    if question:

        history = chat["messages"].copy()

        chat["messages"].append({
            "role": "user",
            "content": question
        })

        try:

            with st.spinner("Thinking..."):

                answer = answer_question(
                    question,
                    chat["vectordb"],
                    history
                )

            chat["messages"].append({
                "role": "assistant",
                "content": answer
            })

        except Exception:

            chat["messages"].append({
                "role": "assistant",
                "content": "Unable to generate an answer. "
                           "Please try again."
            })

    st.rerun()
    