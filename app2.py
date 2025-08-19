import streamlit as st
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_community.chat_models import ChatOllama
from langchain import hub
from langchain.tools import Tool

# --------------------- Streamlit UI Setup ---------------------
st.set_page_config(page_title="LangChain Chatbot 🤖", layout="centered")
st.title("🤖 LangChain Assistant")
st.caption("Ask me anything about LangSmith, Wikipedia, or Arxiv papers!")

# Chat style
st.markdown("""
    <style>
    .chat-bubble {
        background-color: #f1f2f6;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 10px;
        max-width: 80%;
    }
    .user-msg {
        background-color: #d1f7c4;
        margin-left: auto;
    }
    .assistant-msg {
        background-color: #f0f0f0;
        margin-right: auto;
    }
    .chat-container {
        max-height: 500px;
        overflow-y: auto;
        padding: 1rem;
        border: 1px solid #ddd;
        border-radius: 10px;
        background-color: #ffffff;
    }
    </style>
""", unsafe_allow_html=True)

# Chat History State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --------------------- Tools Setup ---------------------
@st.cache_resource
def setup_tools():
    # Wikipedia Tool
    wiki_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200)
    wiki_tool = Tool(
        name="wikipedia_search",
        func=wiki_wrapper.run,
        description="Search Wikipedia for general knowledge queries."
    )

    # Arxiv Tool
    arxiv_wrapper = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
    arxiv_tool = Tool(
        name="arxiv_search",
        func=arxiv_wrapper.run,
        description="Search arXiv for academic papers related to science and technology."
    )

    # LangSmith Retriever Tool
    loader = WebBaseLoader("https://docs.smith.langchain.com/")
    docs = loader.load()
    split_docs = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    vectordb = FAISS.from_documents(split_docs, OllamaEmbeddings())
    retriever = vectordb.as_retriever()

    retriever_tool = create_retriever_tool(
        retriever,
        "langsmith_search",
        "Search for information about LangSmith. For any questions about LangSmith, you must use this tool!"
    )

    return [wiki_tool, arxiv_tool, retriever_tool]

tools = setup_tools()

# --------------------- LLM + Agent Setup ---------------------
llm = ChatOllama(model="llama2", temperature=0)
prompt = hub.pull("hwchase17/openai-functions-agent")
agent = create_openai_tools_agent(llm=llm, tools=tools, prompt=prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# --------------------- Chat UI ---------------------
st.markdown('<div class="chat-container">', unsafe_allow_html=True)

# Render previous chat
for msg in st.session_state.chat_history:
    role_class = "user-msg" if msg["role"] == "user" else "assistant-msg"
    emoji = "🧑‍💻" if msg["role"] == "user" else "🤖"
    st.markdown(
        f'<div class="chat-bubble {role_class}"><strong>{emoji}</strong> {msg["content"]}</div>',
        unsafe_allow_html=True
    )

st.markdown('</div>', unsafe_allow_html=True)

# --------------------- Chat Input ---------------------
user_input = st.chat_input("Type your message here...")

if user_input:
    # Append user input
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            try:
                result = agent_executor.invoke({"input": user_input})
                answer = result["output"]
            except Exception as e:
                answer = f"❌ Error: {str(e)}"

            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()  # Refresh to show messages
