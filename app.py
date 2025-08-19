import streamlit as st
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain_community.tools import WikipediaQueryRun, ArxivQueryRun
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_community.chat_models import ChatOllama
from langchain import hub
from langchain.memory import ConversationBufferWindowMemory


# Streamlit UI
st.set_page_config(page_title="LangChain Chatbot", layout="centered")
st.title("🧠 LangChain Chatbot")
st.write("Ask me anything about LangSmith, Wikipedia, or Arxiv topics!")

# Session state for chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Load tools only once
@st.cache_resource
def setup_tools():
    # Wikipedia Tool
    wiki_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200)
    wiki_tool = WikipediaQueryRun(api_wrapper=wiki_wrapper)

    # Arxiv Tool
    arxiv_wrapper = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
    arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)

    # LangSmith docs retriever
    loader = WebBaseLoader("https://docs.smith.langchain.com/")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = text_splitter.split_documents(docs)
    vectordb = FAISS.from_documents(split_docs, OllamaEmbeddings())
    retriever = vectordb.as_retriever()
    retriever_tool = create_retriever_tool(
        retriever,
        "langsmith_search",
        "Search for information about LangSmith. For any questions about LangSmith, you must use this tool!"
    )

    return [wiki_tool, arxiv_tool, retriever_tool]

tools = setup_tools()

# LLM
llm = ChatOllama(model="llama2", temperature=0)
memory = ConversationBufferWindowMemory(k=3, return_messages=True)

# Prompt template from LangChain hub
prompt = hub.pull("hwchase17/openai-functions-agent")

# Create Agent
agent = create_openai_tools_agent(llm=llm, tools=tools, prompt=prompt)
agent_executor = AgentExecutor(  memory=memory,agent=agent, tools=tools, verbose=True, return_intermediate_steps=True )

# User input
user_input = st.chat_input("Ask a question...")

# Display chat history
for msg in st.session_state.chat_history:
    st.chat_message(msg["role"]).markdown(msg["content"])

if user_input:
    st.chat_message("user").markdown(user_input)
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = agent_executor.invoke({"input": user_input})
                answer = result["output"]
                steps = result.get("intermediate_steps", [])
                tool_used_info = ""
                for step in steps:
                    tool_used_info += f"🔧 **Tool Used**: `{step[0].tool}`\n\n"
                    tool_used_info += f"📥 **Tool Input**: `{step[0].tool_input}`\n"
                    tool_used_info += f"📤 **Tool Output**: `{step[1]}`\n\n"    
            except Exception as e:
                answer = f"❌ Error: {str(e)}"

            st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            # st.json(memory.buffer)
            # st.markdown("---")
            # st.markdown("### 🔍 Tool Debug Info")
            # st.markdown(tool_used_info)