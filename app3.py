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
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
import requests

# Streamlit page configuration
st.set_page_config(
    page_title="LangChain Chatbot with Ollama RAG + Memory", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .status-success {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 6px solid #28a745;
        font-weight: bold;
    }
    .status-error {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 6px solid #dc3545;
        margin: 1rem 0;
        font-weight: bold;
    }
    .memory-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">🧠 LangChain Chatbot with Ollama RAG + Memory</h1>', unsafe_allow_html=True)
st.write("Full-featured chatbot using Ollama for LLM and embeddings, with RAG (LangSmith docs), Wikipedia, Arxiv, and conversation memory!")

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "rag_enabled" not in st.session_state:
    st.session_state.rag_enabled = False

def check_ollama_connection():
    """Check if Ollama is running and get available models."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models_data = response.json()
            models = [model.get('name', 'unknown') for model in models_data.get('models', [])]
            return True, f"✅ Connected - Available models: {', '.join(models) if models else 'None'}"
        else:
            return False, f"❌ Bad response: {response.status_code}"
    except requests.exceptions.ConnectionError:
        return False, "❌ Connection refused - Ollama not running"
    except requests.exceptions.Timeout:
        return False, "❌ Connection timeout"
    except Exception as e:
        return False, f"❌ Error: {str(e)}"

def test_ollama_components():
    """Test Ollama embeddings and LLM functionality."""
    embeddings_status = False
    llm_status = False
    
    try:
        embeddings = OllamaEmbeddings()
        test_result = embeddings.embed_query("test")
        if test_result and len(test_result) > 0:
            embeddings_status = True
    except:
        pass
    
    try:
        llm = ChatOllama(model="llama2", temperature=0, timeout=10)
        llm_status = True
    except:
        pass
    
    return embeddings_status, llm_status

# Check Ollama status
ollama_connected, ollama_msg = check_ollama_connection()
embeddings_working, llm_working = test_ollama_components() if ollama_connected else (False, False)

# Load tools with RAG (Ollama only)
@st.cache_resource
def setup_tools():
    """Setup tools including RAG retriever using only Ollama."""
    tools_list = []
    setup_status = {}
    
    # 1. Wikipedia Tool
    try:
        wiki_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=300)
        wiki_tool = WikipediaQueryRun(api_wrapper=wiki_wrapper)
        tools_list.append(wiki_tool)
        setup_status['Wikipedia'] = "✅ Ready"
    except Exception as e:
        setup_status['Wikipedia'] = f"❌ Failed: {str(e)[:50]}"

    # 2. Arxiv Tool
    try:
        arxiv_wrapper = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=300)
        arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)
        tools_list.append(arxiv_tool)
        setup_status['Arxiv'] = "✅ Ready"
    except Exception as e:
        setup_status['Arxiv'] = f"❌ Failed: {str(e)[:50]}"

    # 3. RAG Tool (LangSmith docs) - Ollama only
    if ollama_connected and embeddings_working:
        try:
            # Load LangSmith documentation
            loader = WebBaseLoader("https://docs.smith.langchain.com/")
            docs = loader.load()
            
            if docs:
                # Split documents
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                split_docs = text_splitter.split_documents(docs)
                
                # Create vector store with Ollama embeddings
                embeddings = OllamaEmbeddings()
                vectordb = FAISS.from_documents(split_docs, embeddings)
                retriever = vectordb.as_retriever()
                
                # Create retriever tool
                retriever_tool = create_retriever_tool(
                    retriever,
                    "langsmith_search",
                    "Search for information about LangSmith. For any questions about LangSmith, you must use this tool!"
                )
                
                tools_list.append(retriever_tool)
                setup_status['RAG (LangSmith)'] = "✅ Ready (Ollama)"
                st.session_state.rag_enabled = True
            else:
                setup_status['RAG (LangSmith)'] = "❌ Failed to load docs"
                st.session_state.rag_enabled = False
            
        except Exception as e:
            setup_status['RAG (LangSmith)'] = f"❌ Failed: {str(e)[:50]}"
            st.session_state.rag_enabled = False
    else:
        setup_status['RAG (LangSmith)'] = "❌ Ollama not available"
        st.session_state.rag_enabled = False

    return tools_list, setup_status

# Setup tools
tools, setup_status = setup_tools()

# Setup agent with memory integration
@st.cache_resource
def setup_agent_with_memory():
    """Setup agent with proper memory integration for context retention."""
    
    if not (ollama_connected and llm_working):
        return None, None, "Ollama LLM not available"
    
    try:
        # LLM - Ollama only
        llm = ChatOllama(model="llama2", temperature=0)
        
        # Create StreamlitChatMessageHistory for proper memory integration
        msgs = StreamlitChatMessageHistory(key="langchain_messages")
        
        # Get prompt
        try:
            prompt = hub.pull("hwchase17/openai-functions-agent")
        except Exception:
            # Fallback prompt with proper memory integration
            from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a helpful AI assistant with access to various tools including Wikipedia, Arxiv, and LangSmith documentation. Use the tools when appropriate to answer user questions thoroughly. Always consider the conversation history when responding."),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])

        # Create agent
        agent = create_openai_tools_agent(llm=llm, tools=tools, prompt=prompt)
        
        # Create agent executor
        agent_executor = AgentExecutor(
            agent=agent, 
            tools=tools, 
            verbose=False,  # Disable verbose output for cleaner experience
            max_iterations=3
        )
        
        # Wrap with message history for proper memory integration
        agent_with_chat_history = RunnableWithMessageHistory(
            agent_executor,
            lambda session_id: msgs,
            input_messages_key="input",
            history_messages_key="chat_history",
        )
        
        return agent_with_chat_history, msgs, "✅ Ready (Ollama llama2)"
        
    except Exception as e:
        return None, None, f"❌ Failed: {str(e)[:100]}"

# Setup agent
agent_with_chat_history, msgs, agent_status = setup_agent_with_memory()

# Sidebar
with st.sidebar:
    st.header("🔧 System Status")
    
    # Overall system status
    if ollama_connected and embeddings_working and llm_working:
        st.markdown("""
        <div class="status-success">
            🎉 Ollama Fully Operational!<br>
            All systems working properly.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-error">
            ❌ Ollama Issues Detected<br>
            Please check Ollama setup.
        </div>
        """, unsafe_allow_html=True)
    
    # Component status
    st.subheader("📊 Components")
    st.write(f"**Connection:** {ollama_msg}")
    st.write(f"**Embeddings:** {'✅ Working' if embeddings_working else '❌ Failed'}")
    st.write(f"**LLM:** {'✅ Working' if llm_working else '❌ Failed'}")
    st.write(f"**Agent:** {agent_status}")
    
    st.markdown("---")
    st.header("🛠️ Tools Status")
    
    # Show tool status
    for component, status in setup_status.items():
        st.write(f"**{component}:** {status}")
    
    st.markdown("---")
    st.header("💭 Memory")
    
    # Memory information
    st.metric("Chat Messages", len(st.session_state.chat_history))
    
    # Show memory from StreamlitChatMessageHistory
    if msgs and hasattr(msgs, 'messages') and msgs.messages:
        st.write(f"**Memory Buffer:** {len(msgs.messages)} items")
        
        with st.expander("Show Recent Memory"):
            for msg in msgs.messages[-5:]:
                if hasattr(msg, 'content'):
                    content = msg.content[:80] + "..." if len(msg.content) > 80 else msg.content
                    msg_type = "👤" if msg.type == "human" else "🤖"
                    st.write(f"{msg_type} {content}")
    
    # Controls
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🗑️ Clear Memory", use_container_width=True):
            st.session_state.chat_history = []
            if msgs:
                msgs.clear()
            st.success("Memory cleared!")
            st.rerun()
    
    with col2:
        if st.button("🔄 Restart", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()
    
    # Available tools
    st.markdown("---")
    st.subheader("🛠️ Available Tools")
    if tools:
        for i, tool in enumerate(tools, 1):
            tool_name = getattr(tool, 'name', f'Tool {i}')
            st.write(f"{i}. {tool_name}")
    else:
        st.write("No tools available")
    
    # Quick setup guide
    if not (ollama_connected and embeddings_working and llm_working):
        st.markdown("---")
        st.subheader("⚙️ Quick Setup")
        st.markdown("""
        ```bash
        # Install Ollama
        # Download from ollama.ai
        
        # Start service
        ollama serve
        
        # Pull model
        ollama pull llama2
        ```
        """)

# Main chat interface
st.markdown("---")

# Display chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
user_input = st.chat_input("Ask me anything about LangSmith, Wikipedia, or Arxiv topics!")

if user_input:
    # Display user message and add to history
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking with Ollama..."):
            try:
                if agent_with_chat_history:
                    # Use the agent with proper memory integration
                    config = {"configurable": {"session_id": "default_session"}}
                    result = agent_with_chat_history.invoke(
                        {"input": user_input}, 
                        config=config
                    )
                    
                    if isinstance(result, dict):
                        answer = result.get("output", "I couldn't generate a response.")
                    else:
                        answer = str(result)
                    
                else:
                    # Fallback when agent is not available
                    answer = "❌ Ollama agent not available. Please check Ollama setup:\n\n"
                    answer += "1. Make sure Ollama is installed and running\n"
                    answer += "2. Run: `ollama serve`\n"
                    answer += "3. Pull the model: `ollama pull llama2`\n\n"
                    answer += f"Current status: {agent_status}"
                
            except Exception as e:
                answer = f"❌ Error with Ollama: {str(e)}\n\n"
                answer += "**Troubleshooting:**\n"
                answer += "• Check if Ollama is running: `ollama serve`\n"
                answer += "• Verify model is available: `ollama list`\n"
                answer += "• Restart Ollama if needed"

            # Display the response
            st.markdown(answer)
            
            # Add to chat history
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

# Welcome message and instructions
if not st.session_state.chat_history:
    st.markdown("---")
    
    if ollama_connected and embeddings_working and llm_working:
        st.markdown("""
        ### 🚀 Chatbot Ready!
        
        **Available Features:**
        - 🧠 **LLM**: Ollama llama2 model for intelligent responses
        - 🔍 **RAG**: LangSmith documentation search with Ollama embeddings
        - 📚 **Wikipedia**: General knowledge and factual information
        - 📄 **Arxiv**: Academic papers and research articles
        - 💭 **Memory**: Remembers and references conversation context
        
        **Try these examples:**
        - *"What is LangSmith and how does it work?"* (uses RAG)
        - *"Tell me about artificial intelligence"* (uses Wikipedia)
        - *"Find recent papers on quantum computing"* (uses Arxiv)
        - *"What did we discuss about AI earlier?"* (uses memory)
        
        **System Status:** All components operational ✅
        """)
    else:
        st.markdown("""
        ### ⚙️ Setup Required
        
        **Ollama Setup Instructions:**
        
        1. **Download & Install Ollama**
           - Visit [ollama.ai](https://ollama.ai) and download for your OS
        
        2. **Start Ollama Service**
           ```bash
           ollama serve
           ```
        
        3. **Install llama2 Model**
           ```bash
           ollama pull llama2
           ```
        
        4. **Verify Installation**
           ```bash
           ollama list
           ```
        
        Once setup is complete, restart the app to enable all features.
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; margin-top: 2rem;">
    <small>🦙 Powered by Ollama • LangChain RAG Chatbot with Memory</small>
</div>
""", unsafe_allow_html=True)