# LangChain Assistant Chatbot 🤖

A Streamlit-based chatbot that leverages LangChain to answer questions about LangSmith documentation, Wikipedia, and scientific papers from arXiv. It uses Ollama local LLMs and embeddings for fast, private inference.

---

## Features

- Search LangSmith docs with FAISS vector search powered by Ollama embeddings
- Query Wikipedia for general knowledge
- Find relevant academic papers on arXiv
- Interactive chat UI with user and assistant message styling and chat history

---

## Prerequisites

- Python 3.8 or newer
- [Ollama local AI server](https://ollama.com/) running on your machine (default API endpoint `http://localhost:11434`)
- Git (optional, for cloning this repo)

---

## Setup & Run

1. **Clone this repository**

git clone <your-repo-url>
cd <project-folder>


2. **Create and activate a virtual environment**

python -m venv venv

On Windows:
venv\Scripts\activate

On macOS/Linux:
source venv/bin/activate


3. **Install Python dependencies**

pip install -r requirements.txt


4. **Install and start Ollama local server**

- Download from https://ollama.com/ and install
- Start the Ollama server using the desktop app or run:
  ```
  ollama serve
  ```
- Pull a model for inference, e.g.,
  ```
  ollama pull llama2
  ```


5. **Start the Streamlit chatbot app**

streamlit run app.py

Replace `app.py` with your actual Python script filename.

---

## Usage

- Enter your questions in the chat input box
- The assistant uses Wikipedia, arXiv, and LangSmith docs to respond
- Chat history is preserved during the session

---

## Notes

- Ensure the Ollama server is running locally on `localhost:11434` before starting the app
- Customize or add more tools by modifying the `setup_tools` function

---

## License

Specify your license here.

---

Feel free to contribute issues or improvements!
