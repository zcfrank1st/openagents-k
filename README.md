# OpenAgents-K
OpenAgents-K represents a multi-agent system designed for the intelligent classification and analysis of K-line charts. Built upon the `openagents` framework, it leverages Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG) to provide specialized insights.

## 🌟 Features

- **Dispatch Agent (`dispatch_agent.py`)**: Acts as the intelligent router. It analyzes user input (prefixed with `/D`) to classify it as either K-line related or general financial text.
- **K Agent (`k_agent.py`)**: A specialist agent for K-line chart analysis. It utilizes Multimodal LLMs and RAG to interpret chart images and answer technical analysis questions.
- **Normal Agent (`normal_agent.py`)**: Handles normal text queries that are not related to K-line charts.
- **OminiRag**: A custom RAG implementation integrating `raganything` and `lightrag` for efficient information retrieval and processing.

## 🛠️ Prerequisites

- Python 3.12
- [OpenAgents](https://github.com/openagents-org/openagents)
- MinerU
- RAG-Anything
- LangChain
- Access to OpenAI-compatible APIs

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd openagents_match
    ```

2.  **Install Python dependencies:**
    (It is recommended to use a virtual environment)
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configure Environment Variables:**
    Copy `.env.example` to `.env` and fill in your API keys and configuration.
    ```bash
    cp .env.example .env
    ```
    **Key Configurations:**
    - `LLM_MODEL`, `LLM_API_URL`, `LLM_API_KEY`: For text generation.
    - `VLM_MODEL`, `VLM_API_URL`, `VLM_API_KEY`: For image analysis (K-line charts).
    - `EMBEDDING_*`: For RAG embeddings.
    - `WORKING_DIR`: Directory for RAG storage.

## 🚀 Usage

To run the system, you need to start the OpenAgents network and then launch the individual agents.

### 1. Start the Network
Navigate to the `k_networks` directory and start the network:
```bash
cd k_networks
openagents network start .
```
This will start the network on `localhost:8700`.

### 2. Start the Agents
Open separate terminal windows for each agent:

**Dispatch Agent:**
```bash
python dispatch_agent.py
```

**K Agent:**
```bash
python k_agent.py
```

**Normal Agent:**
```bash
python normal_agent.py
```

### 3. Interact
1.  Open the OpenAgents Studio at `http://localhost:8700/studio/`.
2.  Login as `admin` (password: `admin`) or `guest`.
3.  Go to the `#general` channel.
4.  Send a message with the `/D` prefix to trigger the Dispatch Agent.
    -   **Example:** `/D analyze this chart` (with an image attached for K Agent)
    -   **Example:** `/D what is the trend of AAPL?` (for Normal Agent)

## 📂 Project Structure

- `dispatch_agent.py`: Entry point for user queries.
- `k_agent.py`: Logic for K-line analysis.
- `normal_agent.py`: Logic for general queries.
- `omini_rag.py` & `omini_log.py`: Utility modules for RAG and logging.
- `k_networks/`: Configuration and data for the OpenAgents network.

## 📄 License

MIT

## P.S.
 
Need to use `omini_rag.py` to build the RAG index before running the system.