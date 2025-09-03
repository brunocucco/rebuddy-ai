# ReBuddy - AI-Powered Science Research Assistant

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FF6B6B?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/)
[![LangChain](https://img.shields.io/badge/LangChain-00FF00?style=for-the-badge&logo=langchain&logoColor=black)](https://langchain.com/)

> Transform your research workflow with AI-powered insights from thousands of up-to-date research papers. Built by a scientist for scientists.

## 🧠 Features

### **Intelligent Literature Retrieval**
- **Multi-source Search**: Query arXiv, Crossref, Wikipedia and more simultaneously.
- **Smart Ranking**: Relevance scoring for research papers.
- **Concurrent API Calls**: Parallel search across multiple sources.

### **Advanced AI Processing**
- **RAG Pipeline**: Retrieval-Augmented Generation for contextualize responses.
- **Multi-Model Support**: Choose from Flan-T5, Mistral, Llama-2, and more.
- **Context-Aware Responses**: Answers backed by state-of-the-art research.

### **Professional User Experience**
- **User interface**: Modern and responsive design.
- **Interactive Elements**: Progress tracking, metrics dashboard, document cards.
- **Mobile Optimized**: Works perfectly on all devices.
- **Performance Settings**: Configurable search behavior and model selection.

### **Research Analytics**
- **Performance Metrics**: Response time, papers found, sources analyzed.
- **Document Insights**: Relevance scores, source tracking, content analysis.
- **Comprehensive Dashboard**: Visual analysis of research papers used.

## 🔍 Tech Stack

### **Core Libraries**
- **Streamlit**: Fast and reliable web UI for prototyping.
- **LangChain**: RAG pipeline and document processing.
- **Hugging Face**: State-of-the-art transformer models.
- **FAISS**: Vector database and similarity search and indexing.
- **Requests**: HTTP client for API interactions.
- **PyPDF2/pdfminer**: PDF text extraction.

### **AI Models**
- **Mistral 7B**: The default choice. Instruction-tuned model for excellent responses.
- **Flan-T5 Series**: Large, XL, and XXL variants for different use cases.
- **Llama-2 Series**: 7B and 13B models for comprehensive content.
- **Mixtral 8x7B**: State-of-the-art performance (requires a lot of memory).

### **Data Sources**
- **ArXiv API**: Physics, mathematics, computer science papers, ...
- **Crossref API**: Academic papers from thousands of publishers.
- **Wikipedia API**: General knowledge and context. Always has lower scoring.
- **Extandable**: Easily extandable to any scientific literature API.

## 🔧 Project Structure
```
chatbot/
├── rebuddy.py             # Main application with all functionalities.
├── visualizations.py      # Dashboard and visualization functions.
├── requirements.txt       # Python dependencies.
├── README.md              # This file.
└── GoogleColab/           # Optimized version for free T4-GPU via GoogleColab.
    ├── Notebook.ipynb     # Contains general instructions to set-up GoogleColab.
    ├── rebuddy.py         # Optimized version for T4-GPU.
    ├── visualizations.py  # Same as the other one.
```

## Running the Application

### **Locally**
On your bash terminal:
```bash
pip install -r requirements.txt
streamlit run rebuddy.py
```

### **Google Colab**
Check the Google Colab folder. Copy all its contents to the Google Colab platform. You can use the T4-GPU for free.
Open the jupyter notebook and execute it cell-by-cell. A Ngrok and Huggingface tokens are necessary to run via GC.
The tokens will be requested when executing the notebook cells and will be deleted at the end of GC runtime.

### **Performance Settings**
Access these settings in the sidebar:
- **PDF Downloads**: Enable/disable full PDF content extraction.
- **Concurrent Search**: Enable/disable parallel API calls.
- **GPU Acceleration**: Use GPU for faster model inference.
- **Papers per Source**: Configure number of papers retrieved (100-10000).

## 📖 Usage Examples

### **Basic Science Questions**
```
"What are the latest developments in quantum computing?"
"How does CRISPR gene editing work?"
"What are excitons?"
"What is natural language processing?"
```

## 🔧 Configuration

### **Model Selection**
The application supports multiple AI models with different capabilities:

| Model | Memory | Speed | Quality | Best For |
|-------|--------|-------|---------|----------|
| **Mistral 7B** | **~12GB** | **Medium** | **Excellent** | **The default choice** |
| Mixtral 8x7B | ~14GB | Slow | State-of-the-art | Best performance |
| Flan-T5-Large | ~0.8GB | Fast | Good Q&A | Quick responses |
| Flan-T5-XL | ~2.9GB | Medium | Better summaries | Balanced performance |
| Flan-T5-XXL | ~6GB | Slow | Excellent | Comprehensive content |
| Llama-2-7B | ~6.7GB | Medium | Great conversations | Interactive Q&A |
| Llama-2-13B | ~13GB | Slow | Excellent | Detailed explanations |

## Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   User Query    │───▶│  Multi-Source    │───▶│  Vector Store   │
│                 │    │   Retrieval      │    │   (FAISS)       │
│                 │    │ (ArXiv, Crossref,│    │                 │
│                 │    │   Wikipedia, ...)│    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
                       ┌──────────────────┐    ┌─────────────────┐
                       │   Document       │    │  Context        │
                       │ Summarization    │    │  Retrieval      │
                       │   (BART)         │    │  (Smart Chunk   │
                       └──────────────────┘    │  Selection)     │
                                │              └─────────────────┘
                                └──────────┬─────────────┘
                                           ▼
                                  ┌─────────────────┐
                                  │   AI Answer     │
                                  │ Generation      │
                                  │                 │
                                  │                 │
                                  └─────────────────┘
```

## 📝 License
This project is protected under the terms impose on its license.
See the [LICENSE](LICENSE) file for more details.

![License](https://img.shields.io/badge/license-Custom-lightgrey.svg)
