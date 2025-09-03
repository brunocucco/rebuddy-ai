from __future__ import annotations 
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Dict
import asyncio
import concurrent.futures
import time
import psutil

import streamlit as st
import requests
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from collections import Counter

# Import visualization functions
from visualizations import display_dashboard

# NLTK setup - ensure required data is available
try:
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        try:
            nltk.download('punkt', quiet=True)
            st.info("📚 Downloaded NLTK punkt tokenizer")
        except:
            nltk.download('popular', quiet=True)
            st.info("📚 Downloaded NLTK popular package (includes punkt)")
except Exception as e:
    st.warning(f"⚠️ NLTK setup failed: {e}")

try:
    import PyPDF2  # type: ignore
    _PDF_BACKEND = 'PyPDF2'
except Exception:
    try:
        import pdfminer.high_level  # type: ignore
        _PDF_BACKEND = 'pdfminer'
    except Exception:
        _PDF_BACKEND = None


def _extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    # Extract textual content from a PDF represented as a byte string.
    if not pdf_bytes or _PDF_BACKEND is None:
        return ""

    try:
        if _PDF_BACKEND == 'PyPDF2':
            import io
            from PyPDF2 import PdfReader  
            reader = PdfReader(io.BytesIO(pdf_bytes))
            text = []
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
            return "\n".join(text)
        elif _PDF_BACKEND == 'pdfminer':
            from pdfminer.high_level import extract_text  
            import io
            with io.BytesIO(pdf_bytes) as fp:
                return extract_text(fp)
    except Exception:
        return ""
    return ""


def _download_and_extract_pdf(pdf_url: str) -> str:
    # Download a PDF from the provided URL and return its textual content.

    if not pdf_url:
        return ""
    
    try:
        resp = requests.get(pdf_url, timeout=PDF_DOWNLOAD_TIMEOUT, stream=True)
        resp.raise_for_status()
        
        content_length = resp.headers.get('content-length')
        if content_length and int(content_length) > 10 * 1024 * 1024:  
            st.warning(f"PDF too large ({int(content_length) // (1024*1024)}MB), skipping for speed")
            return ""
        
        # Download content
        content = resp.content
        
        # Limit content size for processing speed
        if len(content) > 5 * 1024 * 1024:  
            st.info(f"PDF content limited to 5MB for processing speed")
            content = content[:5 * 1024 * 1024]
        
        # Extract text
        extracted_text = _extract_text_from_pdf_bytes(content)
        
        # Limit extracted text length for vector processing speed
        if len(extracted_text) > 50000: 
            st.info(f"Extracted text limited to 50K characters for processing speed")
            extracted_text = extracted_text[:50000]
        
        return extracted_text
        
    except requests.exceptions.Timeout:
        st.warning(f"PDF download timed out after {PDF_DOWNLOAD_TIMEOUT}s")
        return ""
    except Exception as e:
        st.warning(f"PDF download failed: {str(e)[:100]}...")
        return ""

# Primary model for inference.
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"

# Summarization model – distilled BART model works quickly.
SUMMARIZER_MODEL = "facebook/bart-large-cnn"

# Set to True to enable PDF downloads (slower but more comprehensive)
ENABLE_PDF_DOWNLOAD = False

# Set to True to enable concurrent API calls (faster parallel searches)
ENABLE_CONCURRENT_SEARCH = True

# Fast, fixed timeout settings (in seconds) - optimized for speed and API friendliness
ARXIV_TIMEOUT = 8
CROSSREF_TIMEOUT = 8
WIKIPEDIA_TIMEOUT = 6
PDF_DOWNLOAD_TIMEOUT = 12  
OVERALL_SEARCH_TIMEOUT = 15  

# Basic list of English stop words for query cleaning. This list is kept intentionally short.
STOP_WORDS = {
    "the", "is", "and", "or", "in", "of", "for", "to", "with", "a",
    "an", "on", "we", "it", "this", "that", "are", "am", "be", "what",
    "how", "about", "which", "who", "whom", "whose", "when", "where",
    "why", "can", "could", "would", "should", "does", "do", "did",
}

# Vector Store
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder() -> SentenceTransformerEmbeddings:
    # Load and cache the sentence transformer embedder for the vector store.
    # Check if GPU acceleration is enabled
    if st.session_state.get('enable_gpu', False):
        try:
            import torch
            if torch.cuda.is_available():
                st.info("🚀 Loading embeddings on GPU for faster processing")
            else:
                st.info("ℹ️ GPU requested but not available, using CPU")
        except ImportError:
            st.info("ℹ️ PyTorch not available, using CPU")
    else:
        st.info("ℹ️ Loading embeddings on CPU")
    
    return SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")


def build_vector_store(docs: List['SourceDocument']) -> FAISS:
    # Build an in‑memory FAISS vector store from a list of SourceDocuments.
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300, separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""])
    langchain_docs: List[Document] = []
    for src_doc in docs:
        content = src_doc.content or src_doc.abstract
        if not content:
            continue
        # Split content into chunks
        chunks = splitter.split_text(content)
        for chunk in chunks:
            metadata = {
                "title": src_doc.title, 
                "source": src_doc.source, 
                "link": src_doc.link,
                "authors": src_doc.metadata.get("authors", []),
                "published_date": src_doc.metadata.get("published_date", ""),
                "categories": src_doc.metadata.get("categories", []) or src_doc.metadata.get("subjects", []),
                "journal": src_doc.metadata.get("journal", ""),
                "doi": src_doc.metadata.get("doi", ""),
                "license": src_doc.metadata.get("license", "")
            }
            langchain_docs.append(Document(page_content=chunk, metadata=metadata))
    if not langchain_docs:
        # create empty vector store if no documents exist
        embedder = load_embedder()
        return FAISS.from_documents([], embedder)
    embedder = load_embedder()
    return FAISS.from_documents(langchain_docs, embedder)


def retrieve_relevant_context(vector_store: FAISS, question: str, k: int = 8) -> tuple[str, list]:
    # Retrieve the most relevant chunks from the vector store for a given question.
    if not vector_store:
        return "", []
    
    # Get more candidates initially for better selection
    retriever = vector_store.as_retriever(search_kwargs={"k": int(min(k * 1.5, 15))})
    results = retriever.get_relevant_documents(question)
    
    if not results:
        return "", []
    
    similarity_scores = []
    for i, doc in enumerate(results):
        # Convert rank to similarity score (higher rank = higher similarity)
        similarity_score = 1.0 - (i / len(results))  
        similarity_scores.append((doc, similarity_score))
    
    # Smart chunk selection.
    scored_chunks = []
    for doc, similarity_score in similarity_scores:
        content = doc.page_content.strip()
        if len(content) < 100:  # Skip very short chunks
            continue
            
        score = similarity_score * 10  
        
        question_words = question.lower().split()
        for word in question_words:
            if word in content.lower():
                score += 2
                
        # Bonus for chunks that explain concepts (contain explanatory phrases)
        explanatory_phrases = ['is a', 'are', 'refers to', 'defined as', 'concept', 'phenomenon', 'occurs when', 'happens when', 'consists of', 'composed of', 'characterized by', 'exhibits', 'shows', 'demonstrates']
        for phrase in explanatory_phrases:
            if phrase in content.lower():
                score += 1
                
        if any(word in content.lower() for word in ['mechanism', 'formation', 'behavior', 'properties', 'characteristics', 'structure', 'interaction']):
            score += 2
                
        content_length = len(content)
        if content_length > 800:  # Limit chunk length to prevent overflow
            content = content[:800] + "..."
            content_length = 800
        score += min(content_length / 100, 3)  
        
        scored_chunks.append((doc, score, content, similarity_score))
    
    # Sort by score and take top k
    scored_chunks.sort(key=lambda x: x[1], reverse=True)
    top_chunks = scored_chunks[:k]
    
    # Combine chunks with better formatting and length control
    combined_content = "\n\n---\n\n".join([chunk[2] for chunk in top_chunks])
    
    # Final length check to prevent token overflow.
    selected_model = st.session_state.get('selected_model', 'mistral')

    if selected_model in ['flan-t5-large', 'flan-t5-xl']:
        max_context_length = 2000  # Previous conservative limit for smaller models
        st.info(f" Using conservative context limit ({max_context_length} chars) for {selected_model}")
    else:
        max_context_length = 8000  # Higher limit for larger models like Mistral 7B

    if len(combined_content) > max_context_length:
        combined_content = combined_content[:max_context_length] + "..."
        st.info(f"📝 Context length limited to {max_context_length} characters to prevent token overflow")
    
    # Return both content and similarity data for dashboard
    similarity_data = [(chunk[0], chunk[3]) for chunk in top_chunks] 
    
    return combined_content, similarity_data


def _extract_search_terms(query: str) -> str:
    # Convert a full user query into a simplified search string.
    import re

    # Split on non‑word characters and lowercase each token
    tokens = re.split(r"\W+", query.lower())
    keywords = [tok for tok in tokens if tok and tok not in STOP_WORDS]
    return " ".join(keywords) if keywords else query


def _has_contradictory_language(answer: str) -> bool:
    # Generic quality check for contradictory or unclear language in answers.
    answer_lower = answer.lower()
    incomplete_endings = [',', ':', ';', 'and', 'but', 'however', 'moreover', 
                          'furthermore', 'additionally', 'strikingly', 'thus', 'therefore']
    
    if any(answer.strip().endswith(ending) for ending in incomplete_endings):
        return True
    
    # Check for contradictory language using intelligent pattern analysis
    sentences = answer.split('.')
    for sentence in sentences:
        sentence_lower = sentence.lower().strip()
        if len(sentence_lower) < 10:  # Skip very short sentences
            continue
            
        words = sentence_lower.split()
        
        opposite_pairs = []
        for i, word in enumerate(words):
            # Look for words that might indicate opposite concepts
            if word in ['weak', 'low', 'small', 'decreases', 'negative']:
                opposite_pairs.append((word, 'opposite'))
            elif word in ['strong', 'high', 'large', 'increases', 'positive']:
                opposite_pairs.append((word, 'opposite'))
        
        if len(opposite_pairs) >= 2:
            logical_connectors = ['but', 'however', 'while', 'although', 'yet', 'whereas', 'in contrast']
            has_connector = any(connector in sentence_lower for connector in logical_connectors)
            
            if not has_connector and len(words) < 25:
                return True
    
    words = answer_lower.split()
    
    # Check for excessive repetition of the same word in close proximity
    for i in range(len(words) - 2):
        if words[i] == words[i+1] == words[i+2]:
            return True
    
    for sentence in sentences:
        if len(sentence.split()) > 40: 
            return True
    
    return False


@dataclass
class SourceDocument:
    # Container for a retrieved document from an external source.
    title: str
    abstract: str
    source: str  # e.g. "arXiv" or "Crossref"
    link: str = ""
    content: str = ""
    metadata: dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}



def retrieve_arxiv(query: str, max_results: int = 5, enable_pdf_download: bool = False) -> List[SourceDocument]:
    # Query the arXiv API for papers relevant to the provided query.
    api_url = (
        "http://export.arxiv.org/api/query?search_query=all:" + requests.utils.quote(query)
        + f"&start=0&max_results={max_results}"
    )
    try:
        # Reduced timeout for faster failure handling
        response = requests.get(api_url, timeout=ARXIV_TIMEOUT)
        response.raise_for_status()
    except Exception as err:
        # Log the error and return an empty list if network is unavailable
        st.warning(f"ArXiv retrieval failed: {err}")
        return []

    try:
        feed = ET.fromstring(response.text)
    except ET.ParseError:
        st.warning("Failed to parse arXiv response.")
        return []

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    docs: List[SourceDocument] = []
    
    entries = feed.findall("atom:entry", ns)
    st.info(f"🔍 ArXiv found {len(entries)} entries, requesting max {max_results}")
    
    for entry in entries[:max_results]:  # Limit to max_results
        title_el = entry.find("atom:title", ns)
        summary_el = entry.find("atom:summary", ns)
        link_el = entry.find("atom:id", ns)
        title = title_el.text.strip() if title_el is not None else "Untitled"
        abstract = summary_el.text.strip() if summary_el is not None else ""
        link = link_el.text.strip() if link_el is not None else ""
        
        # Extract additional metadata
        authors = []
        for author_el in entry.findall("atom:author/atom:name", ns):
            if author_el.text:
                authors.append(author_el.text.strip())
        
        published_el = entry.find("atom:published", ns)
        published_date = published_el.text.strip() if published_el is not None else ""
        
        categories = []
        for category_el in entry.findall("atom:category", ns):
            if category_el.attrib.get('term'):
                categories.append(category_el.attrib['term'])
        
        full_text = ""
        if enable_pdf_download:
            pdf_link = ""
            for l in entry.findall('atom:link', ns):
                if l.attrib.get('type') == 'application/pdf':
                    pdf_link = l.attrib.get('href', '')
                    break

            if pdf_link:
                full_text = _download_and_extract_pdf(pdf_link)

        metadata = {
            "authors": authors,
            "published_date": published_date,
            "categories": categories,
            "source": "arXiv",
            "link": link
        }
        
        docs.append(SourceDocument(
            title=title, 
            abstract=abstract, 
            source="arXiv", 
            link=link, 
            content=full_text,
            metadata=metadata
        ))
    return docs


def retrieve_crossref(query: str, max_results: int = 5, enable_pdf_download: bool = False) -> List[SourceDocument]:
    # Query the Crossref REST API for academic papers matching the search term.
    api_url = (
        "https://api.crossref.org/works?query="
        + requests.utils.quote(query)
        + f"&rows={max_results}"
        + "&select=DOI,title,abstract,author,published-print,container-title,type"
        + "&sort=published"
        + "&order=desc"
    )
    
    for attempt in range(2):
        try:
            # Add delay to prevent rate limiting
            if attempt > 0:
                time.sleep(2)  
            
            response = requests.get(api_url, timeout=CROSSREF_TIMEOUT)
            response.raise_for_status()
            break
        except requests.exceptions.Timeout:
            if attempt == 0:
                st.warning(f"Crossref timeout (attempt {attempt + 1}/2), retrying...")
                continue
            else:
                st.warning("Crossref retrieval timed out after retry")
                return []
        except Exception as err:
            st.warning(f"Crossref retrieval failed: {err}")
            return []
    else:
        st.warning("Crossref retrieval failed after all attempts")
        return []

    try:
        data = response.json()
    except json.JSONDecodeError:
        st.warning("Failed to parse Crossref response.")
        return []

    docs: List[SourceDocument] = []
    items = data.get("message", {}).get("items", [])
    
    st.info(f"🔍 Crossref found {len(items)} hits, requesting max {max_results}")
    
    if not items:
        st.warning("Crossref returned no results")
        return []
    
    try:
        for item in items[:max_results]:
            if not item:
                continue
                
            title = ""
            if "title" in item and item["title"]:
                if isinstance(item["title"], list):
                    title = item["title"][0] if item["title"] else "Untitled"
                else:
                    title = item["title"]
            title = title.strip() if title else "Untitled"
            
            # Extract abstract
            abstract = item.get("abstract", "").strip()
            
            # Extract DOI
            doi = item.get("DOI", "").strip()
            link = f"https://doi.org/{doi}" if doi else ""
            
            # Extract authors
            authors = []
            if "author" in item and item["author"]:
                for author in item["author"]:
                    if author.get("given") and author.get("family"):
                        authors.append(f"{author['given']} {author['family']}")
                    elif author.get("name"):
                        authors.append(author["name"])
            
            # Extract publication date
            published_date = ""
            if "published-print" in item and item["published-print"]:
                date_parts = item["published-print"]["date-parts"][0]
                if date_parts:
                    published_date = str(date_parts[0])  # Year
            
            # Extract journal name
            journal = ""
            if "container-title" in item and item["container-title"]:
                if isinstance(item["container-title"], list):
                    journal = item["container-title"][0] if item["container-title"] else ""
                else:
                    journal = item["container-title"]
            
            paper_type = item.get("type", "")
            
            full_text = ""
            
            # Create enhanced metadata
            metadata = {
                "authors": authors,
                "published_date": published_date,
                "journal": journal,
                "paper_type": paper_type,
                "doi": doi,
                "source": "Crossref",
                "link": link
            }
            
            docs.append(SourceDocument(
                title=title, 
                abstract=abstract, 
                source="Crossref", 
                link=link, 
                content=full_text,
                metadata=metadata
            ))
    except Exception as e:
        st.warning(f"Error processing Crossref results: {e}")
        pass
    
    return docs


def retrieve_wikipedia(query: str) -> List[SourceDocument]:
    # Retrieve a summary of a topic from Wikipedia.
    try:
        search_url = "https://en.wikipedia.org/w/api.php"
        search_params = {
            'action': 'query',
            'list': 'search',
            'srsearch': query,
            'format': 'json',
            'utf8': 1,
        }

        search_resp = requests.get(search_url, params=search_params, timeout=WIKIPEDIA_TIMEOUT)
        search_resp.raise_for_status()
        search_data = search_resp.json()
        search_results = search_data.get('query', {}).get('search', [])
        if not search_results:
            return []
        title = search_results[0].get('title', '').strip()
        if not title:
            return []

        from urllib.parse import quote
        summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title)}"

        summary_resp = requests.get(summary_url, timeout=WIKIPEDIA_TIMEOUT)
        summary_resp.raise_for_status()
        page = summary_resp.json()
        extract = page.get('extract', '').strip()
        if not extract:
            return []
        link = page.get('content_urls', {}).get('desktop', {}).get('page', '')
        return [SourceDocument(title=title, abstract=extract, source="Wikipedia", link=link, content=extract)]
    except Exception:
        return []


def retrieve_science_documents(query: str) -> List[SourceDocument]:
    # Aggregate results from multiple preprint servers for a given query.
    search_term = _extract_search_terms(query)
    docs: List[SourceDocument] = []
    
    if ENABLE_CONCURRENT_SEARCH:
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                arxiv_future = executor.submit(retrieve_arxiv, search_term, st.session_state.max_results_per_source, st.session_state.enable_pdf_download)
                crossref_future = executor.submit(retrieve_crossref, search_term, st.session_state.max_results_per_source, st.session_state.enable_pdf_download)
                wiki_future = executor.submit(retrieve_wikipedia, search_term)
                
                try:
                    arxiv_docs = arxiv_future.result(timeout=OVERALL_SEARCH_TIMEOUT)
                except concurrent.futures.TimeoutError:
                    st.warning("ArXiv search timed out")
                    arxiv_docs = []
                except Exception as e:
                    st.warning(f"ArXiv search failed: {e}")
                    arxiv_docs = []
                    
                try:
                    crossref_docs = crossref_future.result(timeout=OVERALL_SEARCH_TIMEOUT)
                except concurrent.futures.TimeoutError:
                    st.warning("Crossref search timed out")
                    crossref_docs = []
                except Exception as e:
                    st.warning(f"Crossref search failed: {e}")
                    crossref_docs = []
                    
                try:
                    wiki_docs = wiki_future.result(timeout=OVERALL_SEARCH_TIMEOUT)
                except concurrent.futures.TimeoutError:
                    st.warning("Wikipedia search timed out")
                    wiki_docs = []
                except Exception as e:
                    st.warning(f"Wikipedia search failed: {e}")
                    wiki_docs = []
        except Exception as e:
            st.warning(f"Concurrent search failed, falling back to sequential: {e}")

            arxiv_docs = retrieve_arxiv(search_term, st.session_state.max_results_per_source, st.session_state.enable_pdf_download)
            crossref_docs = retrieve_crossref(search_term, st.session_state.max_results_per_source, st.session_state.enable_pdf_download)
            wiki_docs = retrieve_wikipedia(search_term)
    else:
        arxiv_docs = retrieve_arxiv(search_term, st.session_state.max_results_per_source, st.session_state.enable_pdf_download)
        crossref_docs = retrieve_crossref(search_term, st.session_state.max_results_per_source, st.session_state.enable_pdf_download)
        wiki_docs = retrieve_wikipedia(search_term)
    
    docs.extend(arxiv_docs)
    docs.extend(crossref_docs)
    
    if len(docs) < 3 and wiki_docs:
        wiki_docs[0].abstract = wiki_docs[0].abstract[:500] + "..." if len(wiki_docs[0].abstract) > 500 else wiki_docs[0].abstract
        wiki_docs[0].content = wiki_docs[0].content[:500] + "..." if len(wiki_docs[0].content) > 500 else wiki_docs[0].content
        docs.extend(wiki_docs)
        st.info(f"📚 Added Wikipedia content (total papers: {len(docs)})")
    
    return docs

# Summarization and Q&A
@st.cache_resource(show_spinner="Loading summarization model...")
def load_summarizer():
    # Instantiate and cache a transformer summarization pipeline.
    device = 0 if st.session_state.get('enable_gpu', False) else -1  # 0 for GPU, -1 for CPU
    
    device_info = "GPU" if device == 0 else "CPU"
    st.info(f"🔍 Loading summarization model on {device_info}")
    
    return pipeline("summarization", model=SUMMARIZER_MODEL, device=device)


@st.cache_resource(show_spinner="Loading question‑answering model...")
def load_qa_model():
    # Instantiate and cache the HuggingFace question‑answering pipeline.
    selected_model = st.session_state.get('selected_model', 'mistral')
    
    # Map model names to actual model IDs
    model_mapping = {
        "flan-t5-large": "google/flan-t5-large",
        "flan-t5-xl": "google/flan-t5-xl", 
        "flan-t5-xxl": "google/flan-t5-xxl",
        "t0pp": "bigscience/T0pp",
        "t5-11b": "google/t5-11b",
        "ul2": "google/ul2",
        "flan-ul2": "google/flan-ul2",
        "llama-2-7b": "meta-llama/Llama-2-7b-chat-hf",
        "llama-2-13b": "meta-llama/Llama-2-13b-chat-hf",
        "mistral": "mistralai/Mistral-7B-Instruct-v0.2",
        "mixtral": "mistralai/Mixtral-8x7B-Instruct-v0.1"
    }
    
    model_id = model_mapping.get(selected_model, "mistralai/Mistral-7B-Instruct-v0.2")
    
    st.info(f"🔍 Loading model: {model_id}")
    
    # Determine the correct pipeline type based on model family
    if any(model in model_id.lower() for model in ["mistral", "mixtral", "llama"]):
        # These are text generation models, not text2text-generation
        pipeline_type = "text-generation"
    else:
        # T5 and other models use text2text-generation
        pipeline_type = "text2text-generation"
    
    # Check if GPU acceleration is enabled
    device = 0 if st.session_state.get('enable_gpu', False) else -1  # 0 for GPU, -1 for CPU
    
    # Use the appropriate pipeline configuration
    if pipeline_type == "text-generation":
        hf_pipe = pipeline(
            pipeline_type,
            model=model_id,
            tokenizer=model_id,
            device=device,
            max_new_tokens=256,  
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
        )
        device_info = "GPU" if device == 0 else "CPU"
    else:
        # For text2text-generation models (T5, etc.)
        hf_pipe = pipeline(
            pipeline_type,
            model=model_id,
            tokenizer=model_id,
            device=device,
        )
        device_info = "GPU" if device == 0 else "CPU"
        st.info(f"🔍 Using {device_info} for text2text-generation model")
    
    test_prompt = "Write a 2-sentence summary about physics."
    test_result = hf_pipe(test_prompt)
    
    if isinstance(test_result, list) and len(test_result) > 0:
        test_text = test_result[0].get('generated_text', '') if isinstance(test_result[0], dict) else str(test_result[0])
        if len(test_text) < 20:  # Very short response
            st.warning("🔍 Test generation produced very short output, model may have issues")

            st.info("🔍 Trying alternative model...")
            alt_model = "google/flan-t5-base"
            st.info(f"🔍 Loading alternative model: {alt_model}")

            device = 0 if st.session_state.get('enable_gpu', False) else -1 
            
            alt_pipe = pipeline("text2text-generation", model=alt_model, tokenizer=alt_model, device=device)
            alt_test = alt_pipe(test_prompt)
            st.info(f"🔍 Alternative model test result: {alt_test}")
            if isinstance(alt_test, list) and len(alt_test) > 0:
                alt_text = alt_test[0].get('generated_text', '') if isinstance(alt_test[0], dict) else str(alt_test[0])
                if len(alt_text) >= 20:
                    st.success("🔍 Alternative model working better, using it instead")
                    return alt_pipe
            else:
                st.success("Model Initialized!")
        else:
            st.success("Model Initialized!")
    else:
        st.warning("🔍 Test generation format unexpected, model may have issues")
    
    return hf_pipe

@st.cache_resource(show_spinner="Loading enhanced summary model...")
def load_summary_model():
    # Instantiate and cache a specialized model for comprehensive summaries.
    import time
    import psutil
    
    memory = psutil.virtual_memory()
    st.info(f"🔍 Available memory: {memory.available / (1024**3):.1f} GB")
    
    if memory.available < 2 * (1024**3):  # Less than 2GB available
        st.warning("🔍 Low memory detected, using smaller model...")
        selected_model = 'flan-t5-base'
    else:
        selected_model = st.session_state.get('selected_model', 'mistral')
    
    model_mapping = {
        "flan-t5-large": "google/flan-t5-large",
        "flan-t5-xl": "google/flan-t5-xl", 
        "flan-t5-xxl": "google/flan-t5-xxl",
        "t0pp": "bigscience/T0pp",
        "t5-11b": "google/t5-11b",
        "ul2": "google/ul2",
        "flan-ul2": "google/flan-ul2",
        "llama-2-7b": "meta-llama/Llama-2-7b-chat-hf",
        "llama-2-13b": "meta-llama/Llama-2-13b-chat-hf",
        "mistral": "mistralai/Mistral-7B-Instruct-v0.2",
        "mixtral": "mistralai/Mixtral-8x7B-Instruct-v0.1"
    }
    
    model_id = model_mapping.get(selected_model, "mistralai/Mistral-7B-Instruct-v0.2")
    
    st.info(f"🔍 Loading summary model: {model_id} (selected: {selected_model})")
    
    start_time = time.time()
    timeout = 300  
    
    try:
        if any(model in model_id.lower() for model in ["mistral", "mixtral", "llama"]):
            pipeline_type = "text-generation"
            st.info("🔍 Using text-generation pipeline for instruction-tuned model")
        else:
            pipeline_type = "text2text-generation"
            st.info("🔍 Using text2text-generation pipeline for T5-based model")
        
        device = 0 if st.session_state.get('enable_gpu', False) else -1  # 0 for GPU, -1 for CPU
        
        if pipeline_type == "text-generation":
            hf_pipe = pipeline(
                pipeline_type,
                model=model_id,
                tokenizer=model_id,
                device=device,
                max_new_tokens=512,  
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
            )
            device_info = "GPU" if device == 0 else "CPU"
            st.info(f"🔍 Applied text-generation specific parameters for better output (using {device_info})")
        else:
            hf_pipe = pipeline(
                pipeline_type,
                model=model_id,
                tokenizer=model_id,
                device=device,
            )
            device_info = "GPU" if device == 0 else "CPU"
            st.info(f"🔍 Using {device_info} for text2text-generation summary model")
        
        if time.time() - start_time > timeout:
            st.warning("🔍 Model loading took too long, falling back to simpler model...")
            raise TimeoutError("Model loading timeout")
        
        st.info(f"🔍 Summary Pipeline params: max_length={hf_pipe.tokenizer.model_max_length}, min_length={hf_pipe.model.config.min_length if hasattr(hf_pipe.model.config, 'min_length') else 'N/A'}")
        
        st.info(f"🔍 Pipeline config: {hf_pipe.model.config}")
        st.info(f"🔍 Pipeline tokenizer: {hf_pipe.tokenizer}")
        
        test_prompt = "Write a 2-sentence summary about physics."
        test_result = hf_pipe(test_prompt)
        st.info(f"🔍 Test generation result: {test_result}")
        
        if isinstance(test_result, list) and len(test_result) > 0:
            test_text = test_result[0].get('generated_text', '') if isinstance(test_result[0], dict) else str(test_result[0])
            if len(test_text) < 20:  # Very short response
                st.warning("🔍 Test generation produced very short output, model may have issues")
            else:
                st.success("🔍 Test generation successful, model appears to be working")
        else:
            st.warning("🔍 Test generation format unexpected, model may have issues")
        
        return hf_pipe
        
    except Exception as e:
        st.warning(f"Failed to load primary model {model_id}: {e}")
        st.info("🔍 Falling back to simpler model...")
        
        try:
            fallback_model = "google/flan-t5-base"
            st.info(f"🔍 Loading fallback model: {fallback_model}")
            
            hf_pipe = pipeline(
                "text2text-generation",
                model=fallback_model,
                tokenizer=fallback_model,
                max_length=1024,
                min_length=100,
                num_beams=2,
                early_stopping=False,
                do_sample=True,
                temperature=0.8,
            )
            
            st.info(f"🔍 Fallback model loaded successfully")
            return hf_pipe
            
        except Exception as fallback_e:
            st.error(f"Failed to load fallback model: {fallback_e}")
            # Try to load the model directly without pipeline
            try:
                st.info("🔍 Attempting to load model directly...")
                from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
                
                tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
                model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
                
                # Create a simple wrapper
                class SimpleModel:
                    def __init__(self, model, tokenizer):
                        self.model = model
                        self.tokenizer = tokenizer
                    
                    def __call__(self, prompt):
                        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
                        outputs = self.model.generate(
                            **inputs,
                            max_length=1024,
                            min_length=100,
                            num_beams=2,
                            early_stopping=False,
                            do_sample=True,
                            temperature=0.8,
                        )
                        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                        
                        if result.startswith(prompt):
                            result = result[len(prompt):].strip()
                        
                        return [{"generated_text": result}]
                
                simple_model = SimpleModel(model, tokenizer)
                st.info("🔍 Simple model wrapper created successfully")
                return simple_model
                
            except Exception as direct_e:
                st.error(f"Failed to load model directly: {direct_e}")
                st.error("🔍 All model loading attempts failed")
                return None


def summarize_documents(docs: List[SourceDocument], summarizer) -> str:
    # Summarize a list of documents into a concise context string.
    if not docs:
        return ""

    query = st.session_state.get('query', '')
    keywords = _extract_search_terms(query).split()
    if not keywords:
        text_pool = " ".join([doc.title + " " + doc.abstract for doc in docs])
        keywords = list({tok.lower() for tok in text_pool.split() if len(tok) > 3})[:5]

    def relevance(doc: SourceDocument) -> int:
        text = (doc.content or doc.abstract or '').lower()
        score = 0
        for kw in keywords:
            score += text.count(kw)
        return score

    # Sort documents descending by relevance
    ranked_docs = sorted(docs, key=relevance, reverse=True)

    # Limit the number of documents used for summarization to avoid overwhelming the summarizer.
    top_docs = ranked_docs[: min(5, len(ranked_docs))]

    summaries = []
    for doc in top_docs:
        content = doc.content or doc.abstract
        if not content:
            continue
        # Truncate long texts to fit within the summarizer's context window
        truncated = content[:3000]
        try:
            result = summarizer(truncated, max_length=150, min_length=40, do_sample=False)
            summary = result[0]['summary_text'].strip()
        except Exception as err:
            st.warning(f"Summarization failed on document '{doc.title}': {err}")
            summary = truncated[:500]
        summaries.append(f"{doc.title}: {summary}")

    if not summaries:
        return ""
    if len(summaries) == 1:
        return summaries[0]
    combined_summaries = "\n\n".join(summaries)
    try:
        final = summarizer(combined_summaries, max_length=200, min_length=60, do_sample=False)
        return final[0]["summary_text"].strip()
    except Exception as err:
        st.warning(f"Hierarchical summarization failed: {err}")
        return combined_summaries

# Streamlit UI
def load_custom_css():
    # Load custom CSS for professional styling.
    st.markdown("""
    <style>
        /* Global Styles */
        .main {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        
        /* Header Styling */
        .main-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem 0;
            border-radius: 0 0 20px 20px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.1);
            margin-bottom: 2rem;
        }
        
        .header-title {
            font-size: 3.5rem;
            font-weight: 800;
            background: linear-gradient(45deg, #ffffff, #f0f8ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 0.5rem;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        
        .header-subtitle {
            font-size: 1.2rem;
            color: #ffffff;
            text-align: center;
            opacity: 0.9;
            font-weight: 300;
        }
        
        /* Message Styling */
        .stChatMessage {
            background: transparent !important;
            border: none !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        
        /* Input Styling */
        .stChatInput {
            background: rgba(255, 255, 255, 0.9) !important;
            border: 2px solid #667eea !important;
            border-radius: 25px !important;
            padding: 1rem 1.5rem !important;
            font-size: 1.1rem !important;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.2) !important;
            position: sticky !important;
            bottom: 0 !important;
            z-index: 1000 !important;
        }
        
        .stChatInput:focus {
            border-color: #764ba2 !important;
            box-shadow: 0 4px 20px rgba(118, 75, 162, 0.3) !important;
        }
        
        /* Metrics and Stats */
        .metrics-container {
            display: flex;
            justify-content: space-around;
            margin: 2rem 0;
            flex-wrap: wrap;
            gap: 1rem;
        }
        
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 15px;
            text-align: center;
            min-width: 150px;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
            transition: transform 0.3s ease;
        }
        
        .metric-card:hover {
            transform: translateY(-5px);
        }
        
        .metric-value {
            font-size: 2rem;
            font-weight: bold;
            margin-bottom: 0.5rem;
        }
        
        .metric-label {
            font-size: 0.9rem;
            opacity: 0.9;
        }
        
        /* Document Cards */
        .document-card {
            background: white;
            border-radius: 15px;
            padding: 1.5rem;
            margin: 1rem 0;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            border-left: 5px solid #667eea;
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }
        
        .document-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        }
        
        .document-title {
            font-size: 1.2rem;
            font-weight: bold;
            color: #333;
            margin-bottom: 0.5rem;
        }
        
        .document-source {
            display: inline-block;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 0.3rem 0.8rem;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: bold;
            margin-bottom: 1rem;
        }
        
        .document-abstract {
            color: #666;
            line-height: 1.6;
            margin-bottom: 1rem;
        }
        
        .document-link {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 0.5rem 1rem;
            border-radius: 20px;
            text-decoration: none;
            display: inline-block;
            font-weight: bold;
            transition: transform 0.3s ease;
        }
        
        .document-link:hover {
            transform: translateY(-2px);
            text-decoration: none;
            color: white;
        }
        
        /* Progress Indicators */
        .progress-container {
            background: rgba(255, 255, 255, 0.9);
            border-radius: 15px;
            padding: 1.5rem;
            margin: 1rem 0;
            text-align: center;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            border: 2px solid #667eea;
            transition: all 0.3s ease;
        }
        
        .progress-step {
            display: inline-block;
            margin: 0 1rem;
            text-align: center;
            transition: all 0.3s ease;
        }
        
        .progress-icon {
            font-size: 2rem;
            margin-bottom: 0.5rem;
            transition: transform 0.3s ease;
        }
        
        .progress-text {
            font-size: 0.9rem;
            color: #666;
            font-weight: 500;
        }
        
        /* Completed progress steps */
        .progress-step.completed .progress-icon {
            color: #28a745;
            transform: scale(1.1);
        }
        
        .progress-step.completed .progress-text {
            color: #28a745;
            font-weight: bold;
        }
        
        /* Current progress step */
        .progress-step.current .progress-icon {
            color: #667eea;
            animation: pulse 2s infinite;
        }
        
        @keyframes pulse {
            0% { transform: scale(1); }
            50% { transform: scale(1.1); }
            100% { transform: scale(1); }
        }
        
        /* Responsive Design */
        @media (max-width: 768px) {
            .header-title {
                font-size: 2.5rem;
            }
            
            .metrics-container {
                flex-direction: column;
                align-items: center;
            }
            
            .metric-card {
                width: 100%;
                max-width: 300px;
            }
            
            .progress-step {
                margin: 0 0.5rem;
            }
            
            .progress-text {
                font-size: 0.8rem;
            }
        }
    </style>
    """, unsafe_allow_html=True)

def create_header():
    pass

def create_metrics_dashboard(docs, processing_time):
    st.markdown("### 📊 Research Analytics")
    
    if not docs:
        st.info("No documents found to analyze.")
        return
    
    papers_found = len(docs)
    sources = len(set(doc.source for doc in docs))
    words_analyzed = sum(len((doc.content if doc.content else doc.abstract).split()) for doc in docs)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Papers Found", papers_found)
    
    with col2:
        st.metric("Sources", sources)
    
    with col3:
        st.metric("Words Analyzed", f"{words_analyzed:,}")
    
    with col4:
        st.metric("Response Time", f"{processing_time:.1f}s")

def create_document_cards(docs):
    # Create and display document cards.
    st.markdown("### 📚 Research Papers Found")
    
    if not docs:
        st.info("No research papers found.")
        return
    
    for i, doc in enumerate(docs):
        relevance_score = max(0.1, 1.0 - (i * 0.15))  
        
        with st.container():
            st.markdown(f"""
            <div style="border: 1px solid #e0e0e0; border-radius: 8px; padding: 16px; margin: 8px 0; background: white;">
                <h4 style="margin: 0 0 8px 0; color: #1f77b4;">{doc.title}</h4>
                <p style="margin: 0 0 8px 0; color: #666; font-size: 14px;"><strong>Source:</strong> {doc.source}</p>
                <p style="margin: 0 0 12px 0; color: #333; line-height: 1.5;">{doc.abstract[:200]}{'...' if len(doc.abstract) > 200 else ''}</p>
                <div style="display: flex; justify-content: space-between; align-items: center; margin: 8px 0;">
                    <span style="color: #666; font-size: 14px;"><strong>Content Length:</strong> {len(doc.content) if doc.content else len(doc.abstract)} characters</span>
                    <span style="color: #1f77b4; font-weight: bold; background: #f0f8ff; padding: 4px 8px; border-radius: 4px;">Relevance: {relevance_score:.2f}</span>
                </div>
                {f'<a href="{doc.link}" target="_blank" style="color: #1f77b4; text-decoration: none;">🔗 View Paper</a>' if doc.link else '<span style="color: #999;">No link available</span>'}
            </div>
            """, unsafe_allow_html=True)

def display_paper_metadata(docs: List[SourceDocument]):
    # Display enhanced metadata for retrieved papers in an organized format.
    if not docs:
        return
    
    # Group papers by source for better organization
    arxiv_papers = [doc for doc in docs if doc.source == "arXiv"]
    crossref_papers = [doc for doc in docs if doc.source == "Crossref"]
    wiki_papers = [doc for doc in docs if doc.source == "Wikipedia"]
    
    st.subheader("📚 Retrieved Research Papers")
    
    # Show summary counts
    col1, col2, col3 = st.columns(3)
    with col1:
        if arxiv_papers:
            st.info(f"📄 ArXiv: {len(arxiv_papers)} papers")
    with col2:
        if crossref_papers:
            st.info(f"🔗 Crossref: {len(crossref_papers)} papers")
    with col3:
        if wiki_papers:
            st.info(f"📖 Wikipedia: {len(wiki_papers)} summary")
    
    # ArXiv papers (expandable)
    if arxiv_papers:
        with st.expander(f"📄 ArXiv Papers ({len(arxiv_papers)})", expanded=False):
            for i, doc in enumerate(arxiv_papers, 1):
                st.markdown(f"**{i}. {doc.title}**")
                st.markdown(f"*Abstract:* {doc.abstract[:200]}{'...' if len(doc.abstract) > 200 else ''}")
                
                col1, col2 = st.columns(2)
                with col1:
                    if doc.metadata and doc.metadata.get("authors"):
                        st.markdown(f"**Authors:** {', '.join(doc.metadata['authors'][:2])}{'...' if len(doc.metadata['authors']) > 2 else ''}")
                    if doc.metadata and doc.metadata.get("published_date"):
                        try:
                            from datetime import datetime
                            date_obj = datetime.fromisoformat(doc.metadata["published_date"].replace('Z', '+00:00'))
                            st.markdown(f"**Published:** {date_obj.strftime('%B %Y')}")
                        except:
                            st.markdown(f"**Published:** {doc.metadata['published_date']}")
                
                with col2:
                    if doc.metadata and doc.metadata.get("categories"):
                        st.markdown(f"**Categories:** {', '.join(doc.metadata['categories'][:2])}{'...' if len(doc.metadata['categories']) > 2 else ''}")
                    if doc.link:
                        st.markdown(f"**Link:** [{doc.link}]({doc.link})")
                
                st.divider()
    
    # Crossref papers (expandable)
    if crossref_papers:
        with st.expander(f"🔗 Crossref Papers ({len(crossref_papers)})", expanded=False):
            for i, doc in enumerate(crossref_papers, 1):
                st.markdown(f"**{i}. {doc.title}**")
                st.markdown(f"*Abstract:* {doc.abstract[:200]}{'...' if len(doc.abstract) > 200 else ''}")
                
                col1, col2 = st.columns(2)
                with col1:
                    if doc.metadata and doc.metadata.get("authors"):
                        st.markdown(f"**Authors:** {', '.join(doc.metadata['authors'][:2])}{'...' if len(doc.metadata['authors']) > 2 else ''}")
                    if doc.metadata and doc.metadata.get("published_date"):
                        st.markdown(f"**Published:** {doc.metadata['published_date']}")
                
                with col2:
                    if doc.metadata and doc.metadata.get("journal"):
                        st.markdown(f"**Journal:** {doc.metadata['journal']}")
                    if doc.metadata and doc.metadata.get("doi"):
                        st.markdown(f"**DOI:** {doc.metadata['doi']}")
                    if doc.link:
                        st.markdown(f"**Link:** [{doc.link}]({doc.link})")
                
                st.divider()
    
    # Wikipedia summary (expandable)
    if wiki_papers:
        with st.expander(f"📖 Wikipedia Summary", expanded=False):
            doc = wiki_papers[0]
            st.markdown(f"**{doc.title}**")
            st.markdown(f"*Summary:* {doc.abstract}")
            if doc.link:
                st.markdown(f"**Link:** [{doc.link}]({doc.link})")
    
    if any(doc.content for doc in docs):
        st.info("📄 Some papers have full PDF content available (PDF downloads enabled)")
    else:
        st.info("📝 All papers show abstracts only (PDF downloads disabled for speed)")
    


def format_prompt_for_model(prompt: str, model_type: str) -> str:
    # Format prompts appropriately for different model types.
    if model_type == "text-generation":
        enhanced_prompt = f"{prompt}\n\nProvide a direct, flowing answer without structural markers like 'Paragraph 1:', 'Section 2:', or similar numbering."
        formatted_prompt = f"<s>[INST] {enhanced_prompt} [/INST]"
        return formatted_prompt
    else:
        return prompt

def clean_model_output(text: str, prompt: str) -> str:
    # Clean up model output by removing prompt repetition and instruction markers.
    if text.startswith(prompt):
        text = text[len(prompt):].strip()
    
    instruction_markers = [
        "Answer:", "Response:", "Output:", "Here's", "Here is", 
        "A:", "Q:", "Question:", "Prompt:", "Input:", "[/INST]"
    ]
    
    for marker in instruction_markers:
        if marker in text:
            marker_index = text.find(marker)
            if marker_index != -1:
                text = text[marker_index + len(marker):].strip()
                break
    
    if prompt in text:
        text = text.replace(prompt, "").strip()
    
    formatted_prompts = [
        f"<s>[INST] {prompt} [/INST]",
        f"[INST] {prompt} [/INST]",
        f"<s>[INST] {prompt}",
        f"[INST] {prompt}"
    ]
    
    for formatted_prompt in formatted_prompts:
        if formatted_prompt in text:
            text = text.replace(formatted_prompt, "").strip()
            break
    
    text = text.strip()
    
    return text

def _call_model_with_fallback(model, prompt: str, max_retries: int = 2) -> str:
    result = _call_model(model, prompt)
    result = clean_model_output(result, prompt)
    
    # Check if the result is too short
    if len(result) < 100:  
        st.warning(f"🔍 Primary model generated very short response ({len(result)} chars), trying fallback...")
        
        # Try with a different model if available
        fallback_models = [
            "google/flan-t5-large",
            "google/flan-t5-base",
            "google/t5-base"
        ]
        
        for i, fallback_model_id in enumerate(fallback_models[:max_retries]):
            try:
                st.info(f"🔍 Trying fallback model {i+1}: {fallback_model_id}")
                
                device = 0 if st.session_state.get('enable_gpu', False) else -1  # 0 for GPU, -1 for CPU
                
                fallback_pipe = pipeline(
                    "text2text-generation",
                    model=fallback_model_id,
                    tokenizer=fallback_model_id,
                    device=device,
                    max_length=1024,
                    min_length=100,
                    num_beams=2,
                    early_stopping=False,
                    do_sample=True,
                    temperature=0.8,
                )
                
                fallback_result = _call_model(fallback_pipe, prompt)
                fallback_result = clean_model_output(fallback_result, prompt)
                
                if len(fallback_result) > len(result):
                    st.success(f"✅ Fallback model {i+1} generated better response: {len(fallback_result)} chars")
                    return fallback_result
                else:
                    st.warning(f"⚠️ Fallback model {i+1} also generated short response: {len(fallback_result)} chars")
                    
            except Exception as e:
                st.warning(f"⚠️ Fallback model {i+1} failed: {e}")
                continue
    
    return result


def _call_model(model, prompt: str) -> str:
    # Helper function to call either a LangChain model or a direct pipeline.
    if model is None:
        return "Error: Model failed to load. Please try again or select a different model."
    
    try:
        model_type = "text-generation" if hasattr(model, 'task') and model.task == 'text-generation' else "text2text-generation"
        
        formatted_prompt = format_prompt_for_model(prompt, model_type)

        if hasattr(model, 'invoke'):
            result = model.invoke(formatted_prompt)
            st.info(f"🔍 LangChain result type: {type(result)}")
            return result
        else:
            if hasattr(model, 'generate'):
                inputs = model.tokenizer(formatted_prompt, return_tensors="pt", truncation=True, max_length=512)
                
                # Set generation parameters
                generation_config = {
                    'max_length': 1024,
                    'min_length': 100,
                    'num_beams': 2,
                    'early_stopping': False,
                    'do_sample': True,
                    'temperature': 0.8,
                }
                
                outputs = model.generate(**inputs, **generation_config)
                result = model.tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                result = clean_model_output(result, prompt)
                
                # Apply safeguard: Ensure the generated text ends with exactly one single dot
                result = result.strip()
                if not result.endswith('.'):
                    last_period_index = result.rfind('.')
                    if last_period_index != -1:
                        result = result[:last_period_index + 1]
                        st.info("🔒 Safeguard applied: Generated text truncated to last complete sentence")
                    else:
                        result = result + "."
                        st.info("🔒 Safeguard applied: Added period to complete the generated text")
                
                st.info(f"🔍 Generate method result: {result[:100]}...")
                return result
            else:
                result = model(formatted_prompt)
                st.info(f"🔍 Pipeline result type: {type(result)}")
                st.info(f"🔍 Pipeline result: {result}")
                
                if isinstance(result, list) and len(result) > 0:
                    if isinstance(result[0], dict) and 'generated_text' in result[0]:
                        generated_text = result[0]['generated_text']
                    else:
                        generated_text = str(result[0])
                elif isinstance(result, dict) and 'generated_text' in result:
                    generated_text = result['generated_text']
                elif isinstance(result, str):
                    generated_text = result
                else:
                    st.warning(f"🔍 Unexpected result format: {type(result)}")
                    generated_text = str(result)
                
                generated_text = clean_model_output(generated_text, prompt)
                
                # Apply safeguard: Ensure the generated text ends with exactly one single dot
                generated_text = generated_text.strip()
                if not generated_text.endswith('.'):
                    last_period_index = generated_text.rfind('.')
                    if last_period_index != -1:
                        generated_text = generated_text[:last_period_index + 1]
                        st.info("🔒 Safeguard applied: Generated text truncated to last complete sentence")
                    else:
                        generated_text = generated_text + "."
                        st.info("🔒 Safeguard applied: Added period to complete the generated text")
                
                return generated_text
    except Exception as e:
        st.warning(f"Model call failed: {e}")
        import traceback
        st.error(f"🔍 Full error traceback: {traceback.format_exc()}")
        return f"Error generating response: {e}"

def create_paper_network_visualization(docs: List[SourceDocument], query: str):
    # Create an interactive network visualization of papers and their relationships.
    if not docs or len(docs) < 2:
        return
    
    try:
        import plotly.graph_objects as go
        import plotly.express as px
        from collections import defaultdict, Counter
        
        nodes = []
        node_colors = []
        node_sizes = []
        
        colors = {'arXiv': '#1f77b4', 'Crossref': '#ff7f0e', 'Wikipedia': '#2ca02c'}
        
        for i, doc in enumerate(docs):
            content_length = len(doc.content) if doc.content else len(doc.abstract)
            node_size = min(20, max(8, content_length / 100))  # Scale size
            
            nodes.append({
                'id': i,
                'label': doc.title[:50] + "..." if len(doc.title) > 50 else doc.title,
                'source': doc.source,
                'title': doc.title,
                'abstract': doc.abstract[:100] + "..." if len(doc.abstract) > 100 else doc.abstract
            })
            node_colors.append(colors.get(doc.source, '#666'))
            node_sizes.append(node_size)
        
        edges = []
        edge_weights = []
        
        for i in range(len(docs)):
            for j in range(i + 1, len(docs)):
                similarity = 0
                
                if docs[i].source == docs[j].source:
                    similarity += 0.3
                
                words_i = set(docs[i].abstract.lower().split()[:50])  
                words_j = set(docs[j].abstract.lower().split()[:50])
                if words_i and words_j:
                    overlap = len(words_i.intersection(words_j)) / len(words_i.union(words_j))
                    similarity += overlap * 0.7
                
                if similarity > 0.1: 
                    edges.append((i, j))
                    edge_weights.append(similarity)
        
        fig = go.Figure()
        
        for edge, weight in zip(edges, edge_weights):
            fig.add_trace(go.Scatter(
                x=[nodes[edge[0]]['id'], nodes[edge[1]]['id']],
                y=[0, 0],  
                mode='lines',
                line=dict(width=weight * 3, color='rgba(0,0,0,0.3)'),
                hoverinfo='none',
                showlegend=False
            ))
        
        fig.add_trace(go.Scatter(
            x=[node['id'] for node in nodes],
            y=[0] * len(nodes),
            mode='markers+text',
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(width=2, color='white')
            ),
            text=[node['label'] for node in nodes],
            textposition="top center",
            textfont=dict(size=8),
            hovertext=[f"<b>{node['title']}</b><br><br><b>Source:</b> {node['source']}<br><b>Abstract:</b> {node['abstract']}" for node in nodes],
            hoverinfo='text',
            name='Papers'
        ))
        
        fig.update_layout(
            title=f"Paper Network for: {query[:50]}...",
            showlegend=False,
            hovermode='closest',
            margin=dict(b=20, l=5, r=5, t=40),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor='white'
        )
        
        for source, color in colors.items():
            if any(doc.source == source for doc in docs):
                fig.add_trace(go.Scatter(
                    x=[None], y=[None],
                    mode='markers',
                    marker=dict(size=10, color=color),
                    name=source,
                    showlegend=True
                ))
        
        st.plotly_chart(fig, use_container_width=True)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Total Papers", len(docs))
        with col2:
            st.metric("🔗 Connections", len(edges))
        with col3:
            st.metric("📄 ArXiv", len([d for d in docs if d.source == "arXiv"]))
        with col4:
            st.metric("🔗 Crossref", len([d for d in docs if d.source == "Crossref"]))
            
    except ImportError:
        st.warning("📊 Install plotly for interactive visualizations: `pip install plotly`")
    except Exception as e:
        st.warning(f"📊 Visualization failed: {str(e)[:100]}...")

# Main Application

def main():
    st.set_page_config(
        page_title="ReBuddy - AI Science Assistant",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Load custom CSS
    load_custom_css()
    
    # Initialize session state for performance settings
    if "enable_pdf_download" not in st.session_state:
        st.session_state.enable_pdf_download = False
    if "enable_concurrent_search" not in st.session_state:
        st.session_state.enable_concurrent_search = True
    if "max_results_per_source" not in st.session_state:
        st.session_state.max_results_per_source = 10
    if "enable_gpu" not in st.session_state:
        st.session_state.enable_gpu = False
    
    # Performance configuration sidebar
    with st.sidebar:
        st.header("⚡ Performance Settings")
        st.markdown("Configure search performance and behavior")
        
        st.session_state.enable_pdf_download = st.checkbox(
            "📄 Enable PDF Downloads", 
            value=st.session_state.enable_pdf_download, 
            help="Download full PDFs for more comprehensive analysis (slower)"
        )
        
        st.session_state.enable_concurrent_search = st.checkbox(
            "🚀 Concurrent Search", 
            value=st.session_state.enable_concurrent_search, 
            help="Search multiple sources simultaneously (faster)"
        )
        
        st.session_state.enable_gpu = st.checkbox(
            "🚀 GPU Acceleration", 
            value=st.session_state.enable_gpu, 
            help="Use GPU for faster model inference and embeddings (if available)"
        )
        
        st.subheader("📊 Search Results")
        st.session_state.max_results_per_source = st.slider(
            "Papers per source", 
            min_value=100, 
            max_value=10000, 
            value=500,
            help="Number of papers to retrieve from each source (ArXiv, Crossref, Wikipedia)"
        )
        
        st.subheader(" AI Model Selection")
        st.markdown("Choose the AI model for text generation")
        
        if "selected_model" not in st.session_state:
            st.session_state.selected_model = "mistral"
        
        model_options = {
            "flan-t5-large": "Flan-T5 Large (770M) - Good for Q&A, limited for summaries",
            "flan-t5-xl": "Flan-T5 XL (3B) - Better for longer text, good balance",
            "flan-t5-xxl": "Flan-T5 XXL (11B) - Excellent for comprehensive content",
            "llama-2-7b": "Llama-2 7B - Great for conversations, good memory usage",
            "llama-2-13b": "Llama-2 13B - Excellent for comprehensive content",
            "mistral": "Mistral 7B - Excellent instruction following, efficient",
            "mixtral": "Mixtral 8x7B - State-of-the-art, best performance"
        }
        
        selected_model = st.selectbox(
            "Select AI Model:",
            options=list(model_options.keys()),
            index=list(model_options.keys()).index(st.session_state.selected_model),
            format_func=lambda x: model_options[x],
            help="Choose the AI model based on your needs and memory constraints"
        )
        
        st.session_state.selected_model = selected_model
        
        model_info = {
            "flan-t5-large": {"memory": "~0.8GB", "speed": "Fast", "quality": "Good for Q&A"},
            "flan-t5-xl": {"memory": "~2.9GB", "speed": "Medium", "quality": "Better for summaries"},
            "flan-t5-xxl": {"memory": "~6GB", "speed": "Slow", "quality": "Excellent for summaries"},
            "llama-2-7b": {"memory": "~6.7GB", "speed": "Medium", "quality": "Great conversations"},
            "llama-2-13b": {"memory": "~13GB", "speed": "Slow", "quality": "Excellent comprehensive content"},
            "mistral": {"memory": "~7.2GB", "speed": "Medium", "quality": "Excellent instruction following"},
            "mixtral": {"memory": "~14GB", "speed": "Slow", "quality": "State-of-the-art performance"}
        }
        
        if selected_model in model_info:
            info = model_info[selected_model]
            st.info(f"📊 **Model Info:** Memory: {info['memory']}, Speed: {info['speed']}, Quality: {info['quality']}")
            
            if "18GB" in info['memory'] or "16GB" in info['memory']:
                st.warning("⚠️ Large model selected - ensure you have sufficient memory")
            elif "14GB" in info['memory'] or "12GB" in info['memory']:
                st.info("ℹ️ Medium-large model - should work well on your M4 with 24GB")
        
        st.divider()
        
        st.subheader("🧠 Model Cache")
        if st.button("🗑️ Clear Model Cache"):
            st.cache_resource.clear()
            st.success("✅ Model cache cleared! Models will reload on next use.")
            st.rerun()
        
        if st.session_state.enable_pdf_download:
            st.warning("⚠️ PDF mode: Higher timeouts (12s PDF, 15s total) for reliability")
        else:
            st.info("⚡ Fast mode: Lower timeouts (8s API, 15s total) for speed")
    
    create_header()
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    main_container = st.container()
    
    with main_container:
        if not st.session_state.messages:
            st.markdown("""
            <div style="text-align: center; padding: 3rem 0; background: rgba(255, 255, 255, 0.9); border-radius: 20px; margin: 2rem 0;">
                <h2 style="color: #667eea; margin-bottom: 1rem;">🚀 Welcome to ReBuddy!</h2>
                <p style="color: #666; font-size: 1.1rem; line-height: 1.6; margin-bottom: 1rem;">
                    Ask any science question and I'll search through thousands of research papers, 
                    analyze the most relevant findings, and provide you with a comprehensive answer 
                    backed by the latest scientific research.
                </p>
                <p style="color: #999; font-size: 0.9rem; font-style: italic;">
                    💡 Try asking: "What are the latest developments in quantum computing?" 
                    or "How does CRISPR gene editing work?"
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Performance summary
            col1, col2, col3 = st.columns(3)
            with col1:
                st.info(f"⚡ **Search Mode:** {'Fast' if not st.session_state.enable_pdf_download else 'Comprehensive (PDFs)'}")
            with col2:
                st.info(f"🚀 **Concurrency:** {'Enabled' if st.session_state.enable_concurrent_search else 'Disabled'}")
            with col3:
                st.info(f"🚀 **GPU:** {'Enabled' if st.session_state.enable_gpu else 'Disabled'}")
        
        # Chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"], unsafe_allow_html=True)
        
        # Chat input at the bottom (always visible)
        if prompt := st.chat_input("🔬 Ask your science question here..."):
            # Add user message to chat
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Process the query
            process_query(prompt)

def process_query(query: str):
    # Process a user query and generate a response.
    import time
    start_time = time.time()
    
    query_lower = query.lower().strip()
    is_explanatory_question = any(query_lower.startswith(prefix) for prefix in [
        "what is", "what are", "how does", "how do", "why does", "why do", 
        "when does", "when do", "where does", "where do", "which", "can you explain",
        "tell me about", "describe", "define", "explain"
    ])

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        search_progress = st.progress(0)
        
        search_status = st.info("🔍 Searching for relevant research papers...")
        
        search_start = time.time()
        
        if st.session_state.enable_pdf_download:
            st.warning("⚠️ PDF downloads enabled - this will be slower but more comprehensive")
            pdf_progress = st.progress(0)
            pdf_status = st.info("📄 PDF downloads in progress...")
        
        # Step 1: Search for documents
        docs = retrieve_science_documents(query)
        search_time = time.time() - search_start
        
        search_progress.progress(25)

        if st.session_state.enable_pdf_download:
            pdf_progress.progress(100)
            pdf_status.success("✅ PDF downloads completed")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("📊 Papers Found", len(docs))
        with col2:
            st.metric("⚡ Search Time", f"{search_time:.1f}s")
        
        if not docs:
            st.warning("No research papers found for your query.")
            return
        
        # Step 2: Build vector store
        st.info("⚙️ Processing and analyzing documents...")
        
        if 'vector_store' in st.session_state:
            del st.session_state['vector_store']
            st.info("Cleared cached vector store")
        vector_store = build_vector_store(docs)
        search_progress.progress(50)
        
        # Step 3: Get context and use standard chunk retrieval for all queries
        context_chunks, similarity_data = retrieve_relevant_context(vector_store, query, k=8)  
        search_progress.progress(75)
        
        # Step 4: Process context for better QA
        st.info("📝 Processing research context...")
        
        if context_chunks:
            estimated_tokens = len(context_chunks) // 4
            max_context_length = 8000  
            
            if len(context_chunks) > max_context_length:
                st.info(f"📝 Context limited to {max_context_length} characters to prevent token overflow")
                context_chunks = context_chunks[:max_context_length]
            
            full_context = context_chunks
            st.info(f"📚 Context generated!")
        else:
            full_context = ""
            st.warning("No relevant research context found.")
        
        # Step 5: Generate answer using single approach
        st.info("🧠 Generating comprehensive explanatory answer...")
        
        qa_model = load_qa_model()
        
        # Single prompt template for all queries
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=(
                "You are an expert science educator and researcher. Provide a comprehensive, detailed answer about {question}.\n\n"
                "CRITICAL REQUIREMENTS:\n"
                "- NEVER copy exact text from research papers\n"
                "- Synthesize information into your own comprehensive understanding\n"
                "- Provide SPECIFIC scientific details, mechanisms, and examples\n"
                "- Use precise scientific terminology when appropriate\n"
                "- Explain the underlying physics/chemistry/biology clearly\n"
                "- ENSURE SCIENTIFIC ACCURACY - double-check your physics/chemistry\n\n"
                "MANDATORY STRUCTURE (4-5 paragraphs, 300-500 words total):\n"
                "Paragraph 1: Clear definition and fundamental concept explanation\n"
                "Paragraph 2: Detailed mechanism and how they form/behave\n"
                "Paragraph 3: Specific examples and applications in different materials/systems\n"
                "Paragraph 4: Why they're important in science and technology\n"
                "Paragraph 5: Current research directions and significance\n\n"
                "QUALITY REQUIREMENTS:\n"
                "- Each paragraph must be 3-4 complete, detailed sentences\n"
                "- Include specific scientific concepts, not vague descriptions\n"
                "- Explain the 'why' and 'how', not just the 'what'\n"
                "- Use analogies or examples to clarify complex concepts\n"
                "- Connect to broader scientific principles\n"
                "- Use CLEAR, CONCISE language - avoid redundant or contradictory statements\n"
                "- END with a complete, finished thought - no abrupt cutoffs\n\n"
                "LANGUAGE REQUIREMENTS:\n"
                "- Write in clear, accessible scientific language\n"
                "- Avoid overly complex or redundant phrasing\n"
                "- Ensure logical consistency throughout\n"
                "- Use precise terminology correctly\n"
                "- Make sure each sentence makes logical sense\n"
                "- Avoid contradictory statements without proper logical connectors\n\n"
                "Research Context (synthesize this information into your explanation):\n{context}\n\n"
                "IMPORTANT: Write a comprehensive, scientifically accurate explanation that a college student would find informative. "
                "Make it detailed enough that someone could actually learn something substantial about the topic. "
                "DO NOT be vague or superficial - provide real scientific depth. "
                "ENSURE your answer is complete and ends properly.\n\n"
                "Answer:"
            ),
        )
        
        prompt_text = prompt.format(context=full_context, question=query)
        
        try:
            st.info("📝 Generating comprehensive answer...")
            
            answer = _call_model_with_fallback(qa_model, prompt_text)
            
            st.info(f"📝 Generated answer length: {len(answer)} characters, sentences: {answer.count('.')}")
            
            if len(answer) < 200:
                st.warning("📝 Answer is still too short, this indicates a problem with the model or context")
            elif len(answer) > 800:
                st.info("📝 Answer is comprehensive and detailed - excellent!")
            else:
                st.info(f"📝 Answer length: {len(answer)} characters - good coverage")
            
            if answer.strip().endswith("..."):
                st.warning("Answer seems incomplete, but continuing...")
            elif not answer.strip()[0].isupper():
                st.warning("Answer format issues detected, but continuing...")
            
        except Exception as err:
            st.warning(f"Generation approach failed: {err}")
            st.info("📝 Using fallback approach...")
            try:
                answer = prompt.format(context=full_context, question=query)
                answer = _call_model_with_fallback(qa_model, answer)
                st.info(f"📝 Fallback answer length: {len(answer)} characters, sentences: {answer.count('.')}")
            except Exception as fallback_err:
                st.warning(f"Fallback approach also failed: {fallback_err}")
                answer = f"[Unable to generate answer - both approaches failed: {err}]"
        
        search_progress.progress(100)
        
        total_time = time.time() - start_time
        
        st.success(f"✅ Response generated in {total_time:.1f}s total")
        
        # Extreme case safeguard. Use NLTK to properly fix incomplete sentences
        try:
            from nltk.tokenize import sent_tokenize
            
            sentences = sent_tokenize(answer)
            
            if sentences:
                last_sentence = sentences[-1].strip()
                
                is_incomplete = (
                    not last_sentence.endswith(('.', '!', '?')) or
                    last_sentence.endswith('...') or
                    last_sentence.endswith('..') or
                    last_sentence.endswith(',') or
                    last_sentence.endswith(';') or
                    last_sentence.endswith(':') or
                    len(last_sentence.split()) < 3  
                )
                
                if is_incomplete:
                    sentences = sentences[:-1]
                    answer = ' '.join(sentences)
                    st.info("🔒 FINAL SAFEGUARD: Removed incomplete sentence using NLTK")
                else:
                    st.info("🔒 FINAL SAFEGUARD: All sentences are complete")
            else:
                st.info("🔒 FINAL SAFEGUARD: No sentences found")
                
        except Exception as e:
            st.warning(f"🔒 NLTK safeguard failed: {e}, using fallback method")
            answer = answer.strip()
            if not answer.endswith('.'):
                last_period_index = answer.rfind('.')
                if last_period_index != -1:
                    answer = answer[:last_period_index + 1]
                    st.info("🔒 FALLBACK SAFEGUARD: Answer truncated to last complete sentence")
                else:
                    answer = answer + "."
                    st.info("🔒 FALLBACK SAFEGUARD: Added period to complete the answer")
        
        # Display the answer
        message_placeholder.markdown(answer)
        
        # Add assistant message to chat
        st.session_state.messages.append({"role": "assistant", "content": answer})
        
        # Step 6: Display the dashboard with visualizations
        st.markdown("---")
        st.markdown("## 📊 **Research Analytics Dashboard**")
        st.markdown("*Visual analysis of the papers used to generate your answer*")
        
        try:
            display_dashboard(docs, similarity_data, query, answer)
        except Exception as e:
            st.error(f"❌ Dashboard generation failed: {e}")
            st.info("📊 Continuing without dashboard...")
        
        st.markdown("---")
        st.markdown("## 📋 **Research Papers Used**")
        st.markdown("*Below are the papers that contributed to your answer*")

        display_paper_metadata(docs)

        try:
            create_paper_network_visualization(docs, query)
        except Exception as e:
            st.warning(f"📊 Paper network visualization failed: {str(e)}")

        # Display the dashboard
        st.markdown("---")
        st.markdown("## 📊 **Context Statistics**")
        st.markdown("*Visualizing how the papers contributed to your answer*")
        
        try:
            display_dashboard(docs, similarity_data, query, answer)
            
        except Exception as e:
            st.error(f"❌ Dashboard generation failed: {e}")
            st.info("📊 Continuing without dashboard...")
        
        st.success("✅ Research analytics dashboard completed!")


if __name__ == "__main__":
    main()
