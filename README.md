# Library Book Discovery Agent

An AI-powered Library Book Discovery Agent that helps users discover relevant books through natural language queries. Built using **Python, Sentence Transformers, LangGraph, FastAPI, and Streamlit**, the system combines semantic search with structured filtering to provide intelligent and relevant book recommendations.

The agent uses **Sentence-BERT (`all-MiniLM-L6-v2`)** to generate text embeddings and cosine similarity to identify books based on user queries. LangGraph orchestrates the workflow by routing queries to structured or semantic search tools. The FastAPI backend handles requests, while the Streamlit frontend provides an interactive interface for discovering books, viewing book details, saving favorites, and tracking search history.

**Key Features:**
- Natural language-based book discovery.
- Semantic search using Sentence Transformers.
- Structured search by author, subject, and availability.
- LangGraph-based query routing and workflow orchestration.
- FastAPI backend integration.
- Interactive Streamlit dashboard.
- Book details and recommendations.
- Saved books and persistent search history.
