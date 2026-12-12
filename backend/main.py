import os
import re
import secrets
import math
from collections import Counter
from typing import TypedDict, List, Dict, Any

import pandas as pd
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

# Optional Gemini explanations; local fallback works without an API key.
GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
client = None
GEMINI_ENABLED = False
if GEMINI_API_KEY:
    try:
        from google import genai
        client = genai.Client(api_key=GEMINI_API_KEY)
        GEMINI_ENABLED = True
    except Exception:
        client = None
        GEMINI_ENABLED = False



# 1. Create the library catalogue
books = [
    ["B001", "Hands-On Machine Learning", "Aurélien Géron", "Machine Learning",
     "Practical guide to machine learning, deep learning and model building.", "Available"],

    ["B002", "Pattern Recognition and Machine Learning", "Christopher Bishop", "Machine Learning",
     "Mathematical methods and algorithms for machine learning.", "Issued"],

    ["B003", "Python Machine Learning", "Sebastian Raschka", "Machine Learning",
     "Machine learning algorithms implemented using Python.", "Available"],

    ["B004", "Deep Learning", "Ian Goodfellow", "Deep Learning",
     "Fundamentals of neural networks and deep learning.", "Available"],

    ["B005", "Deep Learning with Python", "François Chollet", "Deep Learning",
     "Practical introduction to neural networks using Python.", "Issued"],

    ["B006", "Artificial Intelligence: A Modern Approach", "Stuart Russell", "Artificial Intelligence",
     "Introduction to intelligent agents, search and reasoning.", "Available"],

    ["B007", "Life 3.0", "Max Tegmark", "Artificial Intelligence",
     "Explores the future impact of artificial intelligence.", "Available"],

    ["B008", "Computer Vision: Algorithms and Applications", "Richard Szeliski", "Computer Vision",
     "Image processing, feature detection and computer vision algorithms.", "Available"],

    ["B009", "Learning OpenCV", "Gary Bradski", "Computer Vision",
     "Computer vision techniques using the OpenCV library.", "Issued"],

    ["B010", "Multiple View Geometry", "Richard Hartley", "Computer Vision",
     "Geometric methods for computer vision and image understanding.", "Available"],

    ["B011", "Data Science from Scratch", "Joel Grus", "Data Science",
     "Introduction to data science concepts using Python.", "Available"],

    ["B012", "Python for Data Analysis", "Wes McKinney", "Data Science",
     "Data manipulation and analysis using pandas.", "Available"],

    ["B013", "Practical Statistics for Data Scientists", "Peter Bruce", "Data Science",
     "Statistical methods for data analysis and interpretation.", "Issued"],

    ["B014", "Introduction to Algorithms", "Thomas Cormen", "Algorithms",
     "Fundamental algorithms, data structures and computational analysis.", "Available"],

    ["B015", "Grokking Algorithms", "Aditya Bhargava", "Algorithms",
     "Visual introduction to algorithms and problem solving.", "Available"],

    ["B016", "The Algorithm Design Manual", "Steven Skiena", "Algorithms",
     "Practical techniques for designing efficient algorithms.", "Issued"],

    ["B017", "Database System Concepts", "Abraham Silberschatz", "Database Systems",
     "Database architecture, SQL, transactions and data management.", "Available"],

    ["B018", "Learning SQL", "Alan Beaulieu", "Database Systems",
     "SQL queries and relational database concepts.", "Available"],

    ["B019", "Fundamentals of Database Systems", "Ramez Elmasri", "Database Systems",
     "Database modelling, relational systems and database design.", "Issued"],

    ["B020", "Operating System Concepts", "Abraham Silberschatz", "Operating Systems",
     "Processes, memory management, scheduling and operating systems.", "Available"],

    ["B021", "Modern Operating Systems", "Andrew Tanenbaum", "Operating Systems",
     "Operating system architecture and resource management.", "Available"],

    ["B022", "Computer Networking", "James Kurose", "Computer Networks",
     "Network protocols, communication and internet architecture.", "Issued"],

    ["B023", "Computer Networks", "Andrew Tanenbaum", "Computer Networks",
     "Principles of computer networking and communication protocols.", "Available"],

    ["B024", "Clean Code", "Robert C. Martin", "Software Engineering",
     "Principles for writing readable and maintainable software.", "Available"],

    ["B025", "Software Engineering", "Ian Sommerville", "Software Engineering",
     "Software development processes, design and testing.", "Issued"],

    ["B026", "The Pragmatic Programmer", "David Thomas", "Software Engineering",
     "Practical software development techniques and programming practices.", "Available"],

    ["B027", "Fluent Python", "Luciano Ramalho", "Python Programming",
     "Advanced Python programming techniques and language features.", "Available"],

    ["B028", "Automate the Boring Stuff with Python", "Al Sweigart", "Python Programming",
     "Python automation for everyday tasks.", "Issued"],

    ["B029", "Think Python", "Allen Downey", "Python Programming",
     "Beginner-friendly introduction to programming using Python.", "Available"],

    ["B030", "The Hundred-Page Machine Learning Book", "Andriy Burkov", "Machine Learning",
     "Concise overview of machine learning models and methods.", "Available"],

    ["B031", "Reinforcement Learning", "Richard Sutton", "Artificial Intelligence",
     "Learning through rewards, actions and interactions with environments.", "Issued"],

    ["B032", "Natural Language Processing with Python", "Steven Bird", "Natural Language Processing",
     "Text processing, language analysis and NLP techniques.", "Available"],

    ["B033", "Speech and Language Processing", "Daniel Jurafsky", "Natural Language Processing",
     "Language technologies, speech processing and computational linguistics.", "Issued"],

    ["B034", "Information Retrieval", "Christopher Manning", "Information Retrieval",
     "Search engines, document retrieval and ranking methods.", "Available"],

    ["B035", "Designing Data-Intensive Applications", "Martin Kleppmann", "Data Engineering",
     "Distributed systems, data storage and scalable applications.", "Available"],

    ["B036", "Big Data", "Jiawei Han", "Data Engineering",
     "Data mining, large-scale data processing and analytics.", "Issued"]
]

columns = [
    "book_id", "title", "author", "subject",
    "description", "availability"
]

df = pd.DataFrame(books, columns=columns)

df.to_csv("library_catalogue.csv", index=False)



# 2. Validate catalogue
df = pd.read_csv("library_catalogue.csv")
required_columns = [
    "book_id", "title", "author",
    "subject", "description", "availability"
]
assert all(col in df.columns for col in required_columns)
assert df["book_id"].is_unique
assert set(df["availability"].unique()).issubset({"Available", "Issued"})
df = df.fillna("")


# 3. Create lightweight TF-IDF representations

def tokenize(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


catalogue_texts = (
    df["title"] + ". " +
    df["author"] + ". " +
    df["subject"] + ". " +
    df["description"]
).tolist()

tokenized_docs = [
    tokenize(text) for text in catalogue_texts
]

# Calculate document frequency
document_frequency = Counter()

for tokens in tokenized_docs:
    document_frequency.update(set(tokens))

total_documents = len(tokenized_docs)

# Calculate IDF weights
idf = {
    word: math.log(
        (total_documents + 1) / (frequency + 1)
    ) + 1
    for word, frequency in document_frequency.items()
}


def create_vector(tokens):
    counts = Counter(tokens)

    vector = {
        word: count * idf.get(word, 0)
        for word, count in counts.items()
    }

    norm = math.sqrt(
        sum(weight ** 2 for weight in vector.values())
    )

    if norm == 0:
        return {}

    return {
        word: weight / norm
        for word, weight in vector.items()
    }


book_vectors = [
    create_vector(tokens)
    for tokens in tokenized_docs
]

# 4. Define structured and semantic search tools
@tool
def catalogue_lookup_tool(
    author: str = "",
    subject: str = "",
    availability: str = "",
    limit: int = 10
) -> list:
    """Search the library catalogue using author, subject and availability filters."""
    results = df.copy()
    if author:
        results = results[
            results["author"].str.lower().str.contains(
                author.lower(), regex=False
            )
        ]
    if subject:
        results = results[
            results["subject"].str.lower() == subject.lower()
        ]
    if availability:
        results = results[
            results["availability"].str.lower() == availability.lower()
        ]
    return results.head(limit).to_dict(orient="records")
@tool
@tool
def semantic_catalogue_search_tool(
    query: str,
    top_k: int = 5
) -> list:
    """Find books with descriptions similar to the user's query."""

    query_tokens = tokenize(query)
    query_vector = create_vector(query_tokens)

    similarities = []

    for book_vector in book_vectors:
        score = sum(
            weight * book_vector.get(word, 0)
            for word, weight in query_vector.items()
        )
        similarities.append(score)

    ranked_indices = sorted(
        range(len(similarities)),
        key=lambda i: similarities[i],
        reverse=True
    )[:top_k]

    results = []

    for index in ranked_indices:
        record = df.iloc[index].to_dict()

        record["similarity_score"] = round(
            float(similarities[index]), 4
        )

        results.append(record)

    return results


# 5. Define the agent state
class LibraryState(TypedDict, total=False):
    user_query: str
    author: str
    subject: str
    availability: str
    strict_no_match: bool
    search_type: str
    tool_used: str
    results: List[Dict[str, Any]]
    previous_results: List[Dict[str, Any]]
    context_action: str
    response: str


# 6. Understand queries and handle follow-up questions
KNOWN_SUBJECTS = sorted(
    df["subject"].unique(),
    key=len,
    reverse=True
)
KNOWN_AUTHORS = sorted(
    df["author"].unique(),
    key=len,
    reverse=True
)
def understand_query(query):
    q = query.lower()
    author = ""
    subject = ""
    availability = ""
    strict_no_match = False
    # Identify author
    for name in KNOWN_AUTHORS:
        if name.lower() in q:
            author = name
            break
    # Identify known subject
    for item in KNOWN_SUBJECTS:
        if item.lower() in q:
            subject = item
            break
    # Identify availability
    if re.search(r"\b(available|in stock)\b", q):
        availability = "Available"
    elif re.search(r"\b(issued|borrowed|unavailable)\b", q):
        availability = "Issued"
    # Detect an explicitly requested but unsupported subject
    if not subject:
        match = re.search(
            r"\b(?:about|on|related to|regarding)\s+(.+?)(?:\?|$)",
            q
        )
        if match:
            requested_subject = match.group(1).strip()
            requested_subject = re.sub(
                r"^(books?|any books?)\s+",
                "",
                requested_subject
            ).strip()
            if requested_subject and requested_subject not in {
                "books", "book"
            }:
                strict_no_match = True
    return {
        "author": author,
        "subject": subject,
        "availability": availability,
        "strict_no_match": strict_no_match
    }
def context_handler(state: LibraryState):
    query = state["user_query"].lower().strip()
    previous = state.get("previous_results", [])
    follow_up_words = [
        "those", "them", "these", "previous",
        "among them", "of those", "of them"
    ]
    availability_followup = any(
        phrase in query for phrase in [
            "which are available",
            "which of those are available",
            "are any available",
            "only available",
            "show available",
            "which are issued"
        ]
    )
    is_followup = (
        any(word in query for word in follow_up_words)
        or availability_followup
    )
    if previous and is_followup:
        if re.search(r"\b(issued|borrowed|unavailable)\b", query):
            desired_status = "Issued"
        else:
            desired_status = "Available"
        filtered = [
            book for book in previous
            if book["availability"] == desired_status
        ]
        if filtered:
            message = (
                f"From your previous results, "
                f"{len(filtered)} book(s) are recorded as "
                f"{desired_status} in the catalogue."
            )
        else:
            message = (
                f"No books from your previous results are recorded "
                f"as {desired_status}."
            )
        return {
            "results": filtered,
            "context_action": "filter_previous",
            "tool_used": "conversation_memory",
            "response": message,
            "previous_results": filtered
        }
    return {
        "context_action": "new_search"
    }


# 8. Define routing, search and recommendation nodes
def query_router(state: LibraryState):
    filters = understand_query(state["user_query"])
    structured = (
        bool(filters["author"]) or bool(filters["subject"])
        or bool(filters["availability"]) or filters["strict_no_match"]
    )
    return {
        **filters,
        "search_type": "structured" if structured else "semantic"
    }


def structured_search_node(state: LibraryState):
    if state.get("strict_no_match"):
        results = []
    else:
        results = catalogue_lookup_tool.invoke({
            "author": state.get("author", ""),
            "subject": state.get("subject", ""),
            "availability": state.get("availability", ""),
            "limit": 10
        })
    return {"results": results, "tool_used": "catalogue_lookup_tool"}


def semantic_search_node(state: LibraryState):
    results = semantic_catalogue_search_tool.invoke({
        "query": state["user_query"], "top_k": 5
    })
    return {"results": results, "tool_used": "semantic_catalogue_search_tool"}


def recommendation_node(state: LibraryState):
    results = state.get("results", [])
    if not results:
        return {"response": "No matching books were found in the catalogue.",
                "previous_results": []}

    books = [{
        "title": b["title"], "author": b["author"],
        "subject": b["subject"], "availability": b["availability"],
        "description": b["description"]
    } for b in results]

    # Safe local response if Gemini is not configured or fails.
    fallback = "\n".join(
        f"- {b['title']} by {b['author']} ({b['availability']})"
        for b in books
    )
    answer = fallback

    if GEMINI_ENABLED and client is not None:
        prompt = f"""You are a helpful Library Book Discovery Assistant.
Use only these catalogue records: {books}
User query: {state['user_query']}
Explain briefly why the books are relevant. State availability exactly.
Never invent books, authors, descriptions or availability."""
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL, contents=prompt
            )
            if response.text:
                answer = response.text
        except Exception:
            pass

    return {"response": answer, "previous_results": results}


# 9. Build and compile the LangGraph workflow
def route_after_context(state: LibraryState):
    if state.get("context_action") == "filter_previous":
        return "finish"
    return "understand"
def route_search(state: LibraryState):
    if state["search_type"] == "structured":
        return "structured"
    return "semantic"
workflow = StateGraph(LibraryState)

workflow.add_node("context_handler", context_handler)
workflow.add_node("query_router", query_router)
workflow.add_node("structured_search", structured_search_node)
workflow.add_node("semantic_search", semantic_search_node)
workflow.add_node("recommendation", recommendation_node)

workflow.add_edge(START, "context_handler")

workflow.add_conditional_edges(
    "context_handler",
    route_after_context,
    {
        "finish": END,
        "understand": "query_router"
    }
)

workflow.add_conditional_edges(
    "query_router",
    route_search,
    {
        "structured": "structured_search",
        "semantic": "semantic_search"
    }
)

workflow.add_edge("structured_search", "recommendation")
workflow.add_edge("semantic_search", "recommendation")
workflow.add_edge("recommendation", END)

memory = MemorySaver()

library_agent = workflow.compile(checkpointer=memory)


# FastAPI service
api = FastAPI(title="Library Book Discovery Agent API")
API_ACCESS_TOKEN = os.getenv("API_ACCESS_TOKEN", "").strip()
if not API_ACCESS_TOKEN:
    raise RuntimeError("Set API_ACCESS_TOKEN in the Render environment variables.")

class LibraryRequest(BaseModel):
    user_query: str
    thread_id: str

@api.get("/")
def home():
    return {"status": "Library Agent API is running"}

@api.get("/health")
def health():
    return {"status": "ok"}

@api.post("/ask")
def ask_books(request: LibraryRequest, x_api_token: str = Header(default="")):
    if not secrets.compare_digest(x_api_token, API_ACCESS_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid API token")
    try:
        result = library_agent.invoke(
            {"user_query": request.user_query},
            config={"configurable": {"thread_id": request.thread_id}}
        )
        return {
            "response": result.get("response", ""),
            "results": result.get("results", []),
            "search_type": result.get("search_type", ""),
            "tool_used": result.get("tool_used", ""),
            "context_action": result.get("context_action", "")
        }
    except Exception:
        raise HTTPException(status_code=500, detail="Agent processing failed")
