import json
import os
import streamlit as st
import requests
import uuid
import csv
import io
from datetime import datetime

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="LibraryBookAgent | AI Discovery",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# SECURE API CONFIGURATION
# ==================================================

try:
    API_URL = st.secrets["API_URL"].rstrip("/")
    API_TOKEN = st.secrets["API_ACCESS_TOKEN"]
except (KeyError, FileNotFoundError):
    st.error(
        "API configuration missing. Please configure "
        ".streamlit/secrets.toml."
    )
    st.stop()

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0b1220, #101c2e);
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: #101a2b;
    border-right: 1px solid #26364d;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.hero {
    padding: 32px;
    border-radius: 20px;
    background: linear-gradient(120deg, #132c42, #164e63);
    border: 1px solid #28536b;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 800;
}

.hero p {
    color: #cbdde8;
    font-size: 16px;
}

.metric-card {
    background: #162438;
    border: 1px solid #2b4059;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 12px;
}

.metric-label {
    color: #9db2c9;
    font-size: 13px;
}

.metric-value {
    color: #5eead4;
    font-size: 27px;
    font-weight: 800;
}

.book-title {
    color: #5eead4;
    font-size: 19px;
    font-weight: 700;
}

.book-info {
    color: #cbd5e1;
    font-size: 14px;
}

div.stButton > button {
    border-radius: 10px;
    border: 1px solid #2dd4bf;
    background: #123b46;
    color: white;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #0f766e;
    border-color: #5eead4;
    color: white;
}

div[data-testid="stChatMessage"] {
    background: #17263a;
    border: 1px solid #30455e;
    border-radius: 14px;
}

hr {
    border-color: #30455e;
}
/* Book details text visibility */
[data-testid="stExpander"] {
    background-color: #17243A !important;
    border: 1px solid #3B526D !important;
    border-radius: 12px !important;
}

[data-testid="stExpander"] p,
[data-testid="stExpander"] span,
[data-testid="stExpander"] label,
[data-testid="stExpander"] li,
[data-testid="stExpander"] strong,
[data-testid="stExpander"] div {
    color: #F1F5F9 !important;
}

/* Book details headings */
[data-testid="stExpander"] h1,
[data-testid="stExpander"] h2,
[data-testid="stExpander"] h3 {
    color: #5EEAD4 !important;
}

/* View Book Details button */
.stButton > button {
    color: #FFFFFF !important;
}
/* Make Already Saved button clearly visible */
.stButton button:disabled {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    background-color: #0F766E !important;
    border: 1px solid #5EEAD4 !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}
/* Force white font across the entire application */
.stApp,
.stApp p,
.stApp span,
.stApp label,
.stApp div,
.stApp li,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6,
.stApp strong,
.stApp small,
.stApp button,
.stApp input,
.stApp textarea,
.stApp select,
.stApp [data-testid="stMarkdownContainer"] *,
.stApp [data-testid="stExpander"] * {
    color: #FFFFFF !important;
}

/* Ensure disabled buttons are also readable */
.stApp button:disabled {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}
/* Input and search boxes - black text */
.stApp input,
.stApp textarea,
.stApp [data-baseweb="input"] input,
.stApp [data-baseweb="textarea"] textarea {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    background-color: #FFFFFF !important;
}

/* Input placeholders */
.stApp input::placeholder,
.stApp textarea::placeholder {
    color: #555555 !important;
    -webkit-text-fill-color: #555555 !important;
}

/* Download button - black text */
.stApp [data-testid="stDownloadButton"] button {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    background-color: #FFFFFF !important;
    font-weight: 700 !important;
}                                   
</style>
""", unsafe_allow_html=True)


# ==================================================
# PERSISTENT LOCAL STORAGE
# ==================================================

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

SAVED_FILE = os.path.join(DATA_DIR, "saved_books.json")
HISTORY_FILE = os.path.join(DATA_DIR, "search_history.json")


def load_data(filename, default):
    """Load JSON data safely; use the default if the file is missing or invalid."""
    if not os.path.exists(filename):
        return default

    try:
        with open(filename, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return default


def save_data(filename, data):
    """Persist data to a local JSON file."""
    with open(filename, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "messages": [],
    "thread_id": str(uuid.uuid4()),
    "latest_books": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Load saved books and search history from disk once per Streamlit session.
if "saved_books" not in st.session_state:
    loaded_saved_books = load_data(SAVED_FILE, {})
    st.session_state.saved_books = (
        loaded_saved_books if isinstance(loaded_saved_books, dict) else {}
    )

if "search_history" not in st.session_state:
    loaded_history = load_data(HISTORY_FILE, [])
    st.session_state.search_history = (
        loaded_history if isinstance(loaded_history, list) else []
    )

if "total_searches" not in st.session_state:
    st.session_state.total_searches = len(st.session_state.search_history)

# Migrate data from the previous session-state-only version on first run.
# This preserves existing in-memory saved books/history when this update is
# applied while the old Streamlit session is still active.
if not os.path.exists(SAVED_FILE):
    save_data(SAVED_FILE, st.session_state.saved_books)

if not os.path.exists(HISTORY_FILE):
    save_data(HISTORY_FILE, st.session_state.search_history)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def book_key(book):
    return str(
        book.get("book_id")
        or book.get("title")
        or "unknown"
    )


def save_book(book):
    st.session_state.saved_books[book_key(book)] = book
    save_data(SAVED_FILE, st.session_state.saved_books)


def remove_book(key):
    st.session_state.saved_books.pop(key, None)
    save_data(SAVED_FILE, st.session_state.saved_books)


def export_books(books):
    output = io.StringIO()

    fields = [
        "book_id",
        "title",
        "author",
        "subject",
        "availability",
        "description"
    ]

    writer = csv.DictWriter(
        output,
        fieldnames=fields,
        extrasaction="ignore"
    )

    writer.writeheader()
    writer.writerows(books)

    return output.getvalue()


def test_connection():
    try:
        response = requests.get(
            f"{API_URL}/openapi.json",
            headers={
                "x-api-token": API_TOKEN,
                "ngrok-skip-browser-warning": "true"
            },
            timeout=15
        )

        response.raise_for_status()
        return True, "Backend is reachable."

    except requests.exceptions.RequestException as e:
        return False, str(e)


def render_book(book, unique_key, show_save=True):

    title = book.get("title", "Untitled Book")
    author = book.get("author", "Unknown Author")
    subject = book.get("subject", "Not specified")
    availability = book.get("availability", "Unknown")

    with st.container(border=True):

        st.markdown(
            f'<div class="book-title">📖 {title}</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="book-info">'
            f'✍️ {author}<br>'
            f'🏷️ {subject}<br>'
            f'📌 {availability}'
            f'</div>',
            unsafe_allow_html=True
        )

        with st.expander("View complete book details"):

            st.write("**Book ID:**", book.get("book_id", "N/A"))
            st.write("**Author:**", author)
            st.write("**Subject:**", subject)
            st.write("**Availability:**", availability)

            st.write(
                "**Description:**",
                book.get("description", "No description available.")
            )

        if show_save:

            key = book_key(book)

            if key in st.session_state.saved_books:
                st.caption("❤️ Already saved")

            elif st.button(
                "♡ Save Book",
                key=f"save_{unique_key}",
                use_container_width=True
            ):
                save_book(book)
                st.toast("Book saved successfully!")
                st.rerun()


def display_book_collection(books, prefix="result"):

    if not books:
        st.info("No books found.")
        return

    authors = sorted({
        b.get("author", "")
        for b in books
        if b.get("author")
    })

    subjects = sorted({
        b.get("subject", "")
        for b in books
        if b.get("subject")
    })

    col1, col2, col3 = st.columns(3)

    with col1:
        author_filter = st.selectbox(
            "Filter by author",
            ["All"] + authors,
            key=f"{prefix}_author"
        )

    with col2:
        subject_filter = st.selectbox(
            "Filter by subject",
            ["All"] + subjects,
            key=f"{prefix}_subject"
        )

    with col3:
        availability_filter = st.selectbox(
            "Availability",
            ["All", "Available", "Unavailable"],
            key=f"{prefix}_availability"
        )

    filtered = books.copy()

    if author_filter != "All":
        filtered = [
            b for b in filtered
            if b.get("author") == author_filter
        ]

    if subject_filter != "All":
        filtered = [
            b for b in filtered
            if b.get("subject") == subject_filter
        ]

    if availability_filter != "All":

        target = availability_filter.lower()

        filtered = [
            b for b in filtered
            if target in str(
                b.get("availability", "")
            ).lower()
        ]

    sort_option = st.selectbox(
        "Sort results",
        ["Original order", "Title A-Z", "Author A-Z"],
        key=f"{prefix}_sort"
    )

    if sort_option == "Title A-Z":
        filtered.sort(
            key=lambda b: b.get("title", "").lower()
        )

    elif sort_option == "Author A-Z":
        filtered.sort(
            key=lambda b: b.get("author", "").lower()
        )

    st.caption(f"Showing {len(filtered)} of {len(books)} books")

    for i, book in enumerate(filtered):
        render_book(book, f"{prefix}_{i}")

    if filtered:
        st.download_button(
            "⬇️ Download Results as CSV",
            data=export_books(filtered),
            file_name="library_search_results.csv",
            mime="text/csv",
            key=f"{prefix}_download"
        )


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("# 📚 LibraryBookAgent")
    st.caption("AI-Powered Book Discovery")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🔍 Discover Books",
            "❤️ Saved Books",
            "🕘 Search History"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### 📊 Your Activity")

    st.metric(
        "Total Searches",
        st.session_state.total_searches
    )

    st.metric(
        "Saved Books",
        len(st.session_state.saved_books)
    )

    st.divider()

    if st.button("🔌 Test Backend Connection",
                 use_container_width=True):

        with st.spinner("Checking backend..."):
            success, message = test_connection()

        if success:
            st.success(message)
        else:
            st.error(message)

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.latest_books = []

        st.rerun()

    if st.button("Clear Search History",
                 use_container_width=True):

        st.session_state.search_history = []
        st.session_state.total_searches = 0
        save_data(HISTORY_FILE, st.session_state.search_history)
        st.rerun()

    st.divider()

    st.caption("LibraryBookAgent v2.1")
    st.caption("Powered by AI + LangGraph")


# ==================================================
# DISCOVER BOOKS
# ==================================================

if page == "🔍 Discover Books":

    st.markdown("""
    <div class="hero">
        <h1>Discover Your Next Favourite Book ✨</h1>
        <p>
        Explore knowledge, discover new authors and find
        the perfect book using AI-powered semantic search.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">TOTAL SEARCHES</div>
                <div class="metric-value">
                    {st.session_state.total_searches}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">SAVED BOOKS</div>
                <div class="metric-value">
                    {len(st.session_state.saved_books)}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">LATEST RESULTS</div>
                <div class="metric-value">
                    {len(st.session_state.latest_books)}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.markdown("### 💬 Ask Your Library Assistant")

    st.caption(
        "Try: Find books about artificial intelligence, "
        "machine learning or Python programming."
    )

    # Previous conversation

    for msg_index, message in enumerate(st.session_state.messages):

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            books = message.get("books", [])

            if books:

                st.markdown("#### 📚 Recommended Books")

                display_book_collection(
                    books,
                    prefix=f"history_{msg_index}"
                )

    # Chat input

    question = st.chat_input(
        "Ask me to discover books..."
    )

    if question:

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "🤖 LibraryBookAgent is searching..."
            ):

                try:

                    response = requests.post(
                        f"{API_URL}/ask",

                        json={
                            "user_query": question,
                            "thread_id": st.session_state.thread_id
                        },

                        headers={
                            "x-api-token": API_TOKEN,
                            "ngrok-skip-browser-warning": "true"
                        },

                        timeout=120
                    )

                    response.raise_for_status()

                    data = response.json()

                    answer = data.get(
                        "response",
                        "No response received."
                    )

                    books = data.get("results") or []

                    if not isinstance(books, list):
                        books = []

                    # Save conversation

                    st.session_state.messages.append({
                        "role": "user",
                        "content": question
                    })

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "books": books
                    })

                    st.session_state.total_searches += 1

                    st.session_state.latest_books = books

                    st.session_state.search_history.insert(
                        0,
                        {
                            "query": question,
                            "time": datetime.now().strftime(
                                "%d %b %Y, %I:%M %p"
                            ),
                            "result_count": len(books)
                        }
                    )

                    save_data(HISTORY_FILE, st.session_state.search_history)
                    st.session_state.total_searches = len(
                        st.session_state.search_history
                    )

                    st.markdown(answer)

                    if books:

                        st.markdown("#### 📚 Recommended Books")

                        display_book_collection(
                            books,
                            prefix=f"current_{st.session_state.total_searches}"
                        )

                except requests.exceptions.HTTPError as e:

                    st.error(f"API error: {e}")

                    if response is not None:
                        st.code(response.text[:1500])

                except requests.exceptions.RequestException as e:

                    st.error(f"Connection failed: {e}")

                except ValueError:

                    st.error("Invalid JSON received from backend.")

                except Exception as e:

                    st.error(f"Unexpected error: {e}")


# ==================================================
# SAVED BOOKS
# ==================================================

elif page == "❤️ Saved Books":

    st.markdown("""
    <div class="hero">
        <h1>❤️ My Saved Collection</h1>
        <p>All your favourite book discoveries in one place.</p>
    </div>
    """, unsafe_allow_html=True)

    saved = st.session_state.saved_books

    if saved:

        books = list(saved.items())

        st.write(f"**{len(books)} saved books**")

        col1, col2 = st.columns(2)

        for i, (key, book) in enumerate(books):

            with [col1, col2][i % 2]:

                render_book(
                    book,
                    f"saved_{i}",
                    show_save=False
                )

                if st.button(
                    "Remove from saved",
                    key=f"remove_{i}"
                ):

                    remove_book(key)
                    st.rerun()

        st.download_button(
            "⬇️ Download Saved Books CSV",
            data=export_books([
                book for _, book in books
            ]),
            file_name="saved_books.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No saved books yet. Discover books and save your favourites!"
        )


# ==================================================
# SEARCH HISTORY
# ==================================================

elif page == "🕘 Search History":

    st.markdown("""
    <div class="hero">
        <h1>🕘 Search History</h1>
        <p>Review your previous book discovery searches.</p>
    </div>
    """, unsafe_allow_html=True)

    history = st.session_state.search_history

    if history:

        for item in history:

            with st.container(border=True):

                st.markdown(f"**🔍 {item['query']}**")

                st.caption(
                    f"{item['time']} | "
                    f"{item['result_count']} results"
                )

    else:

        st.info("Your search history will appear here.")