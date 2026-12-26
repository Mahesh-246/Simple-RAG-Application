
import streamlit as st
import requests
import os
import tempfile
from bs4 import BeautifulSoup
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from groq import Groq
from dotenv import load_dotenv
from urllib.parse import urljoin
from langchain_core.documents import Document


# Page configuration
st.set_page_config(
    page_title="RAG Chatbot System",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "rag_type" not in st.session_state:
    st.session_state.rag_type = None

# API key is loaded securely, not displayed in the UI
# Load API key from .env file
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY not found in .env file")
    st.stop()
# Sidebar configuration
st.sidebar.title("⚙️ Configuration")

model_name = st.sidebar.selectbox(
    "Model",
    [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b"
    ],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.subheader("📚 Select RAG Type")

rag_option = st.sidebar.radio(
    "Choose your data source:",
    ["PDF Upload", "Web Scraping"],
    index=0
)

# Function definitions
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )


def process_pdf(uploaded_file):
    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        os.unlink(tmp_path)
        return docs

    except Exception as e:
        st.error(f"Error processing PDF: {str(e)}")
        return None


def create_vector_db(documents, embeddings):
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = text_splitter.split_documents(documents)
        vector_db = InMemoryVectorStore.from_documents(
            documents= chunks,
            embedding= embeddings
        )

        return vector_db, len(chunks)

    except Exception as e:
        st.error(f"Error creating vector database: {str(e)}")
        return None, 0



def scrape_website(url):
    """Scrape webpage text, tables, and PDF links."""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0"
        }

        response = requests.get(
            url,
            headers=headers,
            timeout=20
        )
        response.raise_for_status()

        soup = BeautifulSoup(
            response.content,
            "html.parser"
        )

        # Remove unnecessary elements
        for tag in soup([
            "script", "style", "noscript",
            "header", "footer", "nav"
        ]):
            tag.decompose()

        content = []

        # Extract headings and paragraphs
        for tag in soup.find_all([
            "h1", "h2", "h3", "h4", "p"
        ]):
            text = tag.get_text(
                " ", strip=True
            )

            if text and text not in content:
                content.append(text)

        # Extract tables, preserving row relationships
        for table in soup.find_all("table"):
            for row in table.find_all("tr"):
                cells = row.find_all(
                    ["th", "td"]
                )

                cell_text = [
                    cell.get_text(
                        " ", strip=True
                    )
                    for cell in cells
                ]

                row_text = " | ".join(
                    value for value in cell_text
                    if value
                )

                # Include links in the same row
                row_links = []

                for link in row.find_all(
                    "a", href=True
                ):
                    full_url = urljoin(
                        url, link["href"]
                    )

                    row_links.append(full_url)

                if row_links:
                    row_text += (
                        " | Links: " +
                        ", ".join(row_links)
                    )

                if row_text.strip():
                    content.append(row_text)

        # Extract list items
        for item in soup.find_all("li"):
            text = item.get_text(
                " ", strip=True
            )

            if text and text not in content:
                content.append(text)

        # Extract links outside tables
        for link in soup.find_all(
            "a", href=True
        ):
            if link.find_parent("table"):
                continue

            text = link.get_text(
                " ", strip=True
            )

            href = urljoin(
                url, link["href"]
            )

            if text and href.startswith(
                ("http://", "https://")
            ):
                content.append(
                    f"{text}: {href}"
                )

        # Remove duplicate text
        content = list(dict.fromkeys(content))

        full_text = "\n".join(content)

        if not full_text.strip():
            st.error(
                "No content found on the website."
            )
            return None

        document = Document(
            page_content=full_text,
            metadata={
                "source": url,
                "title": (
                    soup.title.get_text(
                        strip=True
                    )
                    if soup.title else url
                )
            }
        )

        st.success(
            "Website content extracted successfully!"
        )

        st.info(
            f"Extracted {len(full_text)} characters."
        )

        return [document]

    except requests.exceptions.RequestException as e:
        st.error(
            f"Website request failed: {e}"
        )
        return None

    except Exception as e:
        st.error(
            f"Error scraping website: {e}"
        )
        return None



def chatbot(message, vector_db, api_key, model):
    try:
        result = vector_db.similarity_search(
            message,
            k=3
        )

        context = []

        for i in result:
            context.append(
                f"Chunk: {i.page_content}"
            )

        client = Groq(api_key=api_key)

        prompt = """
You are a smart chatbot. You need to respond to user
questions only by referring to the data present within
the below knowledge base.

Don't give any reference to the chunk which you are
referring to.

Just return a well-structured response as the answer
to the user question.
"""

        finalprompt = (
            f"{prompt}\n\nKnowledge Base: {context}"
        )

        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": finalprompt
                },
                {
                    "role": "user",
                    "content": message
                }
            ],
            temperature=0,
            max_completion_tokens=1024
        )

        return completion.choices[0].message.content

    except Exception as e:
        return f"Error generating response: {str(e)}"


# Data source setup in sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("📂 Data Source Setup")

if rag_option == "PDF Upload":

    uploaded_file = st.sidebar.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a PDF document to create your knowledge base"
    )

    if uploaded_file is not None:

        if st.sidebar.button(
            "🔄 Process PDF",
            type="primary",
            use_container_width=True
        ):
            with st.spinner("Processing PDF..."):

                embeddings = load_embeddings()
                docs = process_pdf(uploaded_file)

                if docs:
                    vector_db, num_chunks = create_vector_db(
                        docs,
                        embeddings
                    )

                    if vector_db is not None:
                        st.session_state.vector_db = vector_db
                        st.session_state.rag_type = "PDF"
                        st.session_state.chat_history = []

                        st.sidebar.success(
                            f"✅ PDF processed! Created {num_chunks} chunks."
                        )
                        st.sidebar.info(
                            f"📄 Document: {uploaded_file.name}"
                        )

else:

    url = st.sidebar.text_input(
        "Website URL",
        value="",
        help="Enter the URL of the website you want to scrape"
    )

    if st.sidebar.button(
        "🌐 Scrape Website",
        type="primary",
        use_container_width=True
    ):
        with st.spinner(f"Scraping {url}..."):

            embeddings = load_embeddings()
            documents = scrape_website(url)

            if documents:
                vector_db, num_chunks = create_vector_db(
                    documents,
                    embeddings
                )

                if vector_db is not None:
                    st.session_state.vector_db = vector_db
                    st.session_state.rag_type = "Web"
                    st.session_state.chat_history = []

                    st.sidebar.success(
                        f"✅ Website scraped! Created {num_chunks} chunks."
                    )
                    st.sidebar.info(
                        f"🌐 Source: {url}"
                    )


# Main chat screen
st.title("🤖 RAG-Powered Chatbot System")

st.caption(
    "Ask questions based on your uploaded documents or scraped web content!"
)

st.divider()

# Chat history displayed on main screen
chat_container = st.container()

with chat_container:

    if not st.session_state.chat_history:

        if st.session_state.vector_db is None:
            st.info(
                "👈 Upload a PDF or scrape a website from "
                "the sidebar to start chatting!"
            )
        else:
            st.info(
                "💬 Knowledge base is ready. "
                "Ask your question below!"
            )

    for chat in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.write(chat["answer"])


# Main screen chat input
user_question = st.chat_input(
    "Ask a question about your document...",
    disabled=st.session_state.vector_db is None
)

if user_question:

    with st.chat_message("user"):
        st.write(user_question)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            if not groq_api_key:
                response = (
                    "Groq API key is not configured. "
                    "Set GROQ_API_KEY in Streamlit secrets "
                    "or an environment variable."
                )
            else:
                response = chatbot(
                    user_question,
                    st.session_state.vector_db,
                    groq_api_key,
                    model_name
                )

            st.write(response)

    st.session_state.chat_history.append({
        "question": user_question,
        "answer": response
    })

    st.rerun()


# Sidebar footer
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 System Status")

if st.session_state.vector_db is not None:
    st.sidebar.success(
        f"✅ {st.session_state.rag_type} RAG Active"
    )
else:
    st.sidebar.warning(
        "⚠️ No Knowledge Base Loaded"
    )

if st.sidebar.button(
    "🗑️ Clear Chat History",
    use_container_width=True
):
    st.session_state.chat_history = []
    st.rerun()

if st.sidebar.button(
    "🔄 Reset All",
    use_container_width=True
):
    st.session_state.vector_db = None
    st.session_state.chat_history = []
    st.session_state.rag_type = None
    st.rerun()
