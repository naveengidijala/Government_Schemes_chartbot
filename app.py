import streamlit as st
import ollama
import os

st.set_page_config(page_title="Government Schemes AI Chatbot", layout="centered")

# ============================================================
# 🎨 MODERN / FUTURISTIC UI STYLING (CSS ONLY — NO LOGIC CHANGES)
# ============================================================
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Inter:wght@300;400;600&display=swap');

html, body, [class*="css"]  {
    font-family: 'Inter', sans-serif;
}

/* App background */
.stApp {
    background: radial-gradient(circle at 20% 20%, #0f2027 0%, #060a14 55%, #000000 100%);
    color: #e6f1ff;
}

/* Glow title */
h1 {
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 900 !important;
    text-align: center;
    background: linear-gradient(90deg, #00f5d4, #00bbf9, #9b5de5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-shadow: 0 0 25px rgba(0, 245, 212, 0.35);
    letter-spacing: 1px;
    padding-bottom: 0.2em;
}

/* Intro paragraph */
.stApp > div > div > div > div > p {
    text-align: center;
    color: #9fb3c8;
    font-size: 1.02rem;
    max-width: 720px;
    margin: 0 auto 1.5rem auto;
}

/* Card-like containers */
div[data-testid="stVerticalBlock"] > div:has(> div.stMarkdown) {
    border-radius: 16px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1120 0%, #050810 100%);
    border-right: 1px solid rgba(0, 245, 212, 0.15);
}
section[data-testid="stSidebar"] h2, 
section[data-testid="stSidebar"] h3 {
    font-family: 'Orbitron', sans-serif !important;
    color: #00f5d4 !important;
    text-shadow: 0 0 10px rgba(0,245,212,0.4);
}

/* Success box (knowledge base loaded) */
div[data-testid="stAlert"] {
    background: rgba(0, 245, 212, 0.08) !important;
    border: 1px solid rgba(0, 245, 212, 0.35) !important;
    border-radius: 12px !important;
    box-shadow: 0 0 15px rgba(0, 245, 212, 0.12);
}

/* Text input */
div[data-testid="stTextInput"] input {
    background-color: #0d1420 !important;
    color: #e6f1ff !important;
    border: 1px solid rgba(0, 187, 249, 0.4) !important;
    border-radius: 12px !important;
    padding: 0.7em 1em !important;
    box-shadow: 0 0 12px rgba(0, 187, 249, 0.08);
    transition: 0.3s ease;
}
div[data-testid="stTextInput"] input:focus {
    border: 1px solid #00f5d4 !important;
    box-shadow: 0 0 18px rgba(0, 245, 212, 0.35);
}
div[data-testid="stTextInput"] label {
    color: #9fb3c8 !important;
    font-weight: 600;
}

/* "Answer" subheader */
h3 {
    font-family: 'Orbitron', sans-serif !important;
    color: #00bbf9 !important;
    text-shadow: 0 0 12px rgba(0,187,249,0.35);
    border-bottom: 1px solid rgba(0,187,249,0.25);
    padding-bottom: 0.3em;
    margin-top: 1.2em;
}

/* Answer text container */
div[data-testid="stMarkdownContainer"] p {
    font-size: 1.05rem;
    line-height: 1.6;
    color: #e6f1ff;
}

/* Progress bar */
div[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #00f5d4, #00bbf9) !important;
}

/* Divider lines (---) styled as glowing separators */
hr {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,245,212,0.5), transparent);
    margin: 0.8em 0;
}

/* Scrollbar futuristic touch */
::-webkit-scrollbar {
    width: 8px;
}
::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #00f5d4, #00bbf9);
    border-radius: 10px;
}
::-webkit-scrollbar-track {
    background: #060a14;
}

</style>
""", unsafe_allow_html=True)

st.title("🇮🇳 Government Schemes AI Chatbot")

st.write("""
This chatbot uses Retrieval-Augmented Generation (RAG) with Ollama to answer
questions about Government Schemes in India. It retrieves the most relevant
information from the knowledge base and generates accurate responses using
the Llama language model.
""")

# ----------------------------
# Model Configurations
# ----------------------------

EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:Q4_K_M"
LANGUAGE_MODEL = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:latest"

# ----------------------------
# Vector Database Initialization
# ----------------------------

@st.cache_resource
def initialize_vector_db():

    dataset_path = "Government_Schemes.txt"

    if not os.path.exists(dataset_path):

        with open(dataset_path, "w", encoding="utf-8") as f:

            f.write("National Scholarship Portal provides scholarships to eligible students across India.\n")
            f.write("PM Vidyalaxmi Education Loan supports higher education expenses including tuition fees and hostel fees.\n")
            f.write("Startup India encourages entrepreneurship by providing funding support, mentorship, and tax benefits.\n")
            f.write("Digital India promotes digital literacy, DigiLocker, and online government services.\n")
            f.write("PM Kaushal Vikas Yojana offers free skill development training and government-recognized certificates.\n")
            f.write("PM Internship Scheme provides internship opportunities for students and fresh graduates.\n")
            f.write("Mudra Loan Scheme offers financial support to small businesses and startups without collateral for eligible loans.\n")
            f.write("Ayushman Bharat provides cashless healthcare benefits to eligible families.\n")
            f.write("Atal Pension Yojana offers guaranteed pension benefits after retirement.\n")
            f.write("Sukanya Samriddhi Yojana is a savings scheme for girl children with tax benefits.\n")
            f.write("Skill India Mission provides vocational training and certification to improve employability.\n")
            f.write("Stand-Up India supports women and SC/ST entrepreneurs through business loans.\n")
            f.write("Pradhan Mantri Jan Dhan Yojana provides zero balance bank accounts and financial inclusion.\n")
            f.write("SWAYAM offers free online courses from IITs, NITs and Central Universities.\n")
            f.write("NPTEL provides online certification courses in Engineering, AI, Data Science and Programming.\n")

    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = file.readlines()

    vector_db = []

    status_text = st.empty()
    progress_bar = st.progress(0)

    for i, chunk in enumerate(dataset):

        chunk = chunk.strip()

        if not chunk:
            continue

        status_text.text(f"Embedding document {i+1}/{len(dataset)}...")

        try:
            embedding = ollama.embed(
                model=EMBEDDING_MODEL,
                input=chunk
            )["embeddings"][0]

            vector_db.append((chunk, embedding))

        except Exception as e:
            st.error(f"Error connecting to Ollama: {e}")
            return []

        progress_bar.progress((i + 1) / len(dataset))

    status_text.empty()
    progress_bar.empty()

    return vector_db


with st.spinner("Loading Government Schemes Knowledge Base..."):
    VECTOR_DB = initialize_vector_db()

# ----------------------------
# Similarity Function
# ----------------------------

def cosine_similarity(a, b):

    dot_product = sum(x * y for x, y in zip(a, b))

    norm_a = sum(x ** 2 for x in a) ** 0.5

    norm_b = sum(x ** 2 for x in b) ** 0.5

    if norm_a * norm_b == 0:
        return 0

    return dot_product / (norm_a * norm_b)


# ----------------------------
# Retrieval Function
# ----------------------------

def retrieve(query, top_n=3):

    query_embedding = ollama.embed(
        model=EMBEDDING_MODEL,
        input=query
    )["embeddings"][0]

    similarities = []

    for chunk, embedding in VECTOR_DB:

        similarity = cosine_similarity(query_embedding, embedding)

        similarities.append((chunk, similarity))

    similarities.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return similarities[:top_n]


# ----------------------------
# Sidebar
# ----------------------------

with st.sidebar:

    st.header("Knowledge Base")

    st.success(f"Loaded {len(VECTOR_DB)} Government Scheme records.")

    st.markdown("---")

    st.subheader("Retrieved Context")

    context_placeholder = st.empty()

    context_placeholder.info(
        "Ask a question to view the retrieved knowledge."
    )


# ----------------------------
# User Input
# ----------------------------

input_query = st.text_input(
    "Ask a question about Government Schemes",
    placeholder="Example: What is PM Vidyalaxmi Education Loan?"
)

# ----------------------------
# Chat
# ----------------------------

if input_query:

    retrieved_knowledge = retrieve(input_query)

    with context_placeholder.container():

        for chunk, similarity in retrieved_knowledge:

            st.markdown(f"**Similarity:** {similarity:.2f}")

            st.write(chunk)

            st.markdown("---")

    context_str = "\n".join(
        [f"- {chunk}" for chunk, similarity in retrieved_knowledge]
    )

    instruction_prompt = f"""
You are an AI assistant specialized in Indian Government Schemes.

Answer ONLY using the provided context.

If the answer is not available in the context, reply:

"Sorry, I couldn't find information about that Government Scheme in my knowledge base."

Context:

{context_str}
"""

    st.subheader("Answer")

    response_placeholder = st.empty()

    full_response = ""

    try:

        stream = ollama.chat(

            model=LANGUAGE_MODEL,

            messages=[
                {
                    "role": "system",
                    "content": instruction_prompt,
                },
                {
                    "role": "user",
                    "content": input_query,
                },
            ],

            stream=True,
        )

        for chunk in stream:

            token = chunk["message"]["content"]

            full_response += token

            response_placeholder.markdown(full_response + "▌")

        response_placeholder.markdown(full_response)

    except Exception as e:

        st.error(f"Error generating response: {e}")