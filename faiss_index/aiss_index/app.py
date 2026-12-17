from pathlib import Path
from uuid import uuid4

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama, OllamaEmbeddings


PROJECT_DIR = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_DIR / "faiss_db"
PDF_PATH = PROJECT_DIR / "pdfs" / "2-ton-blue-star-d-series-split-ac.pdf"
SUGGESTED_QUESTIONS = (
    "What are the operating modes?",
    "How do I clean the air filter?",
    "What is Self Clean mode?",
    "How do I use the remote control?",
    "What should I do if the AC is not cooling?",
    "What are the AC specifications?",
)
NO_ANSWER = "I couldn't find this information in the Blue Star AC manual."

st.set_page_config(
    page_title="Blue Star AC Assistant",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #192b45;
        --muted: #6b7b91;
        --blue: #438dce;
        --ice: #edf7ff;
        --line: rgba(139, 173, 207, .22);
        --glass: rgba(255, 255, 255, .72);
    }
    html, body, [class*="css"] {
        font-family: 'Aptos', 'Segoe UI', sans-serif;
        color: var(--ink);
    }
    .stApp {
        background:
            radial-gradient(ellipse at 9% 2%, rgba(198, 226, 249, .52), transparent 36%),
            radial-gradient(ellipse at 94% 19%, rgba(224, 219, 250, .4), transparent 32%),
            linear-gradient(145deg, #f7fbff 0%, #f2f7ff 47%, #f9f8ff 100%);
        background-size: 140% 140%;
        animation: ambient 24s ease-in-out infinite alternate;
    }
    @keyframes ambient {
        from { background-position: 0% 0%; }
        to { background-position: 100% 80%; }
    }
    @keyframes rise-in {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes drift {
        0%, 100% { transform: translateY(0) rotate(0deg); opacity: .35; }
        50% { transform: translateY(-18px) rotate(12deg); opacity: .78; }
    }
    @keyframes breathe {
        0%, 100% { box-shadow: 0 16px 48px rgba(81, 135, 192, .12); }
        50% { box-shadow: 0 20px 58px rgba(111, 132, 196, .2); }
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, .66);
        border-right: 1px solid var(--line);
        backdrop-filter: blur(24px);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.15rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--muted);
    }
    .brand {
        display: flex; align-items: center; gap: .75rem;
        padding: .2rem .15rem 1.1rem;
    }
    .brand-mark {
        display: grid; place-items: center; width: 43px; height: 43px;
        color: #fff; font-size: 1.35rem; border-radius: 15px;
        background: linear-gradient(145deg, #73b5e9, #6689d5);
        box-shadow: 0 8px 20px rgba(78, 137, 199, .25);
    }
    .brand-name { font: 800 1.03rem 'Aptos Display', 'Segoe UI', sans-serif; color: var(--ink); }
    .brand-sub { font-size: .73rem; color: var(--muted); margin-top: .12rem; }
    .side-label {
        color: #8a9ab0; text-transform: uppercase; letter-spacing: .13em;
        font-size: .68rem; font-weight: 700; margin: 1.35rem 0 .45rem;
    }
    .side-card {
        border: 1px solid rgba(139, 173, 207, .2);
        background: rgba(255,255,255,.62);
        border-radius: 16px; padding: .85rem .9rem; margin: .45rem 0;
    }
    .side-card-title { color: var(--ink); font-weight: 700; font-size: .84rem; }
    .side-card-copy { color: var(--muted); font-size: .76rem; margin-top: .25rem; line-height: 1.55; }
    .status-line {
        display: flex; align-items: center; gap: .5rem;
        color: #59718b; font-size: .78rem; padding: .25rem 0;
    }
    .status-dot {
        width: 8px; height: 8px; display: inline-block; border-radius: 50%;
        background: #57bd94; box-shadow: 0 0 0 4px rgba(87,189,148,.12);
    }
    .topline {
        display: flex; justify-content: space-between; align-items: center;
        gap: 1rem; margin: .25rem 0 1.2rem;
    }
    .eyebrow {
        color: #6a90b9; font-size: .72rem; text-transform: uppercase;
        letter-spacing: .18em; font-weight: 700;
    }
    .topline-title {
        font: 700 1rem 'Aptos Display', 'Segoe UI', sans-serif; color: var(--ink); margin-top: .22rem;
    }
    .st-key-hero_panel {
        position: relative; overflow: hidden;
        min-height: 390px; padding: clamp(1.7rem, 5vw, 3.7rem);
        border-radius: 30px; border: 1px solid rgba(255,255,255,.85);
        background: linear-gradient(118deg, rgba(255,255,255,.84), rgba(233,244,255,.74) 55%, rgba(238,235,255,.72));
        box-shadow: 0 22px 65px rgba(66, 104, 151, .12), inset 0 1px 0 #fff;
        backdrop-filter: blur(18px); animation: rise-in .7s ease-out both, breathe 8s ease-in-out infinite;
    }
    .st-key-hero_panel:after {
        content: ''; position: absolute; width: 330px; height: 330px; right: 5%; top: -60%;
        background: radial-gradient(circle, rgba(183,218,248,.42), transparent 70%);
        pointer-events: none;
    }
    .hero-copy { position: relative; z-index: 1; }
    .hero-kicker {
        color: #548ab8; background: rgba(255,255,255,.76); border: 1px solid rgba(125,171,211,.2);
        display: inline-flex; align-items: center; gap: .45rem; border-radius: 99px;
        padding: .45rem .75rem; font-size: .72rem; font-weight: 700; letter-spacing: .05em;
    }
    .hero-copy h1 {
        font: 800 clamp(2.15rem, 4vw, 3.45rem)/1.08 'Aptos Display', 'Segoe UI', sans-serif;
        letter-spacing: -.055em; color: #1d3554; margin: 1.15rem 0 .8rem;
    }
    .hero-subtitle { color: #58718f; font-size: clamp(1rem, 1.6vw, 1.2rem); margin: 0; }
    .hero-note { color: #8190a3; font-size: .87rem; line-height: 1.7; max-width: 430px; margin: 1.1rem 0 0; }
    .hero-visual {
        position: relative; z-index: 1; min-height: 245px; display: grid; place-items: center;
    }
    .ac-svg { width: min(100%, 400px); filter: drop-shadow(0 26px 28px rgba(83, 121, 164, .2)); }
    .snow {
        position: fixed; z-index: 0; pointer-events: none; color: rgba(91, 157, 211, .34);
        animation: drift 7s ease-in-out infinite;
    }
    .snow.one { left: 18%; top: 19%; font-size: 1.35rem; }
    .snow.two { right: 8%; top: 36%; font-size: 1rem; animation-delay: 1.7s; }
    .snow.three { right: 28%; bottom: 13%; font-size: .9rem; animation-delay: 3.2s; }
    .section-heading {
        font: 700 1.06rem 'Aptos Display', 'Segoe UI', sans-serif; color: #294361;
        margin: 2rem 0 .25rem;
    }
    .section-copy { font-size: .83rem; color: var(--muted); margin-bottom: .85rem; }
    .suggestion-card {
        min-height: 98px; display: flex; flex-direction: column; justify-content: center;
        gap: .35rem; border: 1px solid rgba(255,255,255,.92);
        border-radius: 18px; padding: .8rem 1rem;
        color: #294361; font-size: .84rem; line-height: 1.4;
        background: linear-gradient(145deg, rgba(255,255,255,.83), rgba(240,247,255,.72));
        box-shadow: 0 8px 22px rgba(83, 116, 154, .07);
        transition: transform .22s ease, box-shadow .22s ease;
    }
    .suggestion-icon { color: #6b9bc8; font-size: 1.05rem; }
    div[data-testid="stButton"] > button {
        border-radius: 14px; border: 1px solid rgba(125, 165, 203, .25);
        background: rgba(255,255,255,.78); color: #355372;
        transition: transform .2s ease, box-shadow .2s ease, background .2s ease;
        font-weight: 600; min-height: 2.7rem;
    }
    div[data-testid="stButton"] > button:hover {
        color: #245b8a; border-color: rgba(91, 151, 204, .5);
        background: #fff; transform: translateY(-2px);
        box-shadow: 0 9px 22px rgba(75, 124, 170, .13);
    }
    .st-key-start_chat button {
        color: #fff !important; border: 0 !important;
        background: linear-gradient(110deg, #579ed5, #7189d4) !important;
        box-shadow: 0 10px 24px rgba(89, 139, 198, .27) !important;
        padding: .15rem 1.2rem; margin-top: 1.45rem;
    }
    .st-key-start_chat button:hover { color: #fff !important; filter: brightness(1.04); }
    .st-key-new_chat button {
        color: #fff !important; border: 0 !important;
        background: linear-gradient(110deg, #579ed5, #7189d4) !important;
    }
    .chat-shell {
        border: 1px solid rgba(255,255,255,.9); border-radius: 24px;
        background: rgba(255,255,255,.46); padding: 1.15rem 1.3rem;
        margin: .7rem 0 1.1rem; box-shadow: 0 10px 35px rgba(82, 115, 153, .07);
    }
    [data-testid="stChatMessage"] {
        color: #1b2e46 !important; border: 1px solid rgba(117, 153, 190, .25);
        border-radius: 20px; background: rgba(255,255,255,.94);
        padding: .85rem 1rem;
        box-shadow: 0 8px 24px rgba(66, 103, 148, .06);
        animation: rise-in .35s ease-out both;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong {
        color: #1b2e46 !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: linear-gradient(120deg, #e5f2ff, #eeefff);
    }
    [data-testid="stChatInput"] {
        border: 1px solid #9bb9d6 !important; border-radius: 19px;
        background: #fff !important; box-shadow: 0 12px 34px rgba(68, 109, 155, .14);
    }
    [data-testid="stChatInput"] > div {
        background: #fff !important; border-color: #9bb9d6 !important;
    }
    [data-testid="stChatInput"] textarea {
        color: #172b43 !important; -webkit-text-fill-color: #172b43;
        caret-color: #3479b3;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #657990 !important; -webkit-text-fill-color: #657990; opacity: 1;
    }
    [data-testid="stChatInput"] button { color: #356f9e !important; }
    [data-testid="stChatInput"] button svg { fill: #356f9e; }
    [data-testid="stExpander"] {
        border: 1px solid rgba(139,173,207,.2); border-radius: 15px;
        background: rgba(255,255,255,.58);
    }
    .page-pill {
        color: #55789b; background: rgba(225,240,253,.8); border-radius: 99px;
        display: inline-block; padding: .35rem .7rem; font-size: .76rem;
        font-weight: 600; margin: .25rem .25rem .35rem 0;
    }
    .footer-note { text-align: center; color: #96a4b4; font-size: .74rem; margin: 2rem 0 .7rem; }
    @media (max-width: 800px) {
        .st-key-hero_panel { min-height: auto; padding: 1.2rem; }
        .hero-visual { min-height: 180px; }
        .ac-svg { max-width: 310px; }
        .hero-copy h1 { font-size: 2.35rem; }
        .snow.two, .snow.three { display: none; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *:before, *:after { animation-duration: .01ms !important; animation-iteration-count: 1 !important; scroll-behavior: auto !important; }
    }
    </style>
    <div class="snow one">❄</div><div class="snow two">✧</div><div class="snow three">❄</div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_database(index_path: str, index_timestamp: int):
    index_file = Path(index_path) / "index.faiss"
    if index_file.stat().st_mtime_ns != index_timestamp:
        raise RuntimeError(
            "The FAISS index changed during loading. Please rerun the app."
        )
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )


@st.cache_resource
def load_model():
    return ChatOllama(model="llama3.2", temperature=0)


def create_chat():
    return {"id": str(uuid4()), "title": "New chat", "messages": []}


if "chats" not in st.session_state:
    initial_messages = st.session_state.get("messages", [])
    first_chat = create_chat()
    first_chat["messages"] = initial_messages
    st.session_state.chats = [first_chat]
    st.session_state.active_chat_id = first_chat["id"]
if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = st.session_state.chats[0]["id"]
if "chat_started" not in st.session_state:
    st.session_state.chat_started = False


def active_chat():
    for chat in st.session_state.chats:
        if chat["id"] == st.session_state.active_chat_id:
            return chat
    chat = create_chat()
    st.session_state.chats.append(chat)
    st.session_state.active_chat_id = chat["id"]
    return chat


def start_new_chat():
    chat = create_chat()
    st.session_state.chats.insert(0, chat)
    st.session_state.active_chat_id = chat["id"]
    st.session_state.chat_started = False


def choose_suggestion(question):
    st.session_state.pending_question = question
    st.session_state.chat_started = True


def retrieve_documents(database, question):
    normalized_question = question.casefold()
    if any(term in normalized_question for term in ("spec", "model number", "dimensions")):
        queries = (
            "Nominal Tonnage Category Model Number Dimensions W x H x D mm "
            "Indoor Unit Outdoor Unit",
            "single phase supply 230 volts 50 Hz voltage tolerance plus or minus 5%",
        )
        documents = []
        seen = set()
        for query, count in zip(queries, (3, 1)):
            for document in database.similarity_search(query, k=count):
                key = (
                    document.metadata.get("source"),
                    document.metadata.get("page"),
                    document.page_content,
                )
                if key not in seen:
                    seen.add(key)
                    documents.append(document)
        return documents
    return database.similarity_search(question, k=4)


def display_message(message):
    role = message["role"]
    avatar = "❄️" if role == "assistant" else "👤"
    with st.chat_message(role, avatar=avatar):
        st.markdown(message["content"])
        pages = message.get("pages", [])
        if pages:
            st.markdown(
                "".join(
                    f'<span class="page-pill">Manual page {page}</span>'
                    for page in pages
                ),
                unsafe_allow_html=True,
            )
        sources = message.get("sources", [])
        if sources:
            with st.expander(f"View sources · {len(sources)} manual excerpts"):
                for source in sources:
                    st.markdown(
                        f"**{source.get('name', 'Blue Star AC manual')} · "
                        f"Page {source.get('page', '—')}**"
                    )
                    st.text(source["content"])


try:
    database = load_database(
        str(DB_PATH),
        (DB_PATH / "index.faiss").stat().st_mtime_ns,
    )
    llm = load_model()
except Exception as exc:
    st.error(f"Could not load the AC manual knowledge base: {exc}")
    st.info(
        "Check that the `faiss_db` index files are present and that the "
        "Ollama `nomic-embed-text` model is available."
    )
    st.stop()

chat = active_chat()

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">❄</div>
          <div><div class="brand-name">Blue Star</div>
          <div class="brand-sub">Intelligent comfort care</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("＋  New chat", key="new_chat", use_container_width=True):
        start_new_chat()
        st.rerun()

    st.markdown('<div class="side-label">Recent conversations</div>', unsafe_allow_html=True)
    for saved_chat in st.session_state.chats:
        if not saved_chat["messages"]:
            continue
        is_active = saved_chat["id"] == st.session_state.active_chat_id
        title = saved_chat["title"]
        label = f"{'● ' if is_active else '◦ '}{title[:31]}"
        if st.button(label, key=f"history_{saved_chat['id']}", use_container_width=True):
            st.session_state.active_chat_id = saved_chat["id"]
            st.session_state.chat_started = True
            st.rerun()

    st.markdown('<div class="side-label">Your manual</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="side-card">
          <div class="side-card-title">D-Series Split AC · 2 Ton</div>
          <div class="side-card-copy">Owner's manual<br>Blue Star · PDF reference</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">AI assistant</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="side-card">
          <div class="side-card-title">Local language model</div>
          <div class="side-card-copy">Llama 3.2 · Ollama<br>Manual search · FAISS</div>
        </div>
        <div class="status-line"><span class="status-dot"></span>Knowledge base ready</div>
        <div class="status-line"><span class="status-dot"></span>Ollama models configured</div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"{database.index.ntotal:,} manual passages indexed")


if not st.session_state.chat_started and not chat["messages"]:
    with st.container(key="hero_panel"):
        left, right = st.columns([1.08, .92], gap="large", vertical_alignment="center")
        with left:
            st.markdown(
                """
                <section class="hero-copy">
                  <span class="hero-kicker">✦ &nbsp; PERSONAL AC CARE, REIMAGINED</span>
                  <h1>Blue Star<br>AC Assistant</h1>
                  <p class="hero-subtitle">Smart Comfort. Intelligent Assistance.</p>
                  <p class="hero-note">Get clear, reliable guidance from your Blue Star D-Series
                  manual — from everyday settings to care and troubleshooting.</p>
                </section>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "Start chatting  →",
                key="start_chat",
                on_click=lambda: st.session_state.update(chat_started=True),
            )
        with right:
            st.markdown(
                """
                <div class="hero-visual">
                  <svg class="ac-svg" viewBox="0 0 520 340" role="img" aria-label="Premium wall-mounted air conditioner">
                    <defs>
                      <linearGradient id="body" x1="0" y1="0" x2="1" y2="1">
                        <stop offset="0" stop-color="#fff"/><stop offset=".62" stop-color="#f8fbff"/>
                        <stop offset="1" stop-color="#dce8f4"/>
                      </linearGradient>
                      <linearGradient id="panel" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0" stop-color="#f0f7ff"/><stop offset="1" stop-color="#d7e5f3"/>
                      </linearGradient>
                      <linearGradient id="air" x1="0" y1="0" x2="1" y2="0">
                        <stop offset="0" stop-color="#a8d7f0" stop-opacity="0"/>
                        <stop offset=".5" stop-color="#9fcce9" stop-opacity=".6"/>
                        <stop offset="1" stop-color="#b9c9ed" stop-opacity="0"/>
                      </linearGradient>
                    </defs>
                    <ellipse cx="260" cy="292" rx="190" ry="19" fill="#8caecc" opacity=".16"/>
                    <path d="M92 88 Q92 65 116 62 L405 62 Q430 65 430 89 L422 196 Q420 211 401 215 L119 215 Q99 211 98 194Z"
                      fill="url(#body)" stroke="#d4e1ed" stroke-width="2"/>
                    <path d="M112 87 Q112 78 124 77 L397 77 Q410 78 410 89 L406 126 Q404 135 394 137 L126 137 Q117 135 116 126Z"
                      fill="#fff" opacity=".88"/>
                    <path d="M119 151 Q260 161 405 150 L402 187 Q401 196 389 199 L132 199 Q122 197 121 187Z"
                      fill="url(#panel)" stroke="#d6e3ef" stroke-width="1"/>
                    <path d="M133 174 Q260 184 390 172" fill="none" stroke="#91a9c1" stroke-width="2.5" stroke-linecap="round"/>
                    <path d="M140 183 Q260 192 383 181" fill="none" stroke="#b3c5d6" stroke-width="1.5" stroke-linecap="round"/>
                    <circle cx="386" cy="105" r="3" fill="#7ab9e2"/>
                    <text x="146" y="112" font-family="Arial,sans-serif" font-size="12" font-weight="700" letter-spacing="2" fill="#7c94ab">BLUE STAR</text>
                    <path d="M163 240 C202 220 225 230 248 246" fill="none" stroke="url(#air)" stroke-width="5" stroke-linecap="round"/>
                    <path d="M224 259 C259 237 291 240 321 256" fill="none" stroke="url(#air)" stroke-width="5" stroke-linecap="round"/>
                    <path d="M300 236 C332 219 356 226 378 239" fill="none" stroke="url(#air)" stroke-width="5" stroke-linecap="round"/>
                    <circle cx="133" cy="239" r="17" fill="#fff" opacity=".55"/>
                    <circle cx="386" cy="263" r="23" fill="#e6f4ff" opacity=".55"/>
                    <path d="M141 235l2.2 5.2 5.5.4-4.2 3.5 1.4 5.3-4.9-2.9-4.7 2.9 1.3-5.3-4.2-3.5 5.5-.4z" fill="#8ebfe2" opacity=".7"/>
                    <path d="M386 254l2.3 5.2 5.5.4-4.2 3.5 1.4 5.3-5-2.9-4.7 2.9 1.3-5.3-4.2-3.5 5.5-.4z" fill="#9bb6df" opacity=".65"/>
                  </svg>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-heading">A little help to get started</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Choose a topic or ask a question of your own.</div>',
        unsafe_allow_html=True,
    )
    suggestion_columns = st.columns(3, gap="medium")
    for index, question_text in enumerate(SUGGESTED_QUESTIONS):
        with suggestion_columns[index % 3]:
            st.markdown(
                f'<div class="suggestion-card"><span class="suggestion-icon">✧</span>'
                f'<span>{question_text}</span></div>',
                unsafe_allow_html=True,
            )
            st.button(
                f"Ask this  ·  {index + 1}",
                key=f"suggestion_{index}",
                on_click=choose_suggestion,
                args=(question_text,),
                use_container_width=True,
            )
    st.markdown(
        '<div class="footer-note">Answers are grounded in the Blue Star D-Series manual.</div>',
        unsafe_allow_html=True,
    )
else:
    top_left, top_right = st.columns([1, 1], vertical_alignment="center")
    with top_left:
        st.markdown(
            '<div class="topline"><div><div class="eyebrow">BLUE STAR · D-SERIES</div>'
            '<div class="topline-title">Your comfort, thoughtfully supported</div></div></div>',
            unsafe_allow_html=True,
        )
    with top_right:
        if st.button("Clear chat", key="clear_chat", use_container_width=False):
            chat["messages"].clear()
            chat["title"] = "New chat"
            st.session_state.chat_started = False
            st.rerun()

    st.markdown('<div class="chat-shell">Manual-grounded answers, with sources you can review.</div>', unsafe_allow_html=True)
    for saved_message in chat["messages"]:
        display_message(saved_message)

    entered_question = st.chat_input("Ask about your Blue Star AC manual…")
    question = st.session_state.pop("pending_question", None) or entered_question
    if question:
        chat["messages"].append({"role": "user", "content": question})
        if chat["title"] == "New chat":
            chat["title"] = question.strip()[:34] or "New chat"
        display_message(chat["messages"][-1])

        with st.chat_message("assistant", avatar="❄️"):
            with st.spinner("Searching the manual and preparing your answer…"):
                try:
                    docs = retrieve_documents(database, question)
                    if not docs:
                        answer = NO_ANSWER
                    else:
                        context = "\n\n".join(doc.page_content for doc in docs)
                        prompt = f"""
You are a Blue Star AC manual assistant.
Answer using ONLY the manual information below. Never invent specifications,
features, or instructions. For specification questions, list every value
explicitly present, with its unit, including model numbers, capacity,
refrigerant, unit dimensions, and supply voltage when available. Do not claim a
value is missing if it appears in the context. Do not add commentary about
unasked details. For other questions, provide supported details and state what
is missing. If there are no relevant details, say exactly: "{NO_ANSWER}"

MANUAL INFORMATION:
{context}

USER QUESTION:
{question}
"""
                        answer = llm.invoke(prompt).content

                    sources = [
                        {
                            "name": Path(doc.metadata.get("source", PDF_PATH.name)).name,
                            "page": doc.metadata.get("page"),
                            "content": doc.page_content,
                        }
                        for doc in docs
                    ]
                    pages = sorted(
                        {
                            source["page"]
                            for source in sources
                            if source["page"] is not None
                        }
                    )
                except Exception as exc:
                    st.error(f"Unable to search the manual or generate a reply: {exc}")
                else:
                    assistant_message = {
                        "role": "assistant",
                        "content": answer,
                        "pages": pages,
                        "sources": sources,
                    }
                    chat["messages"].append(assistant_message)
                    st.markdown(answer)
                    if pages:
                        st.markdown(
                            "".join(
                                f'<span class="page-pill">Manual page {page}</span>'
                                for page in pages
                            ),
                            unsafe_allow_html=True,
                        )
                    if sources:
                        with st.expander(f"View sources · {len(sources)} manual excerpts"):
                            for source in sources:
                                st.markdown(
                                    f"**{source['name']} · Page {source['page'] or '—'}**"
                                )
                                st.text(source["content"])

    st.markdown(
        '<div class="footer-note">Answers are based on the Blue Star D-Series manual. '
        'Check the cited pages for full context.</div>',
        unsafe_allow_html=True,
    )
