import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import os
import subprocess
import sys
import re
import json
import uuid
from datetime import datetime, timedelta

# ──────────────────────────────────────────────────────────────────────────────
# AUTO INSTALL
# ──────────────────────────────────────────────────────────────────────────────
def install(package):
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", package],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
from openai import OpenAI
import pdfplumber

# NOTE: scikit-learn is imported lazily (see _ensure_sklearn below), not here.
# Importing it at module load time pulls in numpy/scipy and noticeably delays
# the GUI window from appearing. It's loaded instead the first time notes
# are loaded, and pre-warmed in a background thread right after startup.
TfidfVectorizer = None
cosine_similarity = None


def _ensure_sklearn():
    """Import scikit-learn on first use instead of at startup, so the GUI
    window appears immediately."""

    global TfidfVectorizer, cosine_similarity

    if TfidfVectorizer is not None:
        return

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer as _TV
        from sklearn.metrics.pairwise import cosine_similarity as _CS
    except ImportError:
        install("scikit-learn")
        from sklearn.feature_extraction.text import TfidfVectorizer as _TV
        from sklearn.metrics.pairwise import cosine_similarity as _CS

    TfidfVectorizer = _TV
    cosine_similarity = _CS


# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
LMSTUDIO_BASE_URL = "http://127.0.0.1:1234/v1"  # LM Studio's local server address
LMSTUDIO_API_KEY = "lm-studio"  # LM Studio ignores the key, but the client needs one
MODEL_NAME = None  # will be auto-filled with whatever model is loaded in LM Studio
MAX_NOTES_CHARS = 15000


def _build_client(base_url: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=LMSTUDIO_API_KEY)


client = _build_client(LMSTUDIO_BASE_URL)


def set_server_url(new_base_url: str) -> str:
    """Point the app at a different LM Studio server address (e.g. a different
    PC on the same network) and rebuild the global client against it. Accepts
    input like "192.168.1.20:1234", "http://192.168.1.20:1234", or a full
    ".../v1" URL, and normalizes it. Returns the normalized URL that was set."""

    global client, LMSTUDIO_BASE_URL

    new_base_url = new_base_url.strip()
    if not new_base_url:
        return LMSTUDIO_BASE_URL

    if not new_base_url.startswith("http://") and not new_base_url.startswith("https://"):
        new_base_url = "http://" + new_base_url

    if not new_base_url.rstrip("/").endswith("/v1"):
        new_base_url = new_base_url.rstrip("/") + "/v1"

    LMSTUDIO_BASE_URL = new_base_url
    client = _build_client(LMSTUDIO_BASE_URL)
    return LMSTUDIO_BASE_URL


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def extract_text(path: str) -> str:

    ext = os.path.splitext(path)[1].lower()

    if ext == ".txt":

        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    elif ext == ".pdf":

        text = ""

        with pdfplumber.open(path) as pdf:

            for page in pdf.pages:

                page_text = page.extract_text() or ""
                text += page_text + "\n"

        if not text.strip():
            raise ValueError(
                "Could not extract text from PDF.\n"
                "The PDF may be scanned/image-based."
            )

        return text

    else:
        raise ValueError("Unsupported file type. Use .txt or .pdf")


# ──────────────────────────────────────────────────────────────────────────────
# CLEAN LATEX
# ──────────────────────────────────────────────────────────────────────────────
def clean_latex(text):

    # \frac{a}{b} means a divided by b, with the two arguments living in
    # SEPARATE brace groups. A naive text.replace("\frac", "/") followed by
    # stripping braces turns \frac{A}{B} into "/AB" (numerator and
    # denominator get concatenated with a stray "/" in front) instead of
    # "A/B". Converting it properly, brace group by brace group, before any
    # other replacements run, fixes that.
    def _frac_sub(match):
        return f"({match.group(1)})/({match.group(2)})"

    # Repeat in case of \frac{\frac{...}}{...}-style nesting (rare, but safe)
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", _frac_sub, text)

    replacements = {
        r"\frac": "/",  # fallback only, for any \frac the regex above couldn't parse
        r"\times": "×",
        r"\cdot": "•",
        r"\approx": "≈",
        r"\sqrt": "sqrt",
        r"\text": "",
        r"\left": "",
        r"\right": "",
        r"\(": "",
        r"\)": "",
        r"\[": "",
        r"\]": "",
        "{": "",
        "}": "",
        "$": "",
        "\\": ""
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


# ──────────────────────────────────────────────────────────────────────────────
# RAG (RETRIEVAL-AUGMENTED CONTEXT)
# ──────────────────────────────────────────────────────────────────────────────
def split_into_paragraphs(text, max_words=220):
    """Split notes into paragraph-sized units that keep a stable index, so
    retrieved context can be labeled (e.g. "Note 4") and the model can cite
    back to it. Splits on blank lines first (real paragraphs); any
    paragraph that's still too long (common with PDFs that have no blank
    lines) gets further broken into ~max_words sized pieces so retrieval
    stays granular and citations stay meaningful."""

    text = text.replace("\r\n", "\n")

    raw_paragraphs = re.split(r"\n\s*\n+", text.strip())

    paragraphs = []

    for para in raw_paragraphs:

        para = para.strip()

        if not para:
            continue

        words = para.split()

        if len(words) <= max_words:
            paragraphs.append(para)
            continue

        for i in range(0, len(words), max_words):

            sub = " ".join(words[i:i + max_words]).strip()

            if sub:
                paragraphs.append(sub)

    if not paragraphs and text.strip():
        paragraphs = [text.strip()]

    return paragraphs


class RAGIndex:
    """TF-IDF based retrieval over note chunks. Given a question, returns
    the most relevant chunks (with their original index) instead of
    dumping the whole document into the prompt. Keeping the index lets
    the model be shown a stable "Note N" label per chunk and cite it back
    in its answer."""

    def __init__(self):
        self.chunks = []
        self.vectorizer = None
        self.matrix = None

    def build(self, chunks):

        self.chunks = chunks

        if not chunks:
            self.vectorizer = None
            self.matrix = None
            return

        _ensure_sklearn()

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(chunks)

    def retrieve(self, query, k=4):
        """Returns a list of (index, chunk_text) tuples, ordered by their
        original position in the notes (so citations read top-to-bottom
        rather than by relevance score)."""

        if not self.chunks or self.vectorizer is None:
            return []

        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()

        top_idx = scores.argsort()[::-1][:k]

        results = [(int(i), self.chunks[i]) for i in top_idx if scores[i] > 0]
        results.sort(key=lambda pair: pair[0])

        return results


# ──────────────────────────────────────────────────────────────────────────────
def count_generated_questions(text):

    return len(re.findall(r"Q\d+:", text))


# ──────────────────────────────────────────────────────────────────────────────
def trim_extra_questions(text, count):

    pattern = rf"(Q{count}:.*?A{count}:.*?)(?=Q{count+1}:|$)"

    match = re.search(pattern, text, re.DOTALL)

    if match:
        return text[:match.end()].strip()

    return text


# ──────────────────────────────────────────────────────────────────────────────
def check_lmstudio_running():
    """Returns the list of loaded model IDs if LM Studio's server is reachable,
    or None if it isn't."""

    try:
        models = client.models.list()
        return [m.id for m in models.data]

    except Exception:
        return None


# ──────────────────────────────────────────────────────────────────────────────
def wants_full_detail(question: str) -> bool:
    """Detect whether a chat question is asking for a full, detailed
    explanation (longer token budget) vs. a quick factual answer (shorter,
    faster budget). Keeps most questions fast while still allowing long
    answers when they're actually needed."""

    q = question.lower()

    keywords = [
        "explain", "elaborate", "detail", "walk me through",
        "step by step", "step-by-step", "in depth", "in-depth",
        "full explanation", "thoroughly"
    ]

    if any(k in q for k in keywords):
        return True

    # References to a specific generated question, e.g. "q1", "question 3"
    if re.search(r"\bq\.?\s*\d+\b", q) or re.search(r"\bquestion\s*\d+\b", q):
        return True

    return False


# ──────────────────────────────────────────────────────────────────────────────
# CHAT AI
# ──────────────────────────────────────────────────────────────────────────────
def ask_lmstudio(
    notes: str,
    question: str,
    history: list,
    rag_index=None,
    generated_qa=None,
    generated_mcq=None
):

    if rag_index is not None and rag_index.chunks:

        retrieved = rag_index.retrieve(question, k=4)

        if retrieved:
            context = "\n\n".join(
                f"[Note {idx + 1}]\n{chunk}" for idx, chunk in retrieved
            )
        else:
            context = f"[Note 1]\n{notes[:MAX_NOTES_CHARS]}"

    else:
        context = f"[Note 1]\n{notes[:MAX_NOTES_CHARS]}"

    generated_block = ""

    if generated_qa or generated_mcq:

        generated_block = """
REFERENCE: PREVIOUSLY GENERATED QUESTIONS THIS SESSION:
The user may refer to a question by number, like "Q5", "question 5", or
"explain q5 in detail". That is NOT a term to search for in the notes --
it refers to one of the questions listed below, which the app generated
earlier in this session. Match "Q5" to the item labeled Q5 below, then
answer using that question's content plus the NOTES section for supporting
detail.
"""

        if generated_qa:
            generated_block += f"\n[Q&A Bank]\n{generated_qa}\n"

        if generated_mcq:
            generated_block += f"\n[MCQ Bank]\n{generated_mcq}\n"

    system_prompt = f"""
You are Study Buddy, an AI study assistant.

ANSWER LENGTH:
- Default: keep answers SHORT to MEDIUM (5-10 sentences, or a short list) for
  quick factual questions.
- FULL DETAIL MODE: give a thorough, multi-paragraph explanation instead
  whenever the user's message contains any of: "explain", "elaborate",
  "in detail"/"in details", "walk me through", "step by step", OR when the
  user is asking about a specific item from the Q&A Bank / MCQ Bank below
  (e.g. "q1", "question 3", "explain q5"). Referencing a question by number
  always counts as asking for a full, detailed explanation of that
  question's topic, even if the word "detail" isn't used.
- Never reply with an empty or near-empty answer. If unsure how much detail
  fits, err on the side of a fuller explanation rather than a blank or
  one-line response.

IMPORTANT:
- Use the notes as the MAIN source of understanding.
- Answer directly and to the point.
- Skip restating the question, skip unnecessary preamble, skip filler.
- Use simple educational language.

VERY IMPORTANT:
- DO NOT use LaTeX formatting.
- DO NOT write things like \\frac or \\text.
- Write equations normally.
- Example:
  (a × b) / c
{generated_block}
CITATION / GROUNDING REQUIREMENT:
- The notes below are split into labeled sections, e.g. [Note 2], [Note 5].
- At the end of your answer, add a line citing exactly which section(s) you
  drew from, in this exact format: (Source: Note 2) or, for more than one,
  (Source: Note 2, Note 5).
- Only cite section numbers that are actually shown to you below. Never
  invent a note number.
- If the user is asking about a question from the Q&A Bank or MCQ Bank
  above (e.g. "explain q5"), base your answer on that question/answer plus
  the NOTES, and still cite the Note number(s) that support it.
- If part of your answer relies on general knowledge NOT found in the notes
  shown below, say so explicitly instead of citing a note for that part
  (e.g. "This part isn't in your notes, but generally...").
- If none of the shown notes are relevant to the question, say so instead
  of citing a note.

NOTES:
{context}
"""

    messages = [{"role": "system", "content": system_prompt}]

    for h in history:
        messages.append(h)

    messages.append({"role": "user", "content": question})

    token_budget = 1200 if wants_full_detail(question) else 500

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.5,
        max_tokens=token_budget
    )

    answer = clean_latex(response.choices[0].message.content).strip()

    if not answer:
        # Local models occasionally return an empty completion (e.g. when
        # confused by a long context). Retry once with a slightly nudged
        # instruction rather than silently showing a blank reply.
        retry_messages = messages + [{
            "role": "user",
            "content": (
                "(Your previous reply came back empty. Please answer the "
                "question above with a full, detailed explanation.)"
            )
        }]

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=retry_messages,
            temperature=0.6,
            max_tokens=1200
        )

        answer = clean_latex(response.choices[0].message.content).strip()

    return answer or (
        "I couldn't generate a response for that -- could you try "
        "rephrasing the question, or asking again?"
    )


# ──────────────────────────────────────────────────────────────────────────────
# BUILD Q&A PROMPT
# ──────────────────────────────────────────────────────────────────────────────
def build_qa_prompt(notes: str, count: int, q_type: str):

    if q_type == "Theory":

        type_instruction = """
Generate THEORY questions only.

Focus on:
- definitions
- concepts
- explanations
- reasoning
- applications

Answers should explain clearly and in detail.
"""

    elif q_type == "Mathematical":

        type_instruction = """
Generate MATHEMATICAL questions only.

Focus on:
- formulas
- calculations
- derivations
- numerical solving
- probability/statistics problems

Every answer must contain:
1. Formula
2. Substitution
3. Calculation
4. Final Answer
"""

    else:  # MIXED

        type_instruction = """
Generate a MIXED question set.

IMPORTANT:
- Each question should be EITHER:
    • Theory
    OR
    • Mathematical

- NOT BOTH together.
- Randomly mix question types naturally.
"""

    prompt = f"""
You are an expert teacher creating a study question bank.

IMPORTANT:
- Try to generate EXACTLY {count} questions.
- Do NOT generate more than {count}.
- STOP after Q{count} and A{count} if you reach {count}.
- Questions do NOT need to exist word-for-word in the notes.
- Use the notes to understand the topic.
- Create intelligent exam-style questions.

{type_instruction}

CONTENT AVAILABILITY RULE (VERY IMPORTANT -- DO NOT IGNORE):
- Only generate questions that are genuinely supported by the NOTES below.
- Do NOT invent facts, formulas, numbers, or problems that are not present
  in or reasonably derivable from the notes, just to fill the quota.
- If the notes do NOT contain enough {q_type} material to honestly produce
  {count} questions:
    - Generate as many genuine {q_type} questions as the notes actually
      support. This may be fewer than {count}, and may even be 0.
    - After the last Q/A pair (or immediately if 0), add exactly one final
      line in this exact format:
      [[INSUFFICIENT: <short reason why fewer {q_type} questions were possible>]]
    - Do NOT repeat, pad, or fabricate questions just to reach {count}.
- If {q_type} is "Mixed": lean on whichever of Theory/Mathematical the
  notes actually support. Only use the [[INSUFFICIENT: ...]] marker if the
  notes don't contain enough usable material of ANY kind to reach {count}.

RULES:
- Keep questions varied.
- Use simple educational language.
- Answers must be detailed.
- Mathematical answers must show full steps.
- Theory answers should explain concepts clearly.

VERY IMPORTANT:
- DO NOT use LaTeX formatting.
- Write equations normally.
- Example:
  (a × b) / c

FORMAT STRICTLY:

Q1: question
A1: answer

Q2: question
A2: answer

Continue ONLY until Q{count} and A{count}, unless the CONTENT AVAILABILITY
RULE above applies -- in that case stop early and use the [[INSUFFICIENT: ...]]
marker instead of continuing.

NOTES:
{notes[:MAX_NOTES_CHARS]}
"""

    return prompt


# ──────────────────────────────────────────────────────────────────────────────
# INSUFFICIENT-CONTENT MARKER HELPERS
# ──────────────────────────────────────────────────────────────────────────────
INSUFFICIENT_PATTERN = re.compile(
    r"\[\[INSUFFICIENT:\s*(.*?)\s*\]\]",
    re.IGNORECASE | re.DOTALL
)


def extract_insufficient_marker(text: str):
    """
    Looks for a [[INSUFFICIENT: reason]] marker anywhere in the text.
    Returns (clean_text, reason_or_None).
    """

    match = INSUFFICIENT_PATTERN.search(text)

    if not match:
        return text, None

    reason = match.group(1).strip()
    clean_text = INSUFFICIENT_PATTERN.sub("", text).strip()

    return clean_text, reason


# ──────────────────────────────────────────────────────────────────────────────
# BUILD MCQ PROMPT
# ──────────────────────────────────────────────────────────────────────────────
def build_mcq_prompt(notes: str, count: int):

    prompt = f"""
You are an expert teacher creating a multiple-choice quiz.

IMPORTANT:
- Generate EXACTLY {count} multiple-choice questions.
- Do NOT generate more than {count}.
- Do NOT generate fewer than {count}.
- STOP after question {count}.
- Base questions on the notes below.
- Each question must have EXACTLY 4 options: A, B, C, D.
- Only ONE option should be correct.
- Make wrong options plausible, not obviously silly.
- Use simple educational language.

VERY IMPORTANT:
- DO NOT use LaTeX formatting.
- Write equations normally.
- Example:
  (a × b) / c

FORMAT STRICTLY (no extra text, no deviations):

Q1: question text
A) option text
B) option text
C) option text
D) option text
ANSWER: <correct letter, just A, B, C or D>

Q2: question text
A) option text
B) option text
C) option text
D) option text
ANSWER: <correct letter, just A, B, C or D>

Continue this EXACT format until Q{count}.

NOTES:
{notes[:MAX_NOTES_CHARS]}
"""

    return prompt


# ──────────────────────────────────────────────────────────────────────────────
def count_generated_mcqs(text):

    return len(re.findall(r"ANSWER:\s*[A-D]", text))


# ──────────────────────────────────────────────────────────────────────────────
def trim_extra_mcqs(text, count):

    matches = list(re.finditer(r"ANSWER:\s*[A-D]", text))

    if len(matches) >= count:
        return text[:matches[count - 1].end()].strip()

    return text


# ──────────────────────────────────────────────────────────────────────────────
def parse_mcq_text(text):
    """Parse strict Q/A/B/C/D/ANSWER formatted text into a list of
    {"question": str, "options": {"A": str, ...}, "answer": "A"} dicts."""

    blocks = re.split(r"\n(?=\s*Q\d+\s*:)", text.strip())

    questions = []

    for block in blocks:

        qmatch = re.search(r"Q\d+\s*:\s*(.+)", block)

        if not qmatch:
            continue

        question = qmatch.group(1).strip()

        options = {}

        for letter in ["A", "B", "C", "D"]:

            omatch = re.search(rf"{letter}\)\s*(.+)", block)

            if omatch:
                options[letter] = omatch.group(1).strip()

        amatch = re.search(r"ANSWER:\s*([A-D])", block)

        if not amatch or len(options) < 2:
            continue

        questions.append({
            "question": question,
            "options": options,
            "answer": amatch.group(1).strip()
        })

    return questions


# ──────────────────────────────────────────────────────────────────────────────
# SPACED REPETITION (SM-2, the algorithm behind Anki)
# ──────────────────────────────────────────────────────────────────────────────
# Reference: Wozniak, P.A. (1990). "SuperMemo Method" / SM-2 algorithm.
# Everything lives in a local JSON file next to this script — no server,
# no account, fits the local/privacy-first design of the rest of the app.
DECK_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "sm2_deck.json"
)

# Quality ratings fed into SM-2 (0-5 scale in the original algorithm).
# We expose only 3 buttons to the user and map them onto that scale.
QUALITY_FORGOT = 1
QUALITY_PARTIAL = 3
QUALITY_KNEW_IT = 5


def load_deck():
    """Load the saved deck of SM-2 cards from disk. Returns [] if none exists
    yet or the file is corrupted."""

    if not os.path.exists(DECK_FILE):
        return []

    try:
        with open(DECK_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_deck(deck):

    try:
        with open(DECK_FILE, "w", encoding="utf-8") as f:
            json.dump(deck, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def make_card(question, answer, source=None):
    """Create a brand-new SM-2 card, due immediately so it can be reviewed
    right after generation."""

    now_iso = datetime.now().isoformat()

    return {
        "id": uuid.uuid4().hex,
        "question": question,
        "answer": answer,
        "source": source,
        "ef": 2.5,          # easiness factor, SM-2 starts at 2.5
        "repetitions": 0,   # consecutive correct recalls
        "interval": 0,      # days until next review
        "last_reviewed": None,
        "next_review": now_iso,
        "created": now_iso
    }


def sm2_update(card, quality):
    """Update a card in-place per the SM-2 algorithm and return it.

    quality is 0-5:
        < 3  -> forgotten, restart the interval from scratch
        >= 3 -> remembered, grow the interval using the easiness factor
    """

    quality = max(0, min(5, quality))

    if quality < 3:
        card["repetitions"] = 0
        card["interval"] = 1
    else:
        reps = card.get("repetitions", 0)

        if reps == 0:
            card["interval"] = 1
        elif reps == 1:
            card["interval"] = 6
        else:
            card["interval"] = round(card["interval"] * card["ef"])

        card["repetitions"] = reps + 1

    ef = card.get("ef", 2.5) + (
        0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02)
    )

    card["ef"] = round(max(1.3, ef), 2)

    now = datetime.now()
    card["last_reviewed"] = now.isoformat()
    card["next_review"] = (now + timedelta(days=card["interval"])).isoformat()

    return card


def get_due_cards(deck):
    """Return cards whose next_review is now or in the past, oldest-due first."""

    now = datetime.now()
    due = []

    for card in deck:

        try:
            next_review = datetime.fromisoformat(card["next_review"])
        except Exception:
            next_review = now

        if next_review <= now:
            due.append(card)

    due.sort(key=lambda c: c["next_review"])

    return due


# ──────────────────────────────────────────────────────────────────────────────
def parse_qa_text(text):
    """Parse the plain 'Q1: ... A1: ...' Q&A generator output into a list of
    {"question": str, "answer": str} dicts, for feeding into the SM-2 deck."""

    blocks = re.split(r"\n(?=\s*Q\d+\s*:)", text.strip())

    pairs = []

    for block in blocks:

        qmatch = re.search(
            r"Q\d+\s*:\s*(.+?)(?=\nA\d+\s*:|$)",
            block,
            re.DOTALL
        )

        amatch = re.search(
            r"A\d+\s*:\s*(.+)",
            block,
            re.DOTALL
        )

        if not qmatch or not amatch:
            continue

        question = qmatch.group(1).strip()
        answer = amatch.group(1).strip()

        if question and answer:
            pairs.append({"question": question, "answer": answer})

    return pairs


# ──────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ──────────────────────────────────────────────────────────────────────────────
class StudyBuddyApp:

    def __init__(self, root):

        self.root = root
        self.root.title("🧠 AI Study Buddy")
        self.root.geometry("950x800")
        self.root.configure(bg="#F0F4FF")

        self.notes_text = ""
        self.chat_history = []
        self.rag_index = RAGIndex()
        self.current_file_name = None
        self.sm2_deck = load_deck()
        self.last_generated_qa = None    # raw "Q1:...A1:..." text of last Q&A batch
        self.last_generated_mcq = None   # raw text of last MCQ batch

        self.build_ui()
        self.check_lmstudio()

        # Pre-warm the sklearn import in the background so it's likely
        # already loaded by the time the user picks a file, without
        # delaying the window from appearing.
        threading.Thread(target=_ensure_sklearn, daemon=True).start()

    # ──────────────────────────────────────────────────────────────────────────
    # UI
    # ──────────────────────────────────────────────────────────────────────────
    def build_ui(self):

        # HEADER
        header = tk.Frame(self.root, bg="#3B5BDB", pady=14)
        header.pack(fill="x")

        tk.Label(
            header,
            text="🧠 AI Study Buddy",
            font=("Segoe UI", 18, "bold"),
            bg="#3B5BDB",
            fg="white"
        ).pack()

        # STATUS BAR
        self.status_var = tk.StringVar(value="Checking LM Studio...")

        self.status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Segoe UI", 10),
            bg="#FEF3C7",
            fg="#92400E",
            anchor="w",
            padx=12,
            pady=6
        )

        self.status_bar.pack(fill="x")

        # MAIN
        main = tk.Frame(self.root, bg="#F0F4FF")
        main.pack(fill="both", expand=True, padx=20, pady=12)

        # LEFT PANEL (scrollable, so it never overflows off-screen)
        left_container = tk.Frame(main, bg="#F0F4FF", width=280)
        left_container.pack(side="left", fill="y", padx=(0, 12))
        left_container.pack_propagate(False)

        left_canvas = tk.Canvas(
            left_container,
            bg="#F0F4FF",
            highlightthickness=0,
            width=280
        )

        left_scrollbar = ttk.Scrollbar(
            left_container,
            orient="vertical",
            command=left_canvas.yview
        )

        left = tk.Frame(left_canvas, bg="#F0F4FF")

        left.bind(
            "<Configure>",
            lambda e: left_canvas.configure(scrollregion=left_canvas.bbox("all"))
        )

        left_canvas.create_window((0, 0), window=left, anchor="nw", width=280)
        left_canvas.configure(yscrollcommand=left_scrollbar.set)

        left_canvas.pack(side="left", fill="both", expand=True)
        left_scrollbar.pack(side="right", fill="y")

        def _on_left_mousewheel(event):
            left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind_left_scroll(event):
            left_canvas.bind_all("<MouseWheel>", _on_left_mousewheel)

        def _unbind_left_scroll(event):
            left_canvas.unbind_all("<MouseWheel>")

        left_canvas.bind("<Enter>", _bind_left_scroll)
        left_canvas.bind("<Leave>", _unbind_left_scroll)

        self.section_label(left, "🧩 Model")

        tk.Label(
            left,
            text="Server address:",
            font=("Segoe UI", 9),
            bg="#F0F4FF",
            fg="#6B7280"
        ).pack(anchor="w")

        server_row = tk.Frame(left, bg="#F0F4FF")
        server_row.pack(fill="x", pady=(2, 6))

        self.server_var = tk.StringVar(value=LMSTUDIO_BASE_URL)

        self.server_entry = ttk.Entry(
            server_row,
            textvariable=self.server_var
        )
        self.server_entry.pack(side="left", fill="x", expand=True)
        self.server_entry.bind("<Return>", lambda e: self.connect_server())

        ttk.Button(
            server_row,
            text="🔌 Connect",
            width=10,
            command=self.connect_server
        ).pack(side="left", padx=(6, 0))

        self.model_var = tk.StringVar(value="Loading...")

        self.model_menu = ttk.Combobox(
            left,
            textvariable=self.model_var,
            values=[],
            state="readonly"
        )

        self.model_menu.pack(fill="x", pady=(4, 6))

        self.model_menu.bind(
            "<<ComboboxSelected>>",
            self.on_model_selected
        )

        tk.Frame(left, bg="#D1D5DB", height=1).pack(fill="x", pady=10)

        self.section_label(left, "📄 Study Material")

        self.file_label = tk.Label(
            left,
            text="No file selected",
            bg="#E8ECFF",
            fg="#374151",
            wraplength=240,
            justify="left",
            padx=8,
            pady=6
        )

        self.file_label.pack(fill="x", pady=(4, 6))

        ttk.Button(
            left,
            text="📂 Browse File",
            command=self.pick_file
        ).pack(fill="x", pady=2)

        self.notes_info = tk.Label(
            left,
            text="No notes loaded",
            bg="#F0F4FF",
            fg="#6B7280",
            justify="left"
        )

        self.notes_info.pack(anchor="w", pady=(8, 0))

        tk.Frame(left, bg="#D1D5DB", height=1).pack(fill="x", pady=10)

        # Q&A SECTION
        self.section_label(left, "📝 Q&A Generator")

        row1 = tk.Frame(left, bg="#F0F4FF")
        row1.pack(fill="x", pady=(4, 2))

        tk.Label(
            row1,
            text="Questions:",
            bg="#F0F4FF"
        ).pack(side="left")

        self.q_count = ttk.Spinbox(
            row1,
            from_=1,
            to=10,
            width=5
        )

        self.q_count.set(5)

        self.q_count.pack(side="left", padx=(6, 0))

        row2 = tk.Frame(left, bg="#F0F4FF")
        row2.pack(fill="x", pady=(6, 2))

        tk.Label(
            row2,
            text="Type:",
            bg="#F0F4FF"
        ).pack(side="left")

        self.q_type_var = tk.StringVar(value="Mixed")

        self.q_type_menu = ttk.Combobox(
            row2,
            textvariable=self.q_type_var,
            values=["Mixed", "Theory", "Mathematical"],
            state="readonly",
            width=15
        )

        self.q_type_menu.pack(side="left", padx=(6, 0))

        self.type_desc = tk.Label(
            left,
            text="⚗️ Random mix of theory OR mathematical questions",
            bg="#F0F4FF",
            fg="#6B7280",
            wraplength=240,
            justify="left"
        )

        self.type_desc.pack(anchor="w", pady=(2, 6))

        self.q_type_var.trace_add(
            "write",
            self.update_type_desc
        )

        self.gen_btn = tk.Button(
            left,
            text="✨ Generate Q&A",
            font=("Segoe UI", 10, "bold"),
            bg="#7C3AED",
            fg="white",
            relief="flat",
            pady=7,
            command=self.generate_qa
        )

        self.gen_btn.pack(fill="x", pady=(4, 2))

        tk.Frame(left, bg="#D1D5DB", height=1).pack(fill="x", pady=10)

        # MCQ QUIZ SECTION
        self.section_label(left, "🎯 MCQ Quiz")

        row3 = tk.Frame(left, bg="#F0F4FF")
        row3.pack(fill="x", pady=(4, 2))

        tk.Label(
            row3,
            text="Questions:",
            bg="#F0F4FF"
        ).pack(side="left")

        self.mcq_count = ttk.Spinbox(
            row3,
            from_=1,
            to=10,
            width=5
        )

        self.mcq_count.set(5)

        self.mcq_count.pack(side="left", padx=(6, 0))

        self.mcq_btn = tk.Button(
            left,
            text="🎯 Generate MCQ Quiz",
            font=("Segoe UI", 10, "bold"),
            bg="#059669",
            fg="white",
            relief="flat",
            pady=7,
            command=self.generate_mcq
        )

        self.mcq_btn.pack(fill="x", pady=(6, 2))

        tk.Frame(left, bg="#D1D5DB", height=1).pack(fill="x", pady=10)

        # SPACED REPETITION SECTION (SM-2)
        self.section_label(left, "🔁 Spaced Repetition")

        self.review_btn = tk.Button(
            left,
            text="📚 Review",
            font=("Segoe UI", 10, "bold"),
            bg="#DB2777",
            fg="white",
            relief="flat",
            pady=7,
            command=self.open_review_session
        )

        self.review_btn.pack(fill="x", pady=(4, 2))

        tk.Frame(left, bg="#D1D5DB", height=1).pack(fill="x", pady=10)

        ttk.Button(
            left,
            text="🗑 Clear Chat",
            command=self.clear_chat
        ).pack(fill="x", pady=2)


        # RIGHT PANEL
        right = tk.Frame(main, bg="#F0F4FF")
        right.pack(side="left", fill="both", expand=True)

        self.section_label(right, "💬 Chat with Your Notes")

        self.chat_display = scrolledtext.ScrolledText(
            right,
            wrap="word",
            font=("Segoe UI", 10),
            state="disabled",
            bg="white",
            fg="#111827",
            padx=12,
            pady=10
        )

        self.chat_display.pack(fill="both", expand=True, pady=(4, 8))

        self.chat_display.tag_config(
            "you",
            foreground="#1E40AF",
            font=("Segoe UI", 10, "bold")
        )

        self.chat_display.tag_config(
            "bot",
            foreground="#000000",
            font=("Segoe UI", 10, "bold")
        )

        self.chat_display.tag_config(
            "botline",
            foreground="#111827",
            font=("Segoe UI", 10)
        )

        self.chat_display.tag_config(
            "cite",
            foreground="#7C3AED",
            font=("Segoe UI", 9, "italic")
        )

        self.chat_display.tag_config(
            "qline",
            foreground="#065F46",
            font=("Segoe UI", 10, "bold")
        )

        self.chat_display.tag_config(
            "aline",
            foreground="#000000",
            font=("Segoe UI", 10)
        )

        self.chat_display.tag_config(
            "err",
            foreground="#DC2626"
        )

        self.chat_display.tag_config(
            "sys",
            foreground="#6B7280",
            font=("Segoe UI", 9, "italic")
        )

        # INPUT
        input_frame = tk.Frame(right, bg="#F0F4FF")
        input_frame.pack(fill="x")

        self.user_input = ttk.Entry(
            input_frame,
            font=("Segoe UI", 11)
        )

        self.user_input.pack(
            side="left",
            fill="x",
            expand=True,
            ipady=7
        )

        self.user_input.bind(
            "<Return>",
            lambda e: self.send_message()
        )

        self.send_btn = tk.Button(
            input_frame,
            text="Send ➤",
            font=("Segoe UI", 10, "bold"),
            bg="#3B5BDB",
            fg="white",
            relief="flat",
            padx=14,
            command=self.send_message
        )

        self.send_btn.pack(
            side="left",
            padx=(8, 0),
            ipady=7
        )

    # ──────────────────────────────────────────────────────────────────────────
    def section_label(self, parent, text, pady=(0, 2)):

        tk.Label(
            parent,
            text=text,
            font=("Segoe UI", 10, "bold"),
            bg="#F0F4FF",
            fg="#1E3A8A"
        ).pack(anchor="w", pady=pady)

    # ──────────────────────────────────────────────────────────────────────────
    def update_type_desc(self, *args):

        desc = {
            "Mixed": "⚗️ Random mix of theory OR mathematical questions",
            "Theory": "📘 Concepts & explanations",
            "Mathematical": "🔢 Calculations & formulas"
        }

        self.type_desc.config(
            text=desc.get(self.q_type_var.get(), "")
        )

    # ──────────────────────────────────────────────────────────────────────────
    def connect_server(self):
        """Called when the user edits the server-address box and hits Enter
        or clicks Connect. Rebuilds the client against the new address and
        re-checks connectivity / re-lists models."""

        normalized = set_server_url(self.server_var.get())
        self.server_var.set(normalized)

        self.status_var.set("Checking LM Studio...")
        self.status_bar.config(bg="#FEF3C7", fg="#92400E")

        self.check_lmstudio()

    # ──────────────────────────────────────────────────────────────────────────
    def check_lmstudio(self):

        def worker():

            models = check_lmstudio_running()
            self.root.after(0, lambda: self.lmstudio_result(models))

        threading.Thread(target=worker, daemon=True).start()

    # ──────────────────────────────────────────────────────────────────────────
    def lmstudio_result(self, models):

        global MODEL_NAME

        if models:
            self.model_menu.config(values=models)
            self.model_var.set(models[0])
            MODEL_NAME = models[0]
            self.lmstudio_ok()
        else:
            self.model_var.set("(none)")
            self.lmstudio_error()

    # ──────────────────────────────────────────────────────────────────────────
    def on_model_selected(self, event=None):

        global MODEL_NAME
        MODEL_NAME = self.model_var.get()

    # ──────────────────────────────────────────────────────────────────────────
    def lmstudio_ok(self):

        self.status_var.set(f"✅ Ready to study! (model: {MODEL_NAME})")
        self.status_bar.config(
            bg="#D1FAE5",
            fg="#065F46"
        )

    # ──────────────────────────────────────────────────────────────────────────
    def lmstudio_error(self):

        self.status_var.set("❌ LM Studio not reachable!")

        self.status_bar.config(
            bg="#FEE2E2",
            fg="#991B1B"
        )

        messagebox.showerror(
            "LM Studio Error",
            "Could not connect to LM Studio.\n\n"
            f"Tried: {LMSTUDIO_BASE_URL}\n\n"
            "1. Open LM Studio\n"
            "2. Load a model\n"
            "3. Go to the 'Developer' tab and click 'Start Server'\n"
            f"   (make sure it's running at {LMSTUDIO_BASE_URL.replace('/v1', '')})"
        )

    # ──────────────────────────────────────────────────────────────────────────
    def pick_file(self):

        path = filedialog.askopenfilename(
            title="Select Study File",
            filetypes=[
                ("Supported", "*.txt *.pdf"),
                ("PDF", "*.pdf"),
                ("Text", "*.txt")
            ]
        )

        if not path:
            return

        try:

            self.notes_text = extract_text(path)

            name = os.path.basename(path)

            self.current_file_name = name
            self.file_label.config(text=name)

            self.chat_history = []

            self.rag_index.build(split_into_paragraphs(self.notes_text))

            self.update_notes_info()

            self.append_chat(
                "sys",
                f"📄 Loaded: {name}\n\n"
            )

        except Exception as e:

            messagebox.showerror(
                "Error",
                str(e)
            )

    # ──────────────────────────────────────────────────────────────────────────
    def update_notes_info(self):

        words = len(self.notes_text.split())
        chars = len(self.notes_text)

        self.notes_info.config(
            text=f"✅ Notes Ready\n{words:,} words · {chars:,} characters",
            fg="#065F46"
        )

    # ──────────────────────────────────────────────────────────────────────────
    def send_message(self):

        question = self.user_input.get().strip()

        if not question:
            return

        if not self.notes_text:

            messagebox.showwarning(
                "No Notes",
                "Please load notes first."
            )

            return

        self.user_input.delete(0, "end")

        self.append_chat(
            "you",
            f"You: {question}\n"
        )

        self.send_btn.config(
            state="disabled",
            text="Thinking..."
        )

        threading.Thread(
            target=self.chat_worker,
            args=(question,),
            daemon=True
        ).start()

    # ──────────────────────────────────────────────────────────────────────────
    def chat_worker(self, question):

        try:

            answer = ask_lmstudio(
                self.notes_text,
                question,
                self.chat_history,
                self.rag_index,
                generated_qa=self.last_generated_qa,
                generated_mcq=self.last_generated_mcq
            )

            self.chat_history.append(
                {"role": "user", "content": question}
            )

            self.chat_history.append(
                {"role": "assistant", "content": answer}
            )

            self.root.after(
                0,
                lambda: self.append_bot_answer("Study Buddy:\n", answer)
            )

        except Exception as e:

            self.root.after(
                0,
                lambda: self.append_chat(
                    "err",
                    f"❌ Error: {e}\n\n"
                )
            )

        finally:

            self.root.after(
                0,
                lambda: self.send_btn.config(
                    state="normal",
                    text="Send ➤"
                )
            )

    # ──────────────────────────────────────────────────────────────────────────
    def generate_qa(self):

        if not self.notes_text:

            messagebox.showwarning(
                "No Notes",
                "Please load notes first."
            )

            return

        count = int(self.q_count.get())
        count = max(1, min(10, count))
        self.q_count.set(count)

        q_type = self.q_type_var.get()

        self.gen_btn.config(
            state="disabled",
            text="Generating..."
        )

        self.append_chat(
            "sys",
            f"✨ Generating EXACTLY {count} {q_type} questions...\n\n"
        )

        def worker():

            try:

                prompt = build_qa_prompt(
                    self.notes_text,
                    count,
                    q_type
                )

                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.6,
                    max_tokens=4000
                )

                result = clean_latex(
                    response.choices[0].message.content
                )

                result, insufficient_reason = extract_insufficient_marker(
                    result
                )

                generated = count_generated_questions(result)

                if generated > count:
                    generated = count

                MAX_CONTINUATIONS = 2
                continuation_attempts = 0

                while (
                    generated < count
                    and insufficient_reason is None
                    and continuation_attempts < MAX_CONTINUATIONS
                ):

                    continuation_attempts += 1

                    continuation_prompt = f"""
Continue generating remaining {q_type} questions.

You already generated {generated} questions.

Continue from:
Q{generated + 1}

STOP after:
Q{count}

DO NOT repeat questions.

If the notes do NOT contain enough remaining {q_type} material to
honestly continue, do NOT fabricate more questions. Instead, stop and
add exactly one final line:
[[INSUFFICIENT: <short reason>]]
"""

                    response2 = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=[
                            {
                                "role": "assistant",
                                "content": result
                            },
                            {
                                "role": "user",
                                "content": continuation_prompt
                            }
                        ],
                        temperature=0.6,
                        max_tokens=3000
                    )

                    extra = clean_latex(
                        response2.choices[0].message.content
                    )

                    extra, insufficient_reason = extract_insufficient_marker(
                        extra
                    )

                    result += "\n" + extra

                    result = trim_extra_questions(
                        result,
                        count
                    )

                    generated = count_generated_questions(result)

                result = trim_extra_questions(
                    result,
                    count
                )

                generated = count_generated_questions(result)

                if generated < count:

                    if insufficient_reason:
                        note = (
                            f"⚠️ Only {generated} out of {count} requested "
                            f"{q_type} question(s) could be generated.\n"
                            f"Reason: {insufficient_reason}\n\n"
                        )
                    else:
                        note = (
                            f"⚠️ Only {generated} out of {count} requested "
                            f"{q_type} question(s) could be generated from "
                            "this document -- it doesn't seem to contain "
                            "enough suitable material.\n\n"
                        )

                    self.root.after(
                        0,
                        lambda note=note: self.append_chat("sys", note)
                    )

                header_count = generated if generated > 0 else count

                self.root.after(
                    0,
                    lambda: self.append_qa(
                        f"Study Buddy [{q_type} · {header_count} Questions]\n\n",
                        result
                    )
                )

                self.root.after(
                    0,
                    lambda: setattr(self, "last_generated_qa", result)
                )

                qa_pairs = parse_qa_text(result)

                if qa_pairs:

                    self.root.after(
                        0,
                        lambda: self.add_qa_to_deck(qa_pairs)
                    )

            except Exception as e:

                self.root.after(
                    0,
                    lambda: self.append_chat(
                        "err",
                        f"❌ Error: {e}\n\n"
                    )
                )

            finally:

                self.root.after(
                    0,
                    lambda: self.gen_btn.config(
                        state="normal",
                        text="✨ Generate Q&A"
                    )
                )

        threading.Thread(
            target=worker,
            daemon=True
        ).start()

    # ──────────────────────────────────────────────────────────────────────────
    def generate_mcq(self):

        if not self.notes_text:

            messagebox.showwarning(
                "No Notes",
                "Please load notes first."
            )

            return

        count = int(self.mcq_count.get())
        count = max(1, min(10, count))
        self.mcq_count.set(count)

        self.mcq_btn.config(
            state="disabled",
            text="Generating..."
        )

        self.append_chat(
            "sys",
            f"🎯 Generating {count} MCQ question(s)...\n\n"
        )

        def worker():

            try:

                prompt = build_mcq_prompt(
                    self.notes_text,
                    count
                )

                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.6,
                    max_tokens=4000
                )

                result = clean_latex(
                    response.choices[0].message.content
                )

                generated = count_generated_mcqs(result)

                if generated > count:
                    result = trim_extra_mcqs(result, count)
                    generated = count_generated_mcqs(result)

                while generated < count:

                    continuation_prompt = f"""
Continue generating remaining MCQ questions.

You already generated {generated} questions.

Continue from:
Q{generated + 1}

STOP after Q{count}.

DO NOT repeat questions. Follow the EXACT same format
(Q, A), B), C), D), ANSWER:).
"""

                    response2 = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=[
                            {
                                "role": "assistant",
                                "content": result
                            },
                            {
                                "role": "user",
                                "content": continuation_prompt
                            }
                        ],
                        temperature=0.6,
                        max_tokens=3000
                    )

                    extra = clean_latex(
                        response2.choices[0].message.content
                    )

                    result += "\n" + extra

                    result = trim_extra_mcqs(result, count)

                    generated = count_generated_mcqs(result)

                result = trim_extra_mcqs(result, count)

                questions = parse_mcq_text(result)

                if not questions:
                    raise ValueError(
                        "Could not parse MCQ questions from the AI response. "
                        "Try again."
                    )

                self.root.after(
                    0,
                    lambda: setattr(self, "last_generated_mcq", result)
                )

                self.root.after(
                    0,
                    lambda: self.append_chat(
                        "sys",
                        f"🎯 Generated {len(questions)} MCQ question(s)! "
                        "Opening quiz window...\n\n"
                    )
                )

                self.root.after(
                    0,
                    lambda: self.open_mcq_quiz(questions)
                )

            except Exception as e:

                self.root.after(
                    0,
                    lambda: self.append_chat(
                        "err",
                        f"❌ Error: {e}\n\n"
                    )
                )

            finally:

                self.root.after(
                    0,
                    lambda: self.mcq_btn.config(
                        state="normal",
                        text="🎯 Generate MCQ Quiz"
                    )
                )

        threading.Thread(
            target=worker,
            daemon=True
        ).start()

    # ──────────────────────────────────────────────────────────────────────────
    def open_mcq_quiz(self, questions):
        """Open a popup window with a scrollable MCQ quiz. Options use custom
        click-selectable circle indicators (not native Radiobuttons, which have
        a known Windows/Tk bug that renders them as permanently 'selected').
        Submit scores it and highlights correct/wrong answers in green/red."""

        quiz_win = tk.Toplevel(self.root)
        quiz_win.title("🎯 MCQ Quiz")
        quiz_win.geometry("700x620")
        quiz_win.configure(bg="#F0F4FF")

        tk.Label(
            quiz_win,
            text=f"🎯 MCQ Quiz — {len(questions)} Question(s)",
            font=("Segoe UI", 14, "bold"),
            bg="#3B5BDB",
            fg="white",
            pady=10
        ).pack(fill="x")

        # SCROLLABLE AREA
        container = tk.Frame(quiz_win, bg="#F0F4FF")
        container.pack(fill="both", expand=True)

        canvas = tk.Canvas(container, bg="#F0F4FF", highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg="#F0F4FF")

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        scroll_win_id = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        def _on_canvas_configure(event):
            canvas.itemconfig(scroll_win_id, width=event.width)

        canvas.bind("<Configure>", _on_canvas_configure)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        # answer_selected[i] holds the chosen letter for question i, or None
        answer_selected = [None] * len(questions)
        option_widgets = []

        def select_option(q_idx, letter):

            answer_selected[q_idx] = letter

            for l, widgets in option_widgets[q_idx].items():

                if l == letter:
                    widgets["indicator"].config(text="●", fg="#000000")
                else:
                    widgets["indicator"].config(text="○", fg="#6B7280")

        for i, q in enumerate(questions, start=1):

            qframe = tk.Frame(
                scroll_frame,
                bg="white",
                padx=12,
                pady=10,
                highlightbackground="#D1D5DB",
                highlightthickness=1
            )

            qframe.pack(fill="x", pady=6, padx=8)

            tk.Label(
                qframe,
                text=f"Q{i}. {q['question']}",
                bg="white",
                fg="#111827",
                font=("Segoe UI", 11, "bold"),
                wraplength=620,
                justify="left"
            ).pack(anchor="w", pady=(0, 6))

            widgets = {}

            for letter in ["A", "B", "C", "D"]:

                if letter not in q["options"]:
                    continue

                row = tk.Frame(qframe, bg="white")
                row.pack(anchor="w", fill="x", pady=2)

                indicator = tk.Label(
                    row,
                    text="○",
                    font=("Segoe UI", 13),
                    bg="white",
                    fg="#6B7280",
                    width=2
                )

                indicator.pack(side="left")

                option_label = tk.Label(
                    row,
                    text=f"{letter}) {q['options'][letter]}",
                    bg="white",
                    fg="#111827",
                    anchor="w",
                    justify="left",
                    wraplength=580,
                    font=("Segoe UI", 10)
                )

                option_label.pack(side="left", fill="x", expand=True)

                for widget in (row, indicator, option_label):
                    widget.config(cursor="hand2")
                    widget.bind(
                        "<Button-1>",
                        lambda e, qi=i - 1, l=letter: select_option(qi, l)
                    )

                widgets[letter] = {
                    "row": row,
                    "indicator": indicator,
                    "label": option_label
                }

            option_widgets.append(widgets)

        result_label = tk.Label(
            quiz_win,
            text="",
            bg="#F0F4FF",
            font=("Segoe UI", 12, "bold"),
            fg="#1E3A8A"
        )

        result_label.pack(pady=(6, 4))

        def submit_quiz():

            unanswered = sum(1 for v in answer_selected if not v)

            if unanswered:

                proceed = messagebox.askyesno(
                    "Unanswered Questions",
                    f"{unanswered} question(s) are unanswered.\n"
                    "Submit anyway?"
                )

                if not proceed:
                    return

            score = 0
            total = len(questions)

            for idx, q in enumerate(questions):

                selected = answer_selected[idx]
                correct = q["answer"]

                for letter, widgets in option_widgets[idx].items():
                    widgets["label"].config(fg="#111827")
                    widgets["indicator"].config(fg="#6B7280")

                if correct in option_widgets[idx]:
                    option_widgets[idx][correct]["label"].config(fg="#065F46")
                    option_widgets[idx][correct]["indicator"].config(
                        text="●", fg="#065F46"
                    )

                if selected == correct:
                    score += 1
                elif selected and selected in option_widgets[idx]:
                    option_widgets[idx][selected]["label"].config(fg="#DC2626")
                    option_widgets[idx][selected]["indicator"].config(
                        text="●", fg="#DC2626"
                    )

            pct = round((score / total) * 100) if total else 0

            result_label.config(
                text=f"✅ You got {score}/{total} correct ({pct}%)"
            )

            submit_btn.config(
                state="disabled",
                text="Submitted"
            )

        submit_btn = tk.Button(
            quiz_win,
            text="✅ Submit Answers",
            font=("Segoe UI", 11, "bold"),
            bg="#7C3AED",
            fg="white",
            relief="flat",
            pady=8,
            command=submit_quiz
        )

        submit_btn.pack(fill="x", padx=20, pady=(2, 14))

        def on_close():
            canvas.unbind_all("<MouseWheel>")
            quiz_win.destroy()

        quiz_win.protocol("WM_DELETE_WINDOW", on_close)

    # ──────────────────────────────────────────────────────────────────────────
    def append_chat(self, tag, text):

        self.chat_display.config(state="normal")

        self.chat_display.insert(
            "end",
            text,
            tag
        )

        self.chat_display.see("end")

        self.chat_display.config(state="disabled")

    # ──────────────────────────────────────────────────────────────────────────
    def append_bot_answer(self, header, answer):
        """Insert a chat answer, highlighting any (Source: Note N) citation
        markers in a distinct color so it's visually clear which parts of
        the reply are grounded in the notes vs. general knowledge."""

        self.chat_display.config(state="normal")

        self.chat_display.insert("end", header, "bot")

        pattern = re.compile(r"(\(Source:[^)]*\))")

        parts = pattern.split(answer)

        for part in parts:

            if not part:
                continue

            if pattern.match(part):
                self.chat_display.insert("end", part, "cite")
            else:
                self.chat_display.insert("end", part, "botline")

        self.chat_display.insert("end", "\n\n")

        self.chat_display.see("end")

        self.chat_display.config(state="disabled")

    # ──────────────────────────────────────────────────────────────────────────
    def append_qa(self, header, qa_text):
        """Insert generated Q&A text, coloring question lines green
        and answer lines black."""

        self.chat_display.config(state="normal")

        self.chat_display.insert("end", header, "sys")

        current_tag = "aline"

        for line in qa_text.split("\n"):

            if re.match(r"^Q\d+:", line):
                current_tag = "qline"
            elif re.match(r"^A\d+:", line):
                current_tag = "aline"

            self.chat_display.insert("end", line + "\n", current_tag)

        self.chat_display.insert("end", "\n")

        self.chat_display.see("end")

        self.chat_display.config(state="disabled")

    # ──────────────────────────────────────────────────────────────────────────
    def clear_chat(self):

        self.chat_history = []

        self.chat_display.config(state="normal")
        self.chat_display.delete("1.0", "end")
        self.chat_display.config(state="disabled")

        self.append_chat(
            "sys",
            "🔄 Chat cleared!\n\n"
        )

    # ──────────────────────────────────────────────────────────────────────────
    # SPACED REPETITION (SM-2)
    # ──────────────────────────────────────────────────────────────────────────
    def add_qa_to_deck(self, qa_pairs):
        """Turn freshly generated Q&A pairs into SM-2 cards, due immediately.

        Any card from a previous batch that was never actually reviewed
        (repetitions == 0) gets dropped here, so a fresh generation always
        replaces an unreviewed leftover batch instead of piling on top of
        it. Cards that HAVE been reviewed at least once are left alone --
        those keep following their normal SM-2 schedule and will come back
        as "due" whenever they're actually due again."""

        self.sm2_deck = [
            c for c in self.sm2_deck if c.get("repetitions", 0) > 0
        ]

        new_cards = []

        for pair in qa_pairs:

            card = make_card(
                pair["question"],
                pair["answer"],
                source=self.current_file_name
            )

            new_cards.append(card)
            self.sm2_deck.append(card)

        save_deck(self.sm2_deck)

        self.append_chat(
            "sys",
            f"🔁 Added {len(new_cards)} card(s) to your spaced repetition "
            "deck (SM-2). Click 'Review' to review them now.\n\n"
        )

    # ──────────────────────────────────────────────────────────────────────────
    def open_review_session(self):
        """Review every card in the whole deck that is currently due
        (this is the normal, cumulative SM-2 behavior)."""

        due_cards = get_due_cards(self.sm2_deck)

        if not due_cards:

            messagebox.showinfo(
                "All Caught Up",
                "No cards are due for review right now.\n\n"
                "Generate more Q&A to add cards, or come back later — "
                "SM-2 schedules cards based on how well you know them."
            )

            return

        self._start_review_session(due_cards)

    # ──────────────────────────────────────────────────────────────────────────
    def _start_review_session(self, due_cards):
        """Shared review-window logic. Takes an explicit list of cards to
        review (either 'all due' or 'last batch only')."""

        session = {"index": 0, "cards": due_cards, "graded": 0}

        review_win = tk.Toplevel(self.root)
        review_win.title("📚 Spaced Repetition Review")
        review_win.geometry("680x600")
        review_win.minsize(480, 420)
        review_win.configure(bg="#F0F4FF")

        header = tk.Label(
            review_win,
            text="",
            font=("Segoe UI", 12, "bold"),
            bg="#DB2777",
            fg="white",
            pady=10
        )

        header.pack(fill="x")

        # ── FIXED CONTROL BAR (always visible, never scrolls away) ──────────
        controls = tk.Frame(review_win, bg="#F0F4FF")
        controls.pack(side="bottom", fill="x", padx=14, pady=14)

        show_btn = tk.Button(
            controls,
            text="👁 Show Answer",
            font=("Segoe UI", 10, "bold"),
            bg="#3B5BDB",
            fg="white",
            relief="flat",
            pady=8
        )

        show_btn.pack(fill="x", pady=(0, 8))

        grade_frame = tk.Frame(controls, bg="#F0F4FF")
        grade_frame.pack(fill="x")

        forgot_btn = tk.Button(
            grade_frame,
            text="😵 Forgot",
            font=("Segoe UI", 10, "bold"),
            bg="#DC2626",
            fg="white",
            relief="flat",
            pady=8,
            state="disabled"
        )

        forgot_btn.pack(side="left", expand=True, fill="x", padx=(0, 4))

        partial_btn = tk.Button(
            grade_frame,
            text="🤔 Partially",
            font=("Segoe UI", 10, "bold"),
            bg="#D97706",
            fg="white",
            relief="flat",
            pady=8,
            state="disabled"
        )

        partial_btn.pack(side="left", expand=True, fill="x", padx=4)

        knew_btn = tk.Button(
            grade_frame,
            text="😄 Knew It",
            font=("Segoe UI", 10, "bold"),
            bg="#059669",
            fg="white",
            relief="flat",
            pady=8,
            state="disabled"
        )

        knew_btn.pack(side="left", expand=True, fill="x", padx=(4, 0))

        # ── SCROLLABLE CARD AREA (question + answer, can be arbitrarily long) ─
        container = tk.Frame(review_win, bg="#F0F4FF")
        container.pack(fill="both", expand=True, padx=14, pady=(14, 0))

        canvas = tk.Canvas(container, bg="white", highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        card_frame = tk.Frame(canvas, bg="white", padx=16, pady=16)

        card_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas_window = canvas.create_window((0, 0), window=card_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def _on_canvas_configure(event):
            canvas.itemconfig(canvas_window, width=event.width)
            wrap = max(200, event.width - 40)
            question_label.config(wraplength=wrap)
            answer_label.config(wraplength=wrap)

        canvas.bind("<Configure>", _on_canvas_configure)

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        question_label = tk.Label(
            card_frame,
            text="",
            font=("Segoe UI", 12, "bold"),
            bg="white",
            fg="#111827",
            wraplength=540,
            justify="left"
        )

        question_label.pack(anchor="w", pady=(0, 10))

        answer_label = tk.Label(
            card_frame,
            text="",
            font=("Segoe UI", 11),
            bg="white",
            fg="#065F46",
            wraplength=540,
            justify="left"
        )

        answer_label.pack(anchor="w")

        # ── LOGIC ─────────────────────────────────────────────────────────────
        def show_card():

            card = session["cards"][session["index"]]

            header.config(
                text=f"Card {session['index'] + 1} of {len(session['cards'])}"
            )

            question_label.config(text=f"Q: {card['question']}")
            answer_label.config(text="")

            show_btn.config(state="normal")
            forgot_btn.config(state="disabled")
            partial_btn.config(state="disabled")
            knew_btn.config(state="disabled")

            canvas.yview_moveto(0)

        def reveal_answer():

            card = session["cards"][session["index"]]

            answer_label.config(text=f"A: {card['answer']}")
            show_btn.config(state="disabled")

            forgot_btn.config(state="normal")
            partial_btn.config(state="normal")
            knew_btn.config(state="normal")

            review_win.after(
                50,
                lambda: canvas.configure(scrollregion=canvas.bbox("all"))
            )

        def grade(quality):

            card = session["cards"][session["index"]]

            sm2_update(card, quality)
            save_deck(self.sm2_deck)

            session["graded"] += 1
            session["index"] += 1

            if session["index"] < len(session["cards"]):
                show_card()
            else:
                on_close()

                messagebox.showinfo(
                    "Review Complete",
                    f"🎉 Reviewed {session['graded']} card(s)!\n\n"
                    "SM-2 has rescheduled each one based on how well "
                    "you knew it."
                )

        def on_close():
            canvas.unbind_all("<MouseWheel>")
            review_win.destroy()

        show_btn.config(command=reveal_answer)
        forgot_btn.config(command=lambda: grade(QUALITY_FORGOT))
        partial_btn.config(command=lambda: grade(QUALITY_PARTIAL))
        knew_btn.config(command=lambda: grade(QUALITY_KNEW_IT))

        review_win.protocol("WM_DELETE_WINDOW", on_close)

        show_card()


# ──────────────────────────────────────────────────────────────────────────────
# RUN
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    root = tk.Tk()

    app = StudyBuddyApp(root)

    root.mainloop()