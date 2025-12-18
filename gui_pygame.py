# gui_pygame.py


import sys
import re
import pygame
import threading
import traceback
from tkinter import Tk, filedialog
from pdf_loader import extract_text_from_pdf
from vector import build_retriever
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# ---------------- Config ----------------
FS_FULLSCREEN = False   # <--- Windowed mode (do NOT use fullscreen)
WINDOW_W, WINDOW_H = 1200, 800

BG = (28, 30, 34)
PANEL = (18, 20, 22)
BUTTON1 = (70, 130, 255)
BUTTON2 = (50, 200, 120)
TEXT_COLOR = (230, 230, 230)
ERROR_COLOR = (220, 100, 100)

MODEL_NAME = "llama3.2"
TOP_K = 8

# ---------------- State (globals) ----------------
_llm = None
_retriever = None
_loaded_pdf_paths = []
_output_lines = []
_scroll_offset = 0

# rendering/cache globals (initialized)
_text_cache_surface = None
_text_cache_height = 0
_text_cache_needs_update = True
_rendered_wrapped_lines = []

# quiz controls
quiz_count = 5
quiz_type = "MCQ"
question_input = ""

# ---------------- Prompts (improved) ----------------
SHORT_NOTES_PROMPT = ChatPromptTemplate.from_template("""
You are a study assistant that writes concise, exam-ready short notes using ONLY the given PDF context.

OUTPUT REQUIREMENTS (strict):
- Keep it short and high-yield (suitable for last-minute revision).
- Use bullets, short phrases (1–2 lines per bullet).
- Organize exactly with these labeled sections:

Short Summary:
- <3–6 bullets of the most important ideas>

Key Definitions:
- Term: short definition (1 line)

Important Formulae:
- Formula: meaning and when to apply (1 line each)

Core Concepts:
- Concept: 2–4 line concise explanation

High-Yield Points:
- Bullet items (tips, common mistakes, mnemonics)

RULES:
- Use ONLY information present in the PDF.
- Do NOT invent facts, formulas, or examples.
- If a section is not present, write "None in PDF" for that section.

PDF CONTEXT:
{context}
""")

MCQ_QUIZ_PROMPT = ChatPromptTemplate.from_template("""
You are a study assistant. Generate EXACTLY {num_questions} multiple-choice questions (MCQs) using ONLY the given PDF context.

OUTPUT FORMAT (must follow exactly):
Questions:
1. <question text>
A) <option A>
B) <option B>
C) <option C>
D) <option D>
Answer: <A/B/C/D>

2. <question text>
A) ...
B) ...
C) ...
D) ...
Answer: <A/B/C/D>

... up to {num_questions}

RULES (strict):
1) DO NOT output True/False questions as the primary format. At most 1 in 8 may be T/F and only if the PDF strongly supports it.
2) Every MCQ must have exactly 4 options labeled A)–D).
3) Options must be plausible distractors (grammatically parallel and short).
4) Exactly one option is correct.
5) Do NOT add explanations after the Answer line.
6) Use only facts/formulas/examples present in the PDF. If a fact isn't present, prefer conceptual or reasoning questions derived from context.
7) Keep question length reasonable (1–2 lines) and options 1 line each.

PDF CONTEXT:
{context}
""")

DESC_QUIZ_PROMPT = ChatPromptTemplate.from_template("""
You are a study assistant. Generate EXACTLY {num_questions} descriptive short-answer questions using ONLY the given PDF context.

FORMAT (strict):
1) Question: <question text>
   Answer: <2–4 line concise model answer>

2) Question: ...
   Answer: ...

RULES:
- Answers must be concise (2–4 lines) and directly supported by the PDF.
- Do NOT invent content. If insufficient information exists, write "The PDF does not contain enough information."
- Keep answers exam-friendly.

PDF CONTEXT:
{context}
""")

QUESTION_PROMPT = ChatPromptTemplate.from_template("""
You are a study assistant. Answer concisely using ONLY the given PDF context.

Return answers in this format:

1) Direct answer (1-2 lines)
2) Short explanation (2-4 lines)
3) Formula (if present): list the formula exactly as in the PDF and explain symbols briefly

If the PDF doesn't contain the answer, say exactly:
"The PDF does not provide enough information to answer this question."

PDF CONTEXT:
{context}

Question:
{question}
""")

# ---------------- Utilities ----------------
def append_output(text):
    """Append text to the output buffer; mark cache dirty."""
    global _output_lines, _scroll_offset, _text_cache_needs_update
    if text is None:
        return
    lines = str(text).splitlines()
    _output_lines.extend(lines)
    # keep memory bounded
    max_lines = 8000
    if len(_output_lines) > max_lines:
        _output_lines = _output_lines[-max_lines:]
    _scroll_offset = max(0, len(_output_lines) - visible_lines())
    _text_cache_needs_update = True

def visible_lines():
    if line_height is None:
        return 20
    return max(3, (TEXT_AREA_H // line_height) - 1)

def wrap_line_to_width(font, text, max_width):
    words = text.split(" ")
    if not words:
        return [""]
    lines = []
    cur = words[0]
    for w in words[1:]:
        test = cur + " " + w
        w_px, _ = font.size(test)
        if w_px <= max_width:
            cur = test
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines

# ---------------- LLM helpers ----------------
def init_model():
    global _llm
    if _llm is not None:
        return True
    try:
        _llm = OllamaLLM(model=MODEL_NAME)
        append_output("Model initialized.")
        return True
    except Exception as e:
        append_output(f"Model init failed: {e}")
        _llm = None
        return False

def generate_from_context(prompt_template, context, **kwargs):
    if not init_model():
        return "Model not available. Ensure 'ollama serve' and model are running."
    try:
        chain = prompt_template | _llm
        result = chain.invoke({"context": context, **kwargs})
        return str(result)
    except Exception as e:
        return f"[LLM Error] {e}"

# ---------------- Retriever helpers ----------------
def build_retriever_from_text(combined_text):
    return build_retriever(combined_text, k=TOP_K)

def get_top_contexts_for_query(query, k=TOP_K):
    if _retriever is None:
        return []
    try:
        docs = _retriever.get_relevant_documents(query)
    except Exception:
        try:
            docs = _retriever.invoke(query)
        except Exception:
            try:
                docs = _retriever.similarity_search(query, k=k)
            except Exception as e:
                append_output(f"Retriever call failed: {e}")
                return []
    texts = []
    for d in docs[:k]:
        if hasattr(d, "page_content"):
            texts.append(d.page_content)
        elif isinstance(d, dict) and 'page_content' in d:
            texts.append(d['page_content'])
        else:
            texts.append(str(d))
    return texts

# ---------------- MCQ Validator & Helpers ----------------
mcq_question_re = re.compile(r'^\s*\d+\.\s', flags=re.MULTILINE)
option_re = re.compile(r'^[\s]*[A-D]\)\s', flags=re.MULTILINE)
answer_line_re = re.compile(r'^\s*Answer:\s*([A-D])', flags=re.MULTILINE | re.IGNORECASE)

def analyze_mcq_output(text):
    """
    Return dict with:
      - num_questions
      - questions_with_all_options (int)
      - tf_count (int)  # questions that are T/F or options include True/False heavily
      - answers (list of letters)
      - problems (list of str)
    """
    problems = []
    lines = text.splitlines()
    # Find question starts by numbering "1." style
    q_indices = [i for i,l in enumerate(lines) if re.match(r'^\s*\d+\.', l)]
    num_q = len(q_indices)
    # Split into blocks for each question
    q_blocks = []
    for idx,pos in enumerate(q_indices):
        start = pos
        end = q_indices[idx+1] if idx+1 < len(q_indices) else len(lines)
        q_blocks.append("\n".join(lines[start:end]))
    questions_with_all_options = 0
    tf_count = 0
    for qb in q_blocks:
        opts = re.findall(r'^[\s]*([A-D])\)\s*(.+)$', qb, flags=re.MULTILINE)
        labels = [o[0] for o in opts]
        if set(labels) >= set(['A','B','C','D']):
            questions_with_all_options += 1
        # detect if options are T/F style or options are "True"/"False"
        tf_opts = [o[1].strip().lower() for o in opts if o[1].strip().lower() in ('true','false','t','f')]
        if len(tf_opts) >= 2:
            tf_count += 1
    answers = re.findall(answer_line_re, text)
    answers = [a.strip().upper() for a in answers]
    # quick checks
    if num_q == 0:
        problems.append("No numbered questions (e.g. '1.') found.")
    if questions_with_all_options < num_q:
        problems.append(f"{num_q - questions_with_all_options} question(s) missing A/B/C/D options.")
    return {
        "num_questions": num_q,
        "questions_with_all_options": questions_with_all_options,
        "tf_count": tf_count,
        "answers": answers,
        "problems": problems
    }

def extract_answer_key(text):
    # return list of "1) A" or "Answer: A" lines but normalized
    ans_lines = []
    # pick both "Answer: X" and "1) X" patterns in an answer block
    for m in re.finditer(r'(?:Answer:\s*([A-D])|^\s*(\d+)[\).\s]+\s*([A-D]))', text, flags=re.MULTILINE | re.IGNORECASE):
        letter = m.group(1) or m.group(3)
        if letter:
            ans_lines.append(letter.strip().upper())
    # If nothing found, fallback to searching "Answer: X"
    if not ans_lines:
        for m in re.finditer(r'Answer:\s*([A-D])', text, flags=re.IGNORECASE):
            ans_lines.append(m.group(1).strip().upper())
    return ans_lines

# ---------------- Threading wrapper ----------------
def threaded(fn):
    def wrapped(*a, **kw):
        t = threading.Thread(target=lambda: _thread_wrapper(fn, *a, **kw), daemon=True)
        t.start()
    return wrapped

def _thread_wrapper(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except Exception:
        # print stacktrace into the output so user can paste it if needed
        tb = "".join(traceback.format_exception(*sys.exc_info()))
        append_output("Error in background task:\n" + tb)

# ---------------- Background actions ----------------
@threaded
def load_pdfs_action():
    global _retriever, _loaded_pdf_paths
    append_output("Opening file picker...")
    try:
        root = Tk()
        root.withdraw()
        paths = filedialog.askopenfilenames(title="Select PDFs", filetypes=[("PDF Files", "*.pdf")])
        root.destroy()
    except Exception as e:
        append_output(f"File dialog failed: {e}")
        return

    if not paths:
        append_output("No files selected.")
        return

    _loaded_pdf_paths = list(paths)
    append_output(f"Selected {len(paths)} file(s). Extracting text (fast)...")
    texts = []
    for p in _loaded_pdf_paths:
        append_output(f"  • Reading: {p}")
        try:
            txt = extract_text_from_pdf(p)
            texts.append(txt)
        except Exception as e:
            append_output(f"Failed to read {p}: {e}")

    if not texts:
        append_output("No text extracted from PDFs.")
        return

    combined = "\n\n".join(texts)
    append_output("Building retriever (this may take a few seconds)...")
    try:
        _retriever = build_retriever_from_text(combined)
        append_output("Retriever ready. You can now generate notes, quizzes, or ask questions.")
    except Exception as e:
        append_output(f"Failed to build retriever: {e}")
        _retriever = None

@threaded
def generate_notes_action():
    if _retriever is None:
        append_output("Upload PDF(s) first.")
        return
    append_output("Retrieving top chunks for notes...")
    texts = get_top_contexts_for_query("important topics")
    if not texts:
        append_output("No relevant chunks found.")
        return
    context = "\n\n".join(texts[:TOP_K])
    append_output("Generating short mixed-detail notes...")
    out = generate_from_context(SHORT_NOTES_PROMPT, context)
    append_output("\n===== SHORT NOTES =====")
    append_output(out)

@threaded
def generate_quiz_action(num_questions, qtype):
    """
    For MCQ: generate, validate, and potentially retry once with a stronger no-T/F instruction.
    For Descriptive: generate normally.
    """
    if _retriever is None:
        append_output("Upload PDF(s) first.")
        return

    append_output(f"Retrieving context for quiz (type={qtype})...")
    texts = get_top_contexts_for_query("key concepts and formulas")
    if not texts:
        append_output("No relevant chunks found for quiz.")
        return
    context = "\n\n".join(texts[:TOP_K])

    append_output(f"Generating {num_questions} {qtype} questions with answers...")
    if qtype.lower().startswith("mcq"):
        # first attempt
        out = generate_from_context(MCQ_QUIZ_PROMPT, context, num_questions=str(num_questions))
        analysis = analyze_mcq_output(out)
        # determine if too many TF questions or missing options
        tf_ratio = (analysis["tf_count"] / analysis["num_questions"]) if analysis["num_questions"] > 0 else 0
        missing_options = analysis["questions_with_all_options"] < analysis["num_questions"]
        if tf_ratio > 0.20 or missing_options or analysis["problems"]:
            # retry once with a stricter instruction
            append_output("[Validator] MCQ output did not meet quality checks. Retrying once with stricter instructions...")
            stricter_prompt = ChatPromptTemplate.from_template(MCQ_QUIZ_PROMPT.template + """

ADDITIONAL INSTRUCTIONS (for retry):
- Absolutely NO True/False questions. Replace any T/F idea with a 4-option MCQ.
- Ensure every question has A) B) C) D) and one correct Answer: <A/B/C/D>.
- If you previously produced T/F style or fewer options, regenerate full questions with 4 distinct options each.
""")
            out_retry = generate_from_context(stricter_prompt, context, num_questions=str(num_questions))
            analysis_retry = analyze_mcq_output(out_retry)
            # decide which one to keep: prefer retry if it's valid
            if analysis_retry["num_questions"] >= num_questions and analysis_retry["questions_with_all_options"] == analysis_retry["num_questions"]:
                out = out_retry
                analysis = analysis_retry
                append_output("[Validator] Retry succeeded.")
            else:
                append_output("[Validator] Retry did not fully fix all issues; keeping the best output and marking problems below.")
                # keep original out (or choose out_retry — here we append both summaries)
                out = out + "\n\n[Validator] Note: problems detected and retry attempted."

        # Append full quiz then extract & append answer key as separate section
        append_output("\n===== QUIZ (Questions + Answers) =====")
        append_output(out)
        answers = extract_answer_key(out)
        if answers:
            append_output("\n=== ANSWER KEY ===")
            for i, a in enumerate(answers, start=1):
                append_output(f"{i}) {a}")
        else:
            append_output("\n=== ANSWER KEY ===\n(Answer extraction failed — no clear 'Answer:' lines found.)")

    else:
        # Descriptive
        out = generate_from_context(DESC_QUIZ_PROMPT, context, num_questions=str(num_questions))
        append_output("\n===== DESCRIPTIVE QUIZ (Questions + Answers) =====")
        append_output(out)

@threaded
def answer_question_action(question):
    if _retriever is None:
        append_output("Upload PDF(s) first.")
        return
    append_output(f"Retrieving context for question: {question}")
    texts = get_top_contexts_for_query(question)
    if not texts:
        append_output("No relevant context found.")
        return
    context = "\n\n".join(texts[:TOP_K])
    append_output("Generating answer...")
    out = generate_from_context(QUESTION_PROMPT, context, question=question)
    append_output("\n===== ANSWER =====")
    append_output(out)

# ---------------- Pygame init (windowed) ----------------
pygame.init()
if FS_FULLSCREEN:
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN | pygame.HWSURFACE | pygame.DOUBLEBUF)
else:
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H), pygame.HWSURFACE | pygame.DOUBLEBUF)

SCREEN_W, SCREEN_H = screen.get_size()
pygame.display.set_caption("Study Assistant")
font = pygame.font.SysFont("Verdana", 20)
header_font = pygame.font.SysFont("Verdana", 28)
line_height = font.get_linesize()
TEXT_AREA_W = SCREEN_W - 360
TEXT_AREA_H = SCREEN_H - 140

# button geometry
btn_x = 20
btn_y = 80
btn_w = 300
btn_h = 48
btn_gap = 14

# rects
load_rect = pygame.Rect(btn_x, btn_y, btn_w, btn_h)
notes_rect = pygame.Rect(btn_x, btn_y + (btn_h + btn_gap), btn_w, btn_h)
quiz_rect = pygame.Rect(btn_x, btn_y + 2*(btn_h + btn_gap), btn_w, btn_h)
answer_rect = pygame.Rect(btn_x, btn_y + 3*(btn_h + btn_gap), btn_w, btn_h)
clear_rect = pygame.Rect(btn_x, btn_y + 4*(btn_h + btn_gap), btn_w, btn_h)
save_rect = pygame.Rect(btn_x, btn_y + 5*(btn_h + btn_gap), btn_w, btn_h)
toggle_rect = pygame.Rect(btn_x, btn_y + 6*(btn_h + btn_gap) + 10, 140, 36)
dec_rect = pygame.Rect(btn_x + 150, btn_y + 6*(btn_h + btn_gap) + 10, 40, 36)
num_rect = pygame.Rect(btn_x + 200, btn_y + 6*(btn_h + btn_gap) + 10, 60, 36)
inc_rect = pygame.Rect(btn_x + 270, btn_y + 6*(btn_h + btn_gap) + 10, 40, 36)

# ---------------- Cache rebuild/render ----------------
def rebuild_text_cache():
    """Build wrapped lines and render them into _text_cache_surface."""
    global _text_cache_surface, _text_cache_height, _text_cache_needs_update, _rendered_wrapped_lines
    wrap_width_px = TEXT_AREA_W - 28
    wrapped_lines = []
    for line in _output_lines:
        wrapped = wrap_line_to_width(font, line, wrap_width_px)
        wrapped_lines.extend(wrapped)
    _rendered_wrapped_lines = wrapped_lines

    _text_cache_height = max(1, len(_rendered_wrapped_lines)) * line_height
    # avoid creating zero-size surface
    if _text_cache_height <= 0:
        _text_cache_height = line_height
    _text_cache_surface = pygame.Surface((TEXT_AREA_W, _text_cache_height), pygame.SRCALPHA)
    _text_cache_surface.fill((0,0,0,0))
    y = 0
    for l in _rendered_wrapped_lines:
        surf = font.render(l, True, TEXT_COLOR)
        _text_cache_surface.blit(surf, (8, y))
        y += line_height

    # mark cache built
    globals()['_text_cache_needs_update'] = False

def render_text_area():
    if globals().get('_text_cache_needs_update', True):
        try:
            rebuild_text_cache()
        except Exception as e:
            append_output(f"Cache rebuild failed: {e}")
            return

    # panel
    pygame.draw.rect(screen, PANEL, (340, 60, TEXT_AREA_W, TEXT_AREA_H), border_radius=8)
    screen.blit(font.render("Output (mouse wheel to scroll):", True, TEXT_COLOR), (350, 68))

    cache_surf = globals().get('_text_cache_surface', None)
    if cache_surf is None:
        return

    visible_px = TEXT_AREA_H
    total_px = globals().get('_text_cache_height', 0)
    max_scroll_px = max(0, total_px - visible_px)
    scroll_px = min(max_scroll_px, _scroll_offset * line_height)
    src_rect = pygame.Rect(0, max(0, total_px - visible_px - scroll_px), TEXT_AREA_W, visible_px)
    screen.blit(cache_surf, (350, 96), area=src_rect)

# ---------------- draw helpers ----------------
def draw_button(surface, rect, text, color):
    pygame.draw.rect(surface, color, rect, border_radius=8)
    txt = font.render(text, True, (0, 0, 0))
    surface.blit(txt, (rect.x + 12, rect.y + rect.height//2 - txt.get_height()//2))

def save_output_to_file():
    try:
        root = Tk()
        root.withdraw()
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text Files", "*.txt")])
        root.destroy()
    except Exception as e:
        append_output(f"Save dialog failed: {e}")
        return

    if not path:
        append_output("Save cancelled.")
        return
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(_output_lines))
        append_output(f"Saved output to {path}")
    except Exception as e:
        append_output(f"Failed to save: {e}")

# ---------------- Main loop ----------------
clock = pygame.time.Clock()
running = True
while running:
    screen.fill(BG)

    hdr = header_font.render("Study Assistant — Windowed (Fast PDF)", True, TEXT_COLOR)
    screen.blit(hdr, (20, 18))

    draw_button(screen, load_rect, "Load PDFs", BUTTON1)
    draw_button(screen, notes_rect, "Generate Notes (mixed)", BUTTON2)
    draw_button(screen, quiz_rect, f"Generate Quiz ({quiz_type})", BUTTON1)
    draw_button(screen, answer_rect, "Answer Question", BUTTON2)
    draw_button(screen, clear_rect, "Clear Output", BUTTON1)
    draw_button(screen, save_rect, "Save Output", BUTTON2)

    # quiz controls visuals
    pygame.draw.rect(screen, (240,240,240), toggle_rect, border_radius=6)
    screen.blit(font.render(quiz_type, True, (0,0,0)), (toggle_rect.x + 8, toggle_rect.y + 8))
    pygame.draw.rect(screen, (200,200,200), dec_rect, border_radius=6)
    pygame.draw.rect(screen, (200,200,200), inc_rect, border_radius=6)
    pygame.draw.rect(screen, (240,240,240), num_rect, border_radius=6)
    screen.blit(font.render("-", True, (0,0,0)), (dec_rect.x + 12, dec_rect.y + 6))
    screen.blit(font.render("+", True, (0,0,0)), (inc_rect.x + 12, inc_rect.y + 6))
    screen.blit(font.render(str(quiz_count), True, (0,0,0)), (num_rect.x + 14, num_rect.y + 6))
    screen.blit(font.render("Q count", True, TEXT_COLOR), (btn_x, num_rect.y - 20))

    # question input
    screen.blit(font.render("Type question and press Enter to ask:", True, TEXT_COLOR), (20, num_rect.y + 54))
    pygame.draw.rect(screen, (12,12,12), (20, num_rect.y + 80, btn_w, 32), border_radius=6)
    q_preview = question_input[-40:] if question_input else ""
    screen.blit(font.render(q_preview, True, TEXT_COLOR), (24, num_rect.y + 86))

    render_text_area()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN:
            mx, my = pygame.mouse.get_pos()
            if load_rect.collidepoint(mx, my):
                load_pdfs_action()
            elif notes_rect.collidepoint(mx, my):
                generate_notes_action()
            elif quiz_rect.collidepoint(mx, my):
                generate_quiz_action(quiz_count, quiz_type)
            elif answer_rect.collidepoint(mx, my):
                if question_input.strip():
                    answer_question_action(question_input.strip())
                    question_input = ""
            elif clear_rect.collidepoint(mx, my):
                _output_lines = []
                globals()['_text_cache_needs_update'] = True
            elif save_rect.collidepoint(mx, my):
                threading.Thread(target=save_output_to_file, daemon=True).start()
            elif toggle_rect.collidepoint(mx, my):
                quiz_type = "Descriptive" if quiz_type == "MCQ" else "MCQ"
            elif dec_rect.collidepoint(mx, my):
                if quiz_count > 1:
                    quiz_count -= 1
            elif inc_rect.collidepoint(mx, my):
                quiz_count += 1

            # scrolling support (mouse wheel)
            if event.button == 4:
                _scroll_offset = max(0, _scroll_offset - 3)
            elif event.button == 5:
                _scroll_offset = min(max(0, len(_output_lines) - visible_lines()), _scroll_offset + 3)

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_BACKSPACE:
                question_input = question_input[:-1]
            elif event.key == pygame.K_RETURN:
                if question_input.strip():
                    answer_question_action(question_input.strip())
                    question_input = ""
            elif event.key == pygame.K_UP:
                quiz_count += 1
            elif event.key == pygame.K_DOWN:
                if quiz_count > 1:
                    quiz_count -= 1
            elif event.key == pygame.K_TAB:
                quiz_type = "Descriptive" if quiz_type == "MCQ" else "MCQ"
            else:
                if event.unicode and ord(event.unicode) >= 32:
                    question_input += event.unicode

    pygame.display.flip()
    clock.tick(20)

pygame.quit()
sys.exit()
