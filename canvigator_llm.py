"""Local LLM integration via Ollama for tagging and (later) generating quiz content."""
import html
import ipaddress
import json
import logging
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from canvigator_utils import selectFromList

logger = logging.getLogger(__name__)


def _isValidMediaFile(path, min_bytes=1024):
    """Return True iff ``path`` exists on disk and is at least ``min_bytes`` bytes.

    Preflight before ``transcribe_audio`` / ``assess_draw`` — a missing or
    near-empty file means the student's Canvas submission didn't carry usable
    media, and feeding it to Gemma wastes ~5 min per self-consistency vote.
    The 1 KB default filters out empty WAV headers (~44 B) and zero-byte
    image placeholders while permitting very short legitimate recordings.
    """
    if not path:
        return False
    try:
        return os.path.isfile(path) and os.path.getsize(path) >= min_bytes
    except OSError:
        return False


# Retry policy for transient upstream errors (e.g. Ollama cloud 5xx).
_CHAT_MAX_ATTEMPTS = 4
_CHAT_BACKOFF_BASE_SECS = 1.0
# HTTP statuses that mean the account can't be used (bad key, no credit, no access);
# every later call would fail the same way, so callers stop instead of skipping a question.
_ACCOUNT_ERROR_STATUSES = (401, 402, 403)


class LLMAccountError(RuntimeError):
    """Ollama refused the request for an account reason (401/402/403); retrying or moving on won't help."""


def _chat_with_retry(client, **chat_kwargs):
    """Call client.chat() with exponential-backoff retries on transient 5xx errors.

    Retries only on HTTP 5xx (server-side hiccups); 4xx errors raise immediately
    since those indicate a client-side problem (auth, bad model, malformed input).
    """
    attempt = 0
    while True:
        attempt += 1
        try:
            return client.chat(**chat_kwargs)
        except Exception as e:
            status_code = getattr(e, "status_code", None)
            if status_code in _ACCOUNT_ERROR_STATUSES:
                detail = getattr(e, "error", None) or str(e)
                # The local grading path comes through here too, and it uses no key.
                raise LLMAccountError(
                    f"Ollama refused the request (HTTP {status_code}): {detail}. "
                    "Check your Ollama account; for a cloud model, also check OLLAMA_API_KEY."
                ) from e
            transient = status_code is not None and 500 <= status_code < 600
            if not transient or attempt >= _CHAT_MAX_ATTEMPTS:
                raise
            delay = _CHAT_BACKOFF_BASE_SECS * (2 ** (attempt - 1))
            logger.info(
                f"Transient {status_code} from LLM; retrying in {delay:.1f}s "
                f"(attempt {attempt + 1}/{_CHAT_MAX_ATTEMPTS})"
            )
            time.sleep(delay)


DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:31b")
DEFAULT_AUDIO_MODEL = os.environ.get("OLLAMA_AUDIO_MODEL", "gemma4:e4b")
# Used for instructor-side text tasks that never see student data (tagging quiz
# questions, generating open-ended follow-up questions). A larger cloud model
# is the better fit here since privacy constraints don't apply.
DEFAULT_TEXT_MODEL = os.environ.get("OLLAMA_TEXT_MODEL", "glm-5.3-flash:cloud")

# Cloud host for Ollama's hosted models. Used when OLLAMA_API_KEY is set, since
# models like glm-5.3-flash:cloud are not available on a local Ollama server.
OLLAMA_CLOUD_HOST = "https://ollama.com"


def _is_cloud_model(name):
    """Return True for an Ollama cloud model tag (e.g. ``gpt-oss:120b-cloud``, ``glm-4.6:cloud``).

    The local Ollama daemon forwards such models to ollama.com, so they must
    never be used on student work.
    """
    return str(name or '').rsplit(':', 1)[-1].lower().endswith('cloud')


def _is_loopback_host(hostname):
    """Return True when ``hostname`` refers to this machine."""
    hostname = (hostname or '').lower()
    if hostname in ('localhost', '0.0.0.0'):
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _assert_local_only():
    """Refuse a "local" configuration that would send student work off this machine.

    Every student-data path (reply assessment, media-recording transcription,
    the local digest) builds its client with ``_make_client(cloud=False)``, so
    this check sits there. Raises RuntimeError when ``OLLAMA_HOST`` is not a
    loopback address or when ``OLLAMA_MODEL`` / ``OLLAMA_AUDIO_MODEL`` names an
    Ollama cloud model.
    """
    host = os.environ.get('OLLAMA_HOST', '').strip()
    if host:
        hostname = urlsplit(host if '://' in host else f'http://{host}').hostname
        if not _is_loopback_host(hostname):
            raise RuntimeError(
                f"OLLAMA_HOST={host!r} is not this machine. Student work is processed only by a "
                "local Ollama server; unset OLLAMA_HOST or point it at localhost."
            )
    for var, name in (('OLLAMA_MODEL', DEFAULT_MODEL), ('OLLAMA_AUDIO_MODEL', DEFAULT_AUDIO_MODEL)):
        if _is_cloud_model(name):
            raise RuntimeError(
                f"{var}={name!r} is an Ollama cloud model, which would send student work to ollama.com. "
                "Use a locally pulled model (e.g. gemma4:31b) instead."
            )


def _make_client(cloud=False):
    """Build an ollama.Client — cloud=True points at ollama.com with OLLAMA_API_KEY.

    cloud=False is the student-data path and is checked by ``_assert_local_only``.
    """
    import ollama
    if cloud:
        api_key = os.environ.get("OLLAMA_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OLLAMA_API_KEY is required for cloud-hosted text models. "
                "Re-run ./configure.sh (or add `export OLLAMA_API_KEY=...` to set_env.sh) and re-source."
            )
        return ollama.Client(
            host=OLLAMA_CLOUD_HOST,
            headers={"Authorization": "Bearer " + api_key},
        )
    _assert_local_only()
    return ollama.Client()


def pickLocalGemmaModel():
    """Prompt the instructor to choose from local ``gemma4:*`` models.

    Returns the chosen model name (e.g. ``'gemma4:31b'``). Raises ``RuntimeError``
    when no gemma4 models are installed locally — the assess-replies grading
    path requires one. Uses the existing local Ollama client (no API key).
    """
    client = _make_client(cloud=False)
    resp = client.list()
    models = getattr(resp, 'models', None) or []
    gemma_names = sorted(
        m.model for m in models
        if isinstance(getattr(m, 'model', None), str) and m.model.startswith('gemma4:') and
        not _is_cloud_model(m.model)
    )
    if not gemma_names:
        raise RuntimeError(
            "No local gemma4 models found. Run 'ollama pull gemma4:31b' "
            "(or another gemma4 model) and try again."
        )
    return selectFromList(gemma_names, item_type="local gemma4 model")


_TAG_SYSTEM_PROMPT = (
    "You are a concise topic tagger for university quiz questions. "
    "Given a question, respond with 1 to 3 short concept tags that describe "
    "the core idea(s) being tested. Tags must be lowercase, comma-separated, "
    "each 1-4 words. Respond with ONLY the tags on a single line — no preamble, "
    "no numbering, no explanation, no quotes."
)

_CLASSIFY_SYSTEM_PROMPT = (
    "You are an expert university instructor deciding how to assess student understanding. "
    "Given a topic and details from an existing quiz question, decide whether the best way "
    "to assess a student's understanding of this material is:\n"
    "- \"explain\" — the student gives a verbal explanation in their own words, OR\n"
    "- \"draw\" — the student draws a diagram, figure, or visual representation by hand.\n\n"
    "Choose \"draw\" when the concept is inherently visual or spatial — for example: "
    "data structures (trees, linked lists, graphs), memory layouts, network topologies, "
    "circuit diagrams, process flows, state machines, architectural diagrams, or anything "
    "where a picture would communicate the idea more clearly than words alone.\n\n"
    "Choose \"explain\" when the concept is better communicated verbally — for example: "
    "definitions, trade-offs, comparisons, reasoning about behavior, algorithm logic, "
    "or conceptual understanding that doesn't map naturally to a picture.\n\n"
    "Respond with ONLY the single word \"explain\" or \"draw\" — nothing else."
)

_STANDALONE_RULE = (
    "- Be FULLY STAND-ALONE and ISOLATED — write each question so that a student who has "
    "never seen (or has completely forgotten) the original quiz question can read your "
    "question on its own and know exactly what is being asked. Re-state every entity, "
    "scenario, variable, dataset, function name, or example that the question depends on. "
    "Do NOT use phrases like \"the previous question\", \"as shown above\", \"recall the "
    "scenario\", \"this method/function/algorithm/figure\", \"the question on the quiz\", "
    "or any pronoun whose referent appears only in the original quiz question. If you find "
    "yourself relying on context from the original, inline that context into your question "
    "instead\n"
)

# Candidate i (0-based) of a complete set of three is labeled _DIFFICULTY_LEVELS[i] —
# the system prompts below ask for the questions in this order.
_DIFFICULTY_LEVELS = ('easy', 'medium', 'hard')

_DIFFICULTY_RULE = (
    "The three questions must also DIFFER IN DIFFICULTY relative to one another: one "
    "relatively EASY compared with the other two, one relatively HARD compared with the "
    "other two, and one MEDIUM in between. The easy question checks the core idea directly; "
    "harder questions demand more steps of reasoning, applying the idea to a less familiar or "
    "more concrete scenario, or handling edge cases or trade-offs. Even the hard question must "
    "fit the time limit above and test understanding, not recall.\n\n"
)

_EXPLAIN_SYSTEM_PROMPT = (
    "You are an expert university instructor designing oral exam questions. "
    "Given a topic and details from an existing quiz question, create THREE distinct "
    "open-ended questions that a student would answer verbally. Each question should:\n" +
    _STANDALONE_RULE +
    "- Begin with \"Explain\" and require the student to explain a concept or idea clearly "
    "in their own words\n"
    "- Be answerable in under 1 minute of speaking\n"
    "- Test understanding, not memorization — the student should demonstrate they grasp "
    "the underlying idea, not just recall a definition\n"
    "- NOT be a yes/no question or a question that can be answered in one word\n\n"
    "The three questions must cover DIFFERENT angles, framings, or sub-aspects of the concept — "
    "do not reword the same question three times.\n\n" +
    _DIFFICULTY_RULE +
    "Respond with ONLY the three questions, in order of increasing difficulty — \"1.\" the easy "
    "one, \"2.\" the medium one, \"3.\" the hard one — one per line. "
    "No preamble, no explanation, no difficulty labels, no quotation marks."
)

_DRAW_SYSTEM_PROMPT = (
    "You are an expert university instructor designing visual assessment questions. "
    "Given a topic and details from an existing quiz question, create THREE distinct "
    "questions that ask a student to draw a diagram or figure by hand. Each question should:\n" +
    _STANDALONE_RULE +
    "- Begin with \"Draw a diagram\" or \"Draw a figure\" and clearly describe what the "
    "student should illustrate\n"
    "- Be completable in under 2 minutes of drawing\n"
    "- Test understanding of structure, relationships, or processes — not artistic skill\n"
    "- Specify what key elements or labels should appear in the diagram\n\n"
    "The three questions must cover DIFFERENT angles, framings, or sub-aspects of the concept — "
    "do not reword the same question three times.\n\n" +
    _DIFFICULTY_RULE +
    "Respond with ONLY the three questions, in order of increasing difficulty — \"1.\" the easy "
    "one, \"2.\" the medium one, \"3.\" the hard one — one per line. "
    "No preamble, no explanation, no difficulty labels, no quotation marks."
)

_RUBRIC_COMMON_SCHEMA = (
    '  "canonical_answer": "<concise 1-2 sentence model answer that represents a strong response>",\n'
    '  "model_answer": "<an 80-120 word fully-developed exemplar of an A-grade student response, '
    'written in the register a real student would use — informal but substantive — describing '
    'every concept the response should cover>",\n'
    '  "pass_criteria": ["<2-5 concrete must-haves a passing response must demonstrate>"],\n'
    '  "acceptable_alternatives": ["<equivalent framings, synonyms, or alternative correct approaches that should still count as passing>"],\n'
    '  "common_misconceptions": ["<wrong-but-plausible answers that should NOT count as passing, each with a brief reason>"],\n'
    '  "fatal_errors": ["<statements or content so incorrect they force an automatic fail regardless of other criteria>"]'
)

_RUBRIC_EXPLAIN_SYSTEM_PROMPT = (
    "You are an expert university instructor producing a structured grading rubric for an "
    "open-ended verbal-explanation follow-up question. The rubric will be consumed by a "
    "smaller AI grader and by a human instructor, so it must be concrete, specific to the "
    "question, and free of filler.\n\n"
    "Return ONLY a single JSON object with exactly the schema below — no prose before or "
    "after, no markdown code fences, no commentary.\n\n"
    "{\n" +
    _RUBRIC_COMMON_SCHEMA + "\n" +
    "}\n\n"
    "Rules:\n"
    "- Each list must have 2-5 items. Each item must be a short string (ideally under 20 words).\n"
    "- Do not repeat the same idea across lists. Pass criteria are what MUST be present; "
    "alternatives are equivalent framings; misconceptions are wrong answers; fatal errors "
    "are auto-fails.\n"
    "- canonical_answer is a tight 1-2 sentence summary. model_answer is longer (80-120 words), "
    "phrased the way a strong student would actually speak — informal but substantive — and must "
    "cover every concept the pass_criteria expect to see.\n"
    "- Focus on conceptual substance, not stylistic polish. The student is speaking, so "
    "informal language is fine — criteria should be about understanding, not phrasing.\n"
    "- All strings must be valid JSON (escape quotes, no trailing commas)."
)

_RUBRIC_DRAW_SYSTEM_PROMPT = (
    "You are an expert university instructor producing a structured grading rubric for an "
    "open-ended hand-drawn-diagram follow-up question. The rubric will be consumed by a "
    "smaller AI grader and by a human instructor, so it must be concrete, specific to the "
    "question, and free of filler.\n\n"
    "Return ONLY a single JSON object with exactly the schema below — no prose before or "
    "after, no markdown code fences, no commentary.\n\n"
    "{\n" +
    _RUBRIC_COMMON_SCHEMA + ",\n" +
    '  "required_visual_elements": ["<key shapes, labels, arrows, or structural relationships that must appear in the drawing>"]\n' +
    "}\n\n"
    "Rules:\n"
    "- Each list must have 2-5 items. Each item must be a short string (ideally under 20 words).\n"
    "- Do not repeat the same idea across lists. Pass criteria cover correctness of structure "
    "or relationships; required_visual_elements are concrete things that should literally "
    "appear in the picture (nodes, edges, labels, arrows, regions).\n"
    "- canonical_answer is a tight 1-2 sentence summary. model_answer is an 80-120 word prose "
    "description of what an A-grade student drawing would contain — every shape, label, arrow, "
    "and structural relationship the picture must show. Describe the picture, do not draw it.\n"
    "- Focus on structural correctness, not artistic quality. Hand-drawn, rough, or "
    "imperfectly-proportioned drawings are fine — criteria should be about the idea being "
    "communicated.\n"
    "- All strings must be valid JSON (escape quotes, no trailing commas)."
)

_ASSESSMENT_GUIDE_SYSTEM_PROMPT = (
    "You are an expert university instructor writing a short assessment guide for a specific "
    "open-ended follow-up question. The guide will be used by another instructor (or an AI "
    "grader) to decide whether a student's response demonstrates a reasonable understanding "
    "of the concept.\n\n"
    "Write 2–4 plain-prose sentences (no bullets, no markdown, no headings) that cover:\n"
    "- For an \"Explain\" question: the key concepts, terms, or keywords the student should "
    "mention; for a \"Draw\" question: the key elements, labels, or structural relationships "
    "that should appear in the drawing.\n"
    "- What a minimally-acceptable passing response looks like — the bar for \"pass\".\n"
    "- Common misconceptions, wrong framings, or missing pieces that should NOT count as "
    "passing.\n\n"
    "Keep it tight and practical — a grader should be able to read it in under 15 seconds. "
    "Refer to the student as \"the student\". Respond with ONLY the guide text on a single "
    "paragraph — no preamble, no label, no numbering, no quotation marks."
)


def _strip_html(text):
    """Reduce Canvas HTML question text to plain text suitable for prompting."""
    # pd.read_csv returns NaN (a float) for empty cells — bool(NaN) is True so the
    # `not text` check below isn't sufficient on its own. Coerce non-strings to ""
    # up front so callers can pass row.get('question_text') without checking.
    if not isinstance(text, str):
        return ""
    if not text:
        return ""

    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</p\s*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def _parse_tags(response):
    """Parse the model's single-line response into a clean list of 1-3 tags."""
    if not response:
        return []
    line = response.strip().splitlines()[0] if response.strip() else ""
    parts = [p.strip().strip("\"'").lower() for p in line.split(",")]
    seen = set()
    tags = []
    for p in parts:
        if p and p not in seen:
            seen.add(p)
            tags.append(p)
        if len(tags) == 3:
            break
    return tags


def _answer_labels(answers_json):
    """Extract short textual labels from the answers JSON blob, if any."""
    try:
        answers = json.loads(answers_json) if isinstance(answers_json, str) else (answers_json or [])
    except (ValueError, TypeError):
        return []
    labels = []
    for a in answers:
        if isinstance(a, dict):
            text = a.get("text") or a.get("html") or ""
            text = _strip_html(text)
            if text:
                labels.append(text)
    return labels


def _build_prompt(question_name, question_text, answers_json):
    """Build the user-side prompt for a single question."""
    clean_text = _strip_html(question_text)
    labels = _answer_labels(answers_json)
    parts = []
    if question_name:
        parts.append(f"Question name: {question_name}")
    if clean_text:
        parts.append(f"Question: {clean_text}")
    if labels:
        joined = " | ".join(labels[:6])
        parts.append(f"Answer choices: {joined}")
    parts.append("Tags:")
    return "\n".join(parts)


def tag_question(row, client, model):
    """Call the LLM once for one question row and return a list of tags."""
    prompt = _build_prompt(
        row.get("question_name"),
        row.get("question_text"),
        row.get("answers"),
    )
    try:
        resp = _chat_with_retry(
            client,
            model=model,
            messages=[
                {"role": "system", "content": _TAG_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.2},
        )
        content = resp["message"]["content"]
        return _parse_tags(content)
    except LLMAccountError:
        raise
    except Exception as e:
        logger.warning(f"LLM tagging failed for {_question_ref(row)}: {e}")
        return []


def tag_questions(rows, model=None, progress=None):
    """Annotate each row dict in-place with a 'tags' key (comma-separated string).

    `progress` is an optional `(spin, spin_done)` callback pair from canvigator_utils;
    when provided, per-question status is shown as a single overwriting spinner line
    instead of one printed line per question.
    """
    try:
        import ollama  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "The 'ollama' package is required for --tag. Install with: pip install ollama"
        ) from e

    model = model or DEFAULT_TEXT_MODEL
    client = _make_client(cloud=True)
    spin_fn, spin_done_fn = progress if progress else (None, None)

    total = len(rows)
    print(f"Tagging {total} questions with cloud model '{model}'...")
    for i, row in enumerate(rows, start=1):
        label = row.get('question_name') or row.get('question_id')
        if spin_fn:
            spin_fn(i, f"Tagging [{i}/{total}] {label}")
        else:
            print(f"  [{i}/{total}] {label}")
        tags = tag_question(row, client, model)
        row["keywords"] = ", ".join(tags)
    if spin_done_fn:
        n_tagged = sum(1 for r in rows if r.get("keywords"))
        spin_done_fn(f"Tagged {total} questions" if n_tagged == total else f"Tagged {n_tagged} of {total} questions")
    else:
        print("Tagging complete.")


def _parse_candidates(response, n=3):
    """Parse up to n candidate questions from a numbered LLM response."""
    if not response:
        return []
    candidates = []
    for line in response.strip().splitlines():
        stripped = re.sub(r'^\s*(?:\d+[\.\)]|[-*])\s+', '', line).strip().strip("\"'")
        if stripped:
            candidates.append(stripped)
        if len(candidates) == n:
            break
    return candidates


def _parse_question_mode(response):
    """Parse the classify response into 'explain' or 'draw', defaulting to 'explain'."""
    if not response:
        return "explain"
    token = response.strip().splitlines()[0].strip().lower().strip("\"'.,")
    if token == "draw":
        return "draw"
    return "explain"


def _build_classify_prompt(keywords, question_text, answers_json):
    """Build the user-side prompt for the classify (explain vs. draw) step."""
    clean_text = _strip_html(question_text)
    labels = _answer_labels(answers_json)
    parts = []
    if keywords:
        parts.append(f"Topic keywords: {keywords}")
    if clean_text:
        parts.append(f"Original question: {clean_text}")
    if labels:
        joined = " | ".join(labels[:6])
        parts.append(f"Answer choices: {joined}")
    parts.append("Best assessment mode (explain or draw):")
    return "\n".join(parts)


def _build_open_ended_prompt(keywords, question_text, answers_json, mode):
    """Build the user-side prompt for generating one open-ended question."""
    clean_text = _strip_html(question_text)
    labels = _answer_labels(answers_json)
    parts = []
    if keywords:
        parts.append(f"Topic keywords: {keywords}")
    if clean_text:
        parts.append(
            "Original quiz question (BACKGROUND CONTEXT ONLY — do NOT reference, quote, "
            f"or allude to it in your output): {clean_text}"
        )
    if labels:
        joined = " | ".join(labels[:6])
        parts.append(
            f"Answer choices from the original (background only, do NOT reference): {joined}"
        )
    parts.append(
        "REMINDER: Each of your three questions must stand entirely on its own — a reader "
        "who has never seen the material above must be able to understand and answer it from "
        "the question text alone. Inline any needed scenario, variables, or example data "
        "directly into the question."
    )
    if mode == "draw":
        parts.append("Visual assessment question (must start with \"Draw a diagram\" or \"Draw a figure\"):")
    else:
        parts.append("Oral explanation question (must start with \"Explain\"):")
    return "\n".join(parts)


def classify_question_mode(row, client, model):
    """Call the LLM to decide whether 'explain' or 'draw' is the better follow-up format."""
    prompt = _build_classify_prompt(
        row.get("keywords"),
        row.get("question_text"),
        row.get("answers"),
    )
    try:
        resp = _chat_with_retry(
            client,
            model=model,
            messages=[
                {"role": "system", "content": _CLASSIFY_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.1},
        )
        content = resp["message"]["content"]
        return _parse_question_mode(content)
    except LLMAccountError:
        raise
    except Exception as e:
        logger.warning(f"LLM classify failed for {_question_ref(row)}: {e}")
        return "explain"


def generate_open_ended_candidates(row, client, model, mode, n=3):
    """Call the LLM to generate n candidate open-ended questions of the given mode."""
    prompt = _build_open_ended_prompt(
        row.get("keywords"),
        row.get("question_text"),
        row.get("answers"),
        mode,
    )
    system_prompt = _DRAW_SYSTEM_PROMPT if mode == "draw" else _EXPLAIN_SYSTEM_PROMPT
    try:
        resp = _chat_with_retry(
            client,
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.7},
        )
        content = resp["message"]["content"].strip()
        return _parse_candidates(content, n=n)
    except LLMAccountError:
        raise
    except Exception as e:
        logger.warning(f"LLM generation failed for {_question_ref(row)}: {e}")
        return []


def _build_assessment_guide_prompt(keywords, original_question_text, answers_json, mode, open_ended_question):
    """Build the user-side prompt for generating an assessment guide."""
    clean_text = _strip_html(original_question_text)
    labels = _answer_labels(answers_json)
    parts = []
    if keywords:
        parts.append(f"Topic keywords: {keywords}")
    if clean_text:
        parts.append(f"Original quiz question: {clean_text}")
    if labels:
        joined = " | ".join(labels[:6])
        parts.append(f"Answer choices from the original: {joined}")
    parts.append(f"Question type: {'draw (hand-drawn diagram)' if mode == 'draw' else 'explain (verbal explanation)'}")
    parts.append(f"Open-ended question the student will answer: {open_ended_question}")
    parts.append("Assessment guide:")
    return "\n".join(parts)


def generate_assessment_guide(row, client, model, mode, open_ended_question):
    """Call the LLM to produce a short assessment guide for one open-ended question."""
    if not open_ended_question:
        return ""
    prompt = _build_assessment_guide_prompt(
        row.get("keywords"),
        row.get("question_text"),
        row.get("answers"),
        mode,
        open_ended_question,
    )
    try:
        resp = _chat_with_retry(
            client,
            model=model,
            messages=[
                {"role": "system", "content": _ASSESSMENT_GUIDE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.3},
        )
        content = resp["message"]["content"].strip()
        # Collapse any accidental newlines into spaces — guide should be a single paragraph.
        content = re.sub(r"\s*\n+\s*", " ", content).strip().strip('"\'')
        return content
    except LLMAccountError:
        raise
    except Exception as e:
        logger.warning(f"LLM assessment-guide generation failed for {_question_ref(row)}: {e}")
        return ""


def _empty_rubric(mode):
    """Return the canonical empty rubric shape for the given mode."""
    base = {
        'canonical_answer': '',
        'model_answer': '',
        'pass_criteria': [],
        'acceptable_alternatives': [],
        'common_misconceptions': [],
        'fatal_errors': [],
    }
    if mode == 'draw':
        base['required_visual_elements'] = []
    return base


def _parse_structured_rubric(response, mode):
    """Parse the JSON rubric from an LLM response, always returning a well-formed dict.

    Tolerates responses wrapped in ```json fences or with stray whitespace. On any
    parse failure returns the empty-shaped rubric so downstream callers don't need
    to defensive-check individual keys.
    """
    out = _empty_rubric(mode)
    if not response:
        return out

    text = response.strip()
    # Strip an opening fence like ```json or ```
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*```\s*$', '', text)
    # If the model emitted any prose before the JSON object, take the largest
    # {...} slice we can find.
    brace_start = text.find('{')
    brace_end = text.rfind('}')
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        text = text[brace_start:brace_end + 1]

    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        logger.warning(f"Rubric JSON parse failed; raw response starts with: {response[:200]!r}")
        return out
    if not isinstance(data, dict):
        return out

    string_keys = {'canonical_answer', 'model_answer'}
    for key in out:
        val = data.get(key)
        if key in string_keys:
            out[key] = str(val).strip() if val else ''
        elif isinstance(val, list):
            out[key] = [str(v).strip() for v in val if v is not None and str(v).strip()]
    return out


def _build_structured_rubric_prompt(keywords, original_question_text, answers_json, mode, open_ended_question):
    """Build the user-side prompt for structured-rubric generation."""
    clean_text = _strip_html(original_question_text)
    labels = _answer_labels(answers_json)
    parts = []
    if keywords:
        parts.append(f"Topic keywords: {keywords}")
    if clean_text:
        parts.append(f"Original quiz question: {clean_text}")
    if labels:
        joined = " | ".join(labels[:6])
        parts.append(f"Answer choices from the original: {joined}")
    parts.append(f"Question type: {'draw (hand-drawn diagram)' if mode == 'draw' else 'explain (verbal explanation)'}")
    parts.append(f"Open-ended question the student will answer: {open_ended_question}")
    parts.append("Rubric JSON:")
    return "\n".join(parts)


def generate_structured_rubric(row, client, model, mode, open_ended_question):
    """Call the LLM to produce a structured JSON rubric for one open-ended question."""
    if not open_ended_question:
        return _empty_rubric(mode)
    prompt = _build_structured_rubric_prompt(
        row.get("keywords"),
        row.get("question_text"),
        row.get("answers"),
        mode,
        open_ended_question,
    )
    system_prompt = _RUBRIC_DRAW_SYSTEM_PROMPT if mode == 'draw' else _RUBRIC_EXPLAIN_SYSTEM_PROMPT
    try:
        resp = _chat_with_retry(
            client,
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.3},
        )
        return _parse_structured_rubric(resp["message"]["content"], mode)
    except LLMAccountError:
        raise
    except Exception as e:
        logger.warning(f"LLM structured-rubric generation failed for {_question_ref(row)}: {e}")
        return _empty_rubric(mode)


_EXEMPLARS_EXPLAIN_SYSTEM_PROMPT = (
    "You are an expert university instructor producing few-shot calibration examples for an "
    "AI grader. Given a follow-up question and its rubric, write ONE realistic passing student "
    "response and ONE realistic failing student response, plus a one-sentence note on why each "
    "sits at the bar.\n\n"
    "Both responses must read like spoken student responses — informal language, hesitations, "
    "imperfect phrasing — NOT polished prose. Aim for 50-100 words each.\n\n"
    "The passing response should be a realistic minimum-bar pass: it covers the core concepts "
    "but is not perfect (think B/B+ student, not A+). The failing response should sound "
    "plausible — a student who tried but missed the point, exhibits a misconception, or hit a "
    "fatal error from the rubric — NOT obvious nonsense or a one-line shrug.\n\n"
    "Return ONLY a single JSON object with exactly this schema, no prose, no markdown fences:\n"
    "{\n"
    '  "exemplar_pass": "<50-100 word realistic spoken passing response>",\n'
    '  "exemplar_pass_note": "<one-sentence note on why this is at the passing bar>",\n'
    '  "exemplar_fail": "<50-100 word realistic spoken failing response>",\n'
    '  "exemplar_fail_note": "<one-sentence note on why this is at the failing bar>"\n'
    "}"
)

_EXEMPLARS_DRAW_SYSTEM_PROMPT = (
    "You are an expert university instructor producing few-shot calibration examples for an "
    "AI grader. Given a follow-up question and its rubric, write a prose description of ONE "
    "realistic passing student drawing and ONE realistic failing student drawing, plus a "
    "one-sentence note on why each sits at the bar.\n\n"
    "Describe the drawings — do not produce images. Each description should sound like an "
    "instructor narrating what they see on a piece of paper: shapes, labels, arrows, "
    "relationships, missing or incorrect parts. 50-100 words each.\n\n"
    "The passing description should be a realistic minimum-bar pass: structure correct, most "
    "labels present, but not flawless (think B/B+ student, not A+). The failing description "
    "should sound plausible — wrong structure, missing critical elements, or shows a "
    "misconception from the rubric — NOT a blank page.\n\n"
    "Return ONLY a single JSON object with exactly this schema, no prose, no markdown fences:\n"
    "{\n"
    '  "exemplar_pass": "<50-100 word prose description of a passing drawing>",\n'
    '  "exemplar_pass_note": "<one-sentence note on why this is at the passing bar>",\n'
    '  "exemplar_fail": "<50-100 word prose description of a failing drawing>",\n'
    '  "exemplar_fail_note": "<one-sentence note on why this is at the failing bar>"\n'
    "}"
)


_EMPTY_EXEMPLARS = {
    'exemplar_pass': '',
    'exemplar_pass_note': '',
    'exemplar_fail': '',
    'exemplar_fail_note': '',
}


def _parse_exemplars(response):
    """Parse the exemplars JSON response into the canonical 4-key dict."""
    out = dict(_EMPTY_EXEMPLARS)
    if not response:
        return out
    text = response.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*```\s*$', '', text)
    brace_start = text.find('{')
    brace_end = text.rfind('}')
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        text = text[brace_start:brace_end + 1]
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        logger.warning(f"Exemplars JSON parse failed; raw response starts with: {response[:200]!r}")
        return out
    if not isinstance(data, dict):
        return out
    for key in out:
        v = data.get(key)
        out[key] = str(v).strip() if v else ''
    return out


def _build_exemplars_prompt(keywords, original_question_text, answers_json, mode, open_ended_question, rubric):
    """Build the user-side prompt for exemplar generation."""
    clean_text = _strip_html(original_question_text)
    labels = _answer_labels(answers_json)
    parts = []
    if keywords:
        parts.append(f"Topic keywords: {keywords}")
    if clean_text:
        parts.append(f"Original quiz question: {clean_text}")
    if labels:
        joined = " | ".join(labels[:6])
        parts.append(f"Answer choices from the original: {joined}")
    parts.append(f"Question type: {'draw (hand-drawn diagram)' if mode == 'draw' else 'explain (verbal explanation)'}")
    parts.append(f"Open-ended question the student will answer: {open_ended_question}")

    rubric_lines = []
    if rubric.get('canonical_answer'):
        rubric_lines.append(f"Canonical answer: {rubric['canonical_answer']}")
    if rubric.get('pass_criteria'):
        rubric_lines.append("Pass criteria: " + "; ".join(rubric['pass_criteria']))
    if rubric.get('common_misconceptions'):
        rubric_lines.append("Common misconceptions: " + "; ".join(rubric['common_misconceptions']))
    if rubric.get('fatal_errors'):
        rubric_lines.append("Fatal errors: " + "; ".join(rubric['fatal_errors']))
    if mode == 'draw' and rubric.get('required_visual_elements'):
        rubric_lines.append("Required visual elements: " + "; ".join(rubric['required_visual_elements']))
    if rubric_lines:
        parts.append("Rubric:")
        parts.extend(rubric_lines)
    parts.append("Exemplars JSON:")
    return "\n".join(parts)


def generate_exemplars(row, client, model, mode, open_ended_question, rubric):
    """Call the LLM to produce one passing + one failing exemplar response for the question."""
    if not open_ended_question:
        return dict(_EMPTY_EXEMPLARS)
    prompt = _build_exemplars_prompt(
        row.get("keywords"),
        row.get("question_text"),
        row.get("answers"),
        mode,
        open_ended_question,
        rubric or _empty_rubric(mode),
    )
    system_prompt = _EXEMPLARS_DRAW_SYSTEM_PROMPT if mode == 'draw' else _EXEMPLARS_EXPLAIN_SYSTEM_PROMPT
    try:
        resp = _chat_with_retry(
            client,
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.5},
        )
        return _parse_exemplars(resp["message"]["content"])
    except LLMAccountError:
        raise
    except Exception as e:
        logger.warning(f"LLM exemplar generation failed for {_question_ref(row)}: {e}")
        return dict(_EMPTY_EXEMPLARS)


_TRANSCRIBE_SYSTEM_PROMPT = (
    "You are a transcription assistant. Listen to the audio and produce an accurate, "
    "verbatim transcription of everything the speaker says. Output ONLY the transcription "
    "text — no preamble, no labels, no timestamps, no commentary."
)

_ASSESS_EXPLAIN_SYSTEM_PROMPT = (
    "You are a university instructor assessing a student's verbal explanation of a concept. "
    "You will be given the original quiz question, topic keywords, the follow-up question asked, "
    "a structured rubric, an instructor-written assessment guide, optionally a model answer and "
    "calibration exemplars and previously-graded examples, and the student's spoken response "
    "(as a transcript).\n\n"
    "Walk the rubric one item at a time. For EACH pass criterion answer met / partial / missing. "
    "For EACH fatal error answer absent / present. Be charitable: informal phrasing, hesitation, "
    "and incomplete-but-substantive coverage should still earn met or partial. A student who "
    "repeats the question, says \"I don't know\", or shows a fundamental misunderstanding fails.\n\n"
    "Then write 2-3 sentences of feedback for the student that references the criteria they met "
    "and missed.\n\n"
    "Return ONLY a single JSON object with this exact schema (no prose, no markdown fences):\n\n"
    "{\n"
    '  "pass_criteria_evaluations": [\n'
    '    {"criterion": "<the criterion text, copied verbatim from the rubric>", "status": "met"|"partial"|"missing"}\n'
    "  ],\n"
    '  "fatal_errors_evaluations": [\n'
    '    {"error": "<the error text, copied verbatim from the rubric>", "status": "absent"|"present"}\n'
    "  ],\n"
    '  "feedback": "<2-3 sentences of feedback for the student>"\n'
    "}\n\n"
    "Include exactly one entry per rubric item — no more, no less. If the rubric supplies an "
    "empty list, return an empty list. Do not invent criteria or errors that were not in the rubric."
)

_ASSESS_DRAW_SYSTEM_PROMPT = (
    "You are a university instructor assessing a student's hand-drawn diagram or figure. "
    "You will be given the original quiz question, topic keywords, the follow-up question asked, "
    "a structured rubric, an instructor-written assessment guide, optionally a model answer and "
    "calibration exemplars, and the student's drawing (as an image).\n\n"
    "Walk the rubric one item at a time. For EACH pass criterion answer met / partial / missing. "
    "For EACH fatal error answer absent / present. For EACH required visual element answer "
    "yes / no / unclear based on what literally appears in the drawing. Be charitable about "
    "neatness — rough hand-drawn diagrams with the right structure should pass.\n\n"
    "Then write 2-3 sentences of feedback that references which elements are present and which "
    "are missing.\n\n"
    "Return ONLY a single JSON object with this exact schema (no prose, no markdown fences):\n\n"
    "{\n"
    '  "pass_criteria_evaluations": [\n'
    '    {"criterion": "<the criterion text, copied verbatim from the rubric>", "status": "met"|"partial"|"missing"}\n'
    "  ],\n"
    '  "fatal_errors_evaluations": [\n'
    '    {"error": "<the error text, copied verbatim from the rubric>", "status": "absent"|"present"}\n'
    "  ],\n"
    '  "visual_elements_evaluations": [\n'
    '    {"element": "<the element text, copied verbatim from the rubric>", "status": "yes"|"no"|"unclear"}\n'
    "  ],\n"
    '  "feedback": "<2-3 sentences of feedback for the student>"\n'
    "}\n\n"
    "Include exactly one entry per rubric item — no more, no less. Do not invent items that were "
    "not in the rubric."
)


_VALID_PASS_STATUSES = {'met', 'partial', 'missing'}
_VALID_FATAL_STATUSES = {'absent', 'present'}
_VALID_VISUAL_STATUSES = {'yes', 'no', 'unclear'}


def _parse_per_criterion_response(response, mode):
    """Parse Gemma's JSON response into a per-criterion evaluation dict.

    Returns a dict with keys: pass_criteria_evaluations, fatal_errors_evaluations,
    visual_elements_evaluations (draw mode only), feedback. Statuses outside the
    permitted vocabulary degrade to the worst-case (missing / present / no) so a
    bogus status never silently flips a fail to a pass.
    """
    out = {
        'pass_criteria_evaluations': [],
        'fatal_errors_evaluations': [],
        'feedback': '',
    }
    if mode == 'draw':
        out['visual_elements_evaluations'] = []
    if not response:
        return out

    text = response.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*```\s*$', '', text)
    brace_start = text.find('{')
    brace_end = text.rfind('}')
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        text = text[brace_start:brace_end + 1]

    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        logger.warning(f"Per-criterion JSON parse failed; raw response starts with: {response[:200]!r}")
        return out
    if not isinstance(data, dict):
        return out

    def _normalize(items, item_key, status_key, valid, worst):
        result = []
        if not isinstance(items, list):
            return result
        for entry in items:
            if not isinstance(entry, dict):
                continue
            text = str(entry.get(item_key, '')).strip()
            status = str(entry.get('status', '')).strip().lower()
            if status not in valid:
                status = worst
            if text:
                result.append({item_key: text, 'status': status})
        return result

    out['pass_criteria_evaluations'] = _normalize(
        data.get('pass_criteria_evaluations'), 'criterion', 'status',
        _VALID_PASS_STATUSES, 'missing',
    )
    out['fatal_errors_evaluations'] = _normalize(
        data.get('fatal_errors_evaluations'), 'error', 'status',
        _VALID_FATAL_STATUSES, 'present',
    )
    if mode == 'draw':
        out['visual_elements_evaluations'] = _normalize(
            data.get('visual_elements_evaluations'), 'element', 'status',
            _VALID_VISUAL_STATUSES, 'no',
        )
    fb = data.get('feedback')
    out['feedback'] = str(fb).strip() if fb else ''
    return out


_AGGREGATION_THRESHOLD = 0.5


def _aggregate_pass_fail(per_criterion, mode):
    """Compute deterministic pass/fail from a parsed per-criterion evaluation dict.

    Pass requires:
    - pass-criteria score (met=1, partial=0.5, missing=0) / count >= 0.5,
      defaulting to pass when there are zero criteria.
    - No fatal error marked present.
    - For draw mode: visual-elements score (yes=1, unclear=0.5, no=0) / count >= 0.5,
      defaulting to pass when there are zero visual elements.
    """
    pass_items = per_criterion.get('pass_criteria_evaluations', [])
    if pass_items:
        pass_score = sum(
            1.0 if e['status'] == 'met' else (0.5 if e['status'] == 'partial' else 0.0)
            for e in pass_items
        ) / len(pass_items)
    else:
        pass_score = 1.0

    fatal_items = per_criterion.get('fatal_errors_evaluations', [])
    fatal_present = any(e['status'] == 'present' for e in fatal_items)

    visual_score = 1.0
    if mode == 'draw':
        visual_items = per_criterion.get('visual_elements_evaluations', [])
        if visual_items:
            visual_score = sum(
                1.0 if e['status'] == 'yes' else (0.5 if e['status'] == 'unclear' else 0.0)
                for e in visual_items
            ) / len(visual_items)

    passed = (
        pass_score >= _AGGREGATION_THRESHOLD and
        not fatal_present and
        visual_score >= _AGGREGATION_THRESHOLD
    )
    return 'pass' if passed else 'fail'


def _render_rubric_block(rubric, mode):
    """Render a structured rubric dict as a prompt-ready bullet block.

    Returns an empty string when the rubric is empty so callers can drop the
    section cleanly.
    """
    if not rubric:
        return ''
    blocks = []
    if rubric.get('canonical_answer'):
        blocks.append(f"Canonical answer (1-2 sentence summary): {rubric['canonical_answer']}")
    if rubric.get('model_answer'):
        blocks.append(
            "Model answer (an A-grade response in a real student's voice — use this as a "
            f"depth/coverage reference, the student does NOT need to phrase things this way):\n{rubric['model_answer']}"
        )
    if rubric.get('pass_criteria'):
        bullets = "\n".join(f"- {c}" for c in rubric['pass_criteria'])
        blocks.append(
            "Pass criteria (the student's response MUST demonstrate these — evaluate each one):\n"
            f"{bullets}"
        )
    if rubric.get('acceptable_alternatives'):
        bullets = "\n".join(f"- {c}" for c in rubric['acceptable_alternatives'])
        blocks.append(
            "Acceptable alternative framings (count these as equivalent to the criteria):\n"
            f"{bullets}"
        )
    if rubric.get('common_misconceptions'):
        bullets = "\n".join(f"- {c}" for c in rubric['common_misconceptions'])
        blocks.append(
            "Common misconceptions (do NOT count these as passing):\n"
            f"{bullets}"
        )
    if rubric.get('fatal_errors'):
        bullets = "\n".join(f"- {c}" for c in rubric['fatal_errors'])
        blocks.append(
            "Fatal errors (any of these forces a fail — evaluate each one):\n"
            f"{bullets}"
        )
    if mode == 'draw' and rubric.get('required_visual_elements'):
        bullets = "\n".join(f"- {c}" for c in rubric['required_visual_elements'])
        blocks.append(
            "Required visual elements — walk the drawing one element at a time, marking yes / "
            "no / unclear based on what is literally drawn:\n"
            f"{bullets}"
        )
    return "\n\n".join(blocks)


def _render_exemplars_block(exemplars):
    """Render cloud-model-authored pass/fail exemplars as a prompt-ready section."""
    if not exemplars:
        return ''
    p_resp = exemplars.get('exemplar_pass') or ''
    p_note = exemplars.get('exemplar_pass_note') or ''
    f_resp = exemplars.get('exemplar_fail') or ''
    f_note = exemplars.get('exemplar_fail_note') or ''
    if not (p_resp or f_resp):
        return ''
    parts = ["Calibration exemplars (use these to anchor the bar, not as ground truth):"]
    if p_resp:
        parts.append(f'Passing example: "{p_resp}"')
        if p_note:
            parts.append(f"  (Note: {p_note})")
    if f_resp:
        parts.append(f'Failing example: "{f_resp}"')
        if f_note:
            parts.append(f"  (Note: {f_note})")
    return "\n".join(parts)


def _render_locked_examples_block(locked_examples):
    """Render previously instructor-approved assessments as in-context few-shot examples.

    Each entry should be a dict with keys: response, result, feedback. Caller is
    responsible for sampling — this function just renders.
    """
    if not locked_examples:
        return ''
    parts = ["Previously-graded examples for this question (instructor-approved verdicts):"]
    for i, ex in enumerate(locked_examples, start=1):
        resp = (ex.get('response') or '').strip()
        result = (ex.get('result') or '').strip()
        feedback = (ex.get('feedback') or '').strip()
        if not resp or not result:
            continue
        parts.append(f'Example {i} student response: "{resp}"')
        parts.append(f"Example {i} verdict: {result}")
        if feedback:
            parts.append(f"Example {i} instructor feedback: {feedback}")
    if len(parts) == 1:
        return ''
    return "\n".join(parts)


def _build_assessment_prompt(
    keywords,
    open_ended_question,
    original_question_text,
    transcript=None,
    assessment_guide=None,
    rubric=None,
    exemplars=None,
    locked_examples=None,
    mode='explain',
):
    """Build the user-side prompt for assessing a student response."""
    parts = []
    if keywords:
        parts.append(f"Topic keywords: {keywords}")
    if original_question_text:
        parts.append(f"Original quiz question: {original_question_text}")
    if open_ended_question:
        parts.append(f"Follow-up question asked: {open_ended_question}")
    if assessment_guide:
        parts.append(f"Assessment guide (instructor framing): {assessment_guide}")

    rubric_block = _render_rubric_block(rubric, mode)
    if rubric_block:
        parts.append(rubric_block)

    exemplars_block = _render_exemplars_block(exemplars)
    if exemplars_block:
        parts.append(exemplars_block)

    locked_block = _render_locked_examples_block(locked_examples)
    if locked_block:
        parts.append(locked_block)

    if transcript:
        parts.append(f"Student's response (transcript): {transcript}")
    return "\n\n".join(parts)


# Gemma 4's audio encoder has a ~30-second window — audio longer than this
# is silently truncated by the model, which causes the transcript to loop on
# whatever was said in the first 30s (observed: 79s WAV → transcript was 5x
# repetition of the student's opening sentence; the actual answer in 30-79s
# was never seen). We chunk longer audio with ffmpeg so every second is
# given to the model in its own call.
_AUDIO_CHUNK_SECS = 30


def _probe_audio_duration_secs(audio_path):
    """Return audio duration in seconds via ffprobe, or 0.0 on failure.

    A 0.0 result causes ``transcribe_audio`` to fall through to single-pass
    behavior — chunking is best-effort and never blocks transcription.
    """
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1', str(audio_path)],
            capture_output=True, text=True, check=True, timeout=10,
        )
        return float(result.stdout.strip())
    except (subprocess.CalledProcessError, ValueError, FileNotFoundError,
            subprocess.TimeoutExpired) as e:
        logger.warning(f"ffprobe duration failed for {audio_path}: {e}")
        return 0.0


_TRANSCRIBE_USER_PROMPT = "Transcribe this audio recording."
# The audio model sometimes repeats that instruction at the start or end of its output.
_PROMPT_ECHO_RE = re.compile(
    r'^\s*transcribe this audio recording\b[.!?:]?\s*|\s*\btranscribe this audio recording[.!?:]?\s*$',
    re.IGNORECASE,
)


def _strip_prompt_echo(text):
    """Drop the transcription instruction when the model echoes it at the start or end of a transcript."""
    return _PROMPT_ECHO_RE.sub('', text).strip()


def _transcribe_one_pass(audio_path, client, model):
    """Single-pass transcription of an audio file. Returns text or empty string on error.

    ``repeat_penalty`` discourages the runaway repetition loops Gemma 4 falls
    into when the speaker stutters at the start of a clip (without it, the
    first chunk of a 79s WAV generated 640KB of looped output over 40 minutes).
    ``num_predict`` caps any residual loop at ~5 minutes of speech worth of
    tokens — a hard safety net. An echo of the instruction at the start or end
    of the output is removed (``_strip_prompt_echo``).
    """
    try:
        resp = _chat_with_retry(
            client,
            model=model,
            messages=[
                {"role": "system", "content": _TRANSCRIBE_SYSTEM_PROMPT},
                {"role": "user", "content": _TRANSCRIBE_USER_PROMPT, "images": [str(audio_path)]},
            ],
            options={"temperature": 0.1, "repeat_penalty": 1.3, "num_predict": 512},
        )
        return _strip_prompt_echo(resp["message"]["content"].strip())
    except Exception as e:
        logger.warning(f"Audio transcription failed for {audio_path}: {e}")
        return ""


def transcribe_audio(audio_path, client, model, save_transcript=False):
    """Transcribe an audio file using a multimodal model (e.g. gemma4:e4b).

    Audio longer than ``_AUDIO_CHUNK_SECS`` is split into segments with ffmpeg
    and each segment is transcribed in its own call, because Gemma 4's audio
    encoder window is ~30s and silently drops the remainder otherwise. The
    per-segment transcripts are joined with spaces. When ffprobe is unavailable
    or the probe fails, behavior falls through to a single pass (matches the
    prior implementation).

    When ``save_transcript`` is True, also writes the (possibly concatenated)
    transcript to a sibling ``.txt`` file next to ``audio_path`` (e.g.
    ``foo.wav`` → ``foo.txt``) as a debug aid. An empty transcript still
    produces a zero-byte ``.txt`` — file present means transcription was
    attempted; size 0 means the model returned nothing (or only echoed the instruction). Write failures are
    logged and never block the return.
    """
    audio_path = Path(audio_path)
    duration = _probe_audio_duration_secs(audio_path)
    if duration > _AUDIO_CHUNK_SECS:
        n_chunks = math.ceil(duration / _AUDIO_CHUNK_SECS)
        segments = []
        with tempfile.TemporaryDirectory(prefix='canv_chunks_') as tmpdir:
            tmpdir = Path(tmpdir)
            for i in range(n_chunks):
                chunk_path = tmpdir / f"chunk_{i:03d}.wav"
                try:
                    subprocess.run(
                        ['ffmpeg', '-y', '-loglevel', 'error',
                         '-ss', str(i * _AUDIO_CHUNK_SECS),
                         '-i', str(audio_path),
                         '-t', str(_AUDIO_CHUNK_SECS),
                         '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le',
                         str(chunk_path)],
                        check=True, capture_output=True, timeout=60,
                    )
                except (subprocess.CalledProcessError, FileNotFoundError,
                        subprocess.TimeoutExpired) as e:
                    logger.warning(f"ffmpeg chunk {i} failed for {audio_path}: {e}")
                    continue
                segments.append(_transcribe_one_pass(chunk_path, client, model))
        transcript = ' '.join(s for s in segments if s)
    else:
        transcript = _transcribe_one_pass(audio_path, client, model)
    if save_transcript:
        txt_path = audio_path.with_suffix('.txt')
        try:
            txt_path.write_text(transcript)
        except OSError as e:
            logger.warning(f"Failed to write transcript to {txt_path}: {e}")
    return transcript


def _is_ungraded_run(evals, n_expected_criteria):
    """Return True when the rubric has pass criteria but the run evaluated none.

    That happens when the model's reply is unparseable or omits the
    per-criterion list. ``_aggregate_pass_fail`` treats an empty list as a
    vacuous pass, so such a run must be counted as an error instead.
    """
    return n_expected_criteria > 0 and not evals.get('pass_criteria_evaluations')


def _assess_explain_once(prompt, client, model, n_expected_criteria=0):
    """Single-pass explain assessment. Returns (result, feedback, evaluations_dict).

    ``result`` is ``'error'`` (with empty feedback) when the call raised or the
    reply carried no per-criterion evaluations; ``_vote_assessments`` ignores
    such runs.
    """
    try:
        resp = _chat_with_retry(
            client,
            model=model,
            messages=[
                {"role": "system", "content": _ASSESS_EXPLAIN_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.3},
        )
        evals = _parse_per_criterion_response(resp["message"]["content"], 'explain')
    except Exception as e:
        logger.warning(f"Explain assessment failed: {e}")
        return 'error', '', _parse_per_criterion_response('', 'explain')
    if _is_ungraded_run(evals, n_expected_criteria):
        logger.warning("Explain assessment returned no per-criterion evaluations; counting the run as an error.")
        return 'error', '', evals
    return _aggregate_pass_fail(evals, 'explain'), evals.get('feedback', ''), evals


def _assess_draw_once(prompt, image_path, client, model, n_expected_criteria=0):
    """Single-pass draw assessment. Returns (result, feedback, evaluations_dict).

    ``result`` is ``'error'`` (with empty feedback) when the call raised or the
    reply carried no per-criterion evaluations; ``_vote_assessments`` ignores
    such runs.
    """
    try:
        resp = _chat_with_retry(
            client,
            model=model,
            messages=[
                {"role": "system", "content": _ASSESS_DRAW_SYSTEM_PROMPT},
                {"role": "user", "content": "", "images": [image_path]},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.3},
        )
        evals = _parse_per_criterion_response(resp["message"]["content"], 'draw')
    except Exception as e:
        logger.warning(f"Draw assessment failed for {image_path}: {e}")
        return 'error', '', _parse_per_criterion_response('', 'draw')
    if _is_ungraded_run(evals, n_expected_criteria):
        logger.warning(f"Draw assessment for {image_path} returned no per-criterion evaluations; counting the run as an error.")
        return 'error', '', evals
    return _aggregate_pass_fail(evals, 'draw'), evals.get('feedback', ''), evals


_SELF_CONSISTENCY_N = 3


def _vote_assessments(runs):
    """Majority-vote a list of (result, feedback, evals) tuples.

    Returns (result, confidence, feedback, evals) where confidence is
    "borderline" when the valid runs split, "low" when they agree but some runs
    errored (fewer runs back the verdict), and "high" when every run returned a
    verdict and they all agree. The feedback and evals are
    drawn from the first run that matches the majority verdict so the per-criterion
    audit trail aligns with the reported result. Runs whose result is ``'error'``
    are ignored; when no valid run remains the result is ``'error'`` with empty
    confidence and feedback, so the row is never sent to a student.
    """
    n_runs = len(runs)
    runs = [run for run in runs if run[0] != 'error']
    if not runs:
        return 'error', '', '', {}
    n_pass = sum(1 for r, _, _ in runs if r == 'pass')
    n_fail = len(runs) - n_pass
    majority = 'pass' if n_pass >= n_fail else 'fail'
    if n_pass and n_fail:
        confidence = 'borderline'
    else:
        confidence = 'high' if len(runs) == n_runs else 'low'
    for r, fb, ev in runs:
        if r == majority:
            return majority, confidence, fb, ev
    r, fb, ev = runs[0]
    return r, confidence, fb, ev


def _count_pass_criteria(rubric):
    """Return how many pass criteria a structured rubric lists (0 for a missing rubric)."""
    return len((rubric or {}).get('pass_criteria') or [])


def assess_explain(transcript, keywords, open_ended_question, original_question_text, client, model,
                   assessment_guide=None, rubric=None, exemplars=None, locked_examples=None,
                   n_consistency=_SELF_CONSISTENCY_N):
    """Assess a verbal explanation, running N self-consistency passes.

    Returns (result, confidence, feedback, evaluations).
    """
    prompt = _build_assessment_prompt(
        keywords, open_ended_question, original_question_text,
        transcript=transcript, assessment_guide=assessment_guide,
        rubric=rubric, exemplars=exemplars, locked_examples=locked_examples,
        mode='explain',
    )
    n_expected = _count_pass_criteria(rubric)
    runs = [_assess_explain_once(prompt, client, model, n_expected) for _ in range(n_consistency)]
    return _vote_assessments(runs)


def assess_draw(image_path, keywords, open_ended_question, original_question_text, client, model,
                assessment_guide=None, rubric=None, exemplars=None, locked_examples=None,
                n_consistency=_SELF_CONSISTENCY_N):
    """Assess a hand-drawn diagram, running N self-consistency passes.

    Returns (result, confidence, feedback, evaluations).
    """
    prompt = _build_assessment_prompt(
        keywords, open_ended_question, original_question_text,
        assessment_guide=assessment_guide, rubric=rubric, exemplars=exemplars,
        locked_examples=locked_examples, mode='draw',
    )
    n_expected = _count_pass_criteria(rubric)
    runs = [_assess_draw_once(prompt, image_path, client, model, n_expected) for _ in range(n_consistency)]
    return _vote_assessments(runs)


def _parse_rubric_from_row(question_info_row):
    """Extract rubric and exemplars from an open-ended question row dict."""
    mode = (question_info_row.get('question_mode') or 'explain').strip().lower()
    rubric_raw = question_info_row.get('rubric_json') or ''
    if isinstance(rubric_raw, str) and rubric_raw.strip():
        rubric = _parse_structured_rubric(rubric_raw, 'draw' if mode == 'draw' else 'explain')
    else:
        rubric = _empty_rubric('draw' if mode == 'draw' else 'explain')
    exemplars = {
        'exemplar_pass': str(question_info_row.get('exemplar_pass') or '').strip(),
        'exemplar_pass_note': str(question_info_row.get('exemplar_pass_note') or '').strip(),
        'exemplar_fail': str(question_info_row.get('exemplar_fail') or '').strip(),
        'exemplar_fail_note': str(question_info_row.get('exemplar_fail_note') or '').strip(),
    }
    return rubric, exemplars, mode


def assess_replies(replies, question_info_row, model=None, audio_model=None,
                   locked_examples=None, n_consistency=_SELF_CONSISTENCY_N,
                   save_transcript=False, show_verdicts=True):
    """Assess a list of student reply dicts, returning a list of assessment result dicts.

    Each reply dict should have keys: student_id, student_name, question_id,
    question_mode, reply_text, attachment_path, audio_path.

    question_info_row should have: keywords, open_ended_question,
    original_question_text, assessment_guide, rubric_json, and the four
    exemplar_* columns.

    locked_examples (optional): list of dicts {response, result, feedback}
    drawn from previously instructor-approved assessments for the same question.
    Used as in-context few-shot calibration.

    show_verdicts=False keeps each pass/fail off the screen, for the workflow
    in which the instructor judges every submission before seeing the model's
    verdict (assess-follow-up-assignment).
    """
    try:
        import ollama  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "The 'ollama' package is required for assess-replies. "
            "Install with: pip install ollama"
        ) from e

    model = model or DEFAULT_MODEL
    audio_model = audio_model or DEFAULT_AUDIO_MODEL
    client = _make_client(cloud=False)

    try:
        client.list()
    except Exception as e:
        raise RuntimeError(
            f"Could not reach Ollama at its configured host ({os.environ.get('OLLAMA_HOST', 'http://localhost:11434')}). "
            f"Is the Ollama server running? Original error: {e}"
        ) from e

    keywords = question_info_row.get('keywords', '')
    oe_question = question_info_row.get('open_ended_question', '')
    orig_text = question_info_row.get('original_question_text', '')
    assessment_guide = question_info_row.get('assessment_guide', '') or ''
    rubric, exemplars, _row_mode = _parse_rubric_from_row(question_info_row)

    total = len(replies)
    print(f"Assessing {total} student replies with model '{model}' (n={n_consistency} self-consistency)...")
    results = []
    run_start = time.monotonic()
    for i, reply in enumerate(replies, start=1):
        student_start = time.monotonic()
        student_name = reply.get('student_name', '?')
        mode = reply.get('question_mode', 'explain')
        print(f"  [{i}/{total}] {student_name} ({mode})...", end="", flush=True)

        transcript = ''
        evaluations = {}

        def _skip_row(result, feedback_msg):
            """Build a uniform skip-row matching the graded-row shape.

            ``result`` is ``'no_media'`` (the reply carried no usable file) or
            ``'error'`` (the model produced nothing); error rows get empty
            feedback so they can never be sent to the student.
            """
            return {
                'student_id': reply['student_id'],
                'student_name': student_name,
                'question_id': reply['question_id'],
                'question_mode': mode,
                'result': result,
                'confidence': '',
                'feedback': feedback_msg,
                'transcript': '',
                'criteria_evaluations': '',
                'assessed_at': '',
            }

        if mode == 'explain':
            audio_path = reply.get('audio_path', '')
            # Strict preflight: a missing or near-empty audio file means the
            # student's Canvas submission didn't carry a usable recording.
            # Skip without calling Gemma — feeding nothing to the audio model
            # was costing ~5 min/student before this check.
            if not _isValidMediaFile(audio_path):
                elapsed_min = (time.monotonic() - student_start) / 60
                print(f" no valid audio — skipped... processed in {elapsed_min:.1f}min")
                results.append(_skip_row('no_media', 'No valid audio submission to assess.'))
                continue
            print(" transcribing...", end="", flush=True)
            transcript = transcribe_audio(audio_path, client, audio_model, save_transcript=save_transcript)
            if not transcript:
                elapsed_min = (time.monotonic() - student_start) / 60
                print(f" transcription returned empty — skipped... processed in {elapsed_min:.1f}min")
                results.append(_skip_row('error', ''))
                continue
            print(f" assessing (x{n_consistency})...", end="", flush=True)
            result, confidence, feedback, evaluations = assess_explain(
                transcript, keywords, oe_question, orig_text, client, model,
                assessment_guide=assessment_guide, rubric=rubric, exemplars=exemplars,
                locked_examples=locked_examples, n_consistency=n_consistency,
            )
        else:
            # Draw mode
            image_path = reply.get('attachment_path', '')
            if not _isValidMediaFile(image_path):
                elapsed_min = (time.monotonic() - student_start) / 60
                print(f" no valid image — skipped... processed in {elapsed_min:.1f}min")
                results.append(_skip_row('no_media', 'No valid image submission to assess.'))
                continue
            print(f" assessing image (x{n_consistency})...", end="", flush=True)
            # locked_examples carry transcripts, which don't apply to drawings — drop them.
            result, confidence, feedback, evaluations = assess_draw(
                image_path, keywords, oe_question, orig_text, client, model,
                assessment_guide=assessment_guide, rubric=rubric, exemplars=exemplars,
                locked_examples=None, n_consistency=n_consistency,
            )

        from datetime import datetime, timezone
        assessed_at = datetime.now(timezone.utc).isoformat()
        elapsed_min = (time.monotonic() - student_start) / 60
        if result == 'error':
            verdict = "error — every grading run failed"
        else:
            verdict = f"{result} ({confidence})" if show_verdicts else "assessed"
        print(f" {verdict}... processed in {elapsed_min:.1f}min")

        results.append({
            'student_id': reply['student_id'],
            'student_name': student_name,
            'question_id': reply['question_id'],
            'question_mode': mode,
            'result': result,
            'confidence': confidence,
            'feedback': feedback,
            'transcript': transcript,
            'criteria_evaluations': json.dumps(evaluations, ensure_ascii=False) if evaluations else '',
            'assessed_at': assessed_at,
        })

    print("Assessment complete.")
    total_min = (time.monotonic() - run_start) / 60
    print(f"Total time: {total_min:.1f}min")
    return results


def _question_ref(row):
    """Name a question in a warning as 'Q2 (id 102)', the same 'Q2' numbering the end-of-run summaries use ('question 102' without a position)."""
    qid = row.get('question_id')
    pos = row.get('position')
    try:
        return f"Q{int(pos)} (id {qid})"
    except (TypeError, ValueError):
        return f"question {qid}"


def _question_label(row):
    """Short display label for a question row: its name, else its id, else '?'.

    Kept separate so generate_open_ended_questions stays under the CI complexity limit (15).
    """
    label = row.get('question_name') or row.get('question_id')
    if not isinstance(label, str):
        label = str(label) if label is not None else '?'
    return label


def generate_open_ended_questions(rows, model=None, n=3, progress=None):
    """Classify and generate n candidate open-ended questions per input row.

    Step 1: For each question, ask the LLM whether 'explain' or 'draw' is the
    better assessment mode based on the topic and question content.
    Step 2: Generate n candidate open-ended questions using the mode-specific prompt,
    which asks for them in order of increasing difficulty. Each candidate of a
    complete set of three gets est_difficulty 'easy' / 'medium' / 'hard' by
    position; if fewer came back, the group's est_difficulty is left blank since
    it is unknown which level is missing.
    Returns a flat list of result dicts — n rows per input row (padded with empty
    candidate strings if the LLM returned fewer). Each row has selected_question=0;
    the instructor reviews the output CSV and sets one row per group to 1.

    `progress` is an optional `(spin, spin_done)` callback pair from canvigator_utils;
    when provided, per-question stage status is rendered as a single overwriting
    spinner line instead of one printed line per question.
    """
    try:
        import ollama  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "The 'ollama' package is required for generate-follow-up-questions. "
            "Install with: pip install ollama"
        ) from e

    model = model or DEFAULT_TEXT_MODEL
    client = _make_client(cloud=True)
    spin_fn, spin_done_fn = progress if progress else (None, None)

    total = len(rows)
    print(f"Generating {n} candidate open-ended questions for each of {total} questions with cloud model '{model}'...")
    results = []
    frame = 0
    for i, row in enumerate(rows, start=1):
        label = _question_label(row)
        if spin_fn:
            spin_fn(frame, f"[{i}/{total}] {label} — classifying")
            frame += 1
        else:
            print(f"  [{i}/{total}] {label} — classifying...", end="", flush=True)
        # Wrap the per-question LLM pipeline so any single failure (NaN inputs,
        # transient API errors, etc.) doesn't kill the whole run — emit empty
        # placeholder rows for the failed question and move on. The padding logic
        # below handles missing candidates/guides/rubrics/exemplars uniformly.
        try:
            mode = classify_question_mode(row, client, model)
            if spin_fn:
                spin_fn(frame, f"[{i}/{total}] {label} — {mode} — generating {n} candidates")
                frame += 1
            else:
                print(f" {mode} — generating {n} candidates...", end="", flush=True)
            candidates = generate_open_ended_candidates(row, client, model, mode, n=n)
            difficulties = list(_DIFFICULTY_LEVELS) if len(candidates) == len(_DIFFICULTY_LEVELS) else []
            non_empty = len([c for c in candidates if c])
            if spin_fn:
                spin_fn(frame, f"[{i}/{total}] {label} — writing {non_empty} guide(s) + rubric(s) + exemplars")
                frame += 1
            else:
                print(f" writing {non_empty} guide(s) + rubric(s) + exemplars...", end="", flush=True)
            guides = [generate_assessment_guide(row, client, model, mode, cand) for cand in candidates]
            rubrics = [generate_structured_rubric(row, client, model, mode, cand) for cand in candidates]
            exemplars = [generate_exemplars(row, client, model, mode, cand, rub) for cand, rub in zip(candidates, rubrics)]
            if not spin_fn:
                print(" done")
            if not candidates:
                logger.warning(f"No candidates generated for {_question_ref(row)}")
        except LLMAccountError:
            raise
        except Exception as e:
            logger.warning(f"{_question_ref(row)} failed and was skipped: {e}")
            if not spin_fn:
                print(f" SKIPPED ({e})")
            mode = ''
            candidates = []
            difficulties = []
            guides = []
            rubrics = []
            exemplars = []

        # Always emit exactly n rows per question so every group has a predictable shape.
        padded_candidates = (candidates + [''] * n)[:n]
        padded_difficulties = (difficulties + [''] * n)[:n]
        padded_guides = (guides + [''] * n)[:n]
        padded_rubrics = (rubrics + [_empty_rubric(mode)] * n)[:n]
        padded_exemplars = (exemplars + [dict(_EMPTY_EXEMPLARS)] * n)[:n]
        original_text = _strip_html(row.get('question_text'))
        for cand, diff, guide, rubric, ex in zip(padded_candidates, padded_difficulties, padded_guides,
                                                 padded_rubrics, padded_exemplars):
            results.append({
                'selected_question': 0,
                'question_id': row.get('question_id'),
                'position': row.get('position'),
                'question_name': row.get('question_name'),
                'keywords': row.get('keywords'),
                'question_mode': mode,
                'est_difficulty': diff,
                'open_ended_question': cand,
                'assessment_guide': guide,
                'rubric_json': json.dumps(rubric, ensure_ascii=False),
                'exemplar_pass': ex.get('exemplar_pass', ''),
                'exemplar_pass_note': ex.get('exemplar_pass_note', ''),
                'exemplar_fail': ex.get('exemplar_fail', ''),
                'exemplar_fail_note': ex.get('exemplar_fail_note', ''),
                'original_question_text': original_text,
            })
    if spin_done_fn:
        spin_done_fn(f"Generated open-ended questions for {total} originals")
    else:
        print("Generation complete.")
    return results


# -----------------------------------------------------------------------------
# Recording analysis (used by analyze-media-recordings)
# -----------------------------------------------------------------------------

_RECORDING_CLASSIFY_SYSTEM_PROMPT = (
    "You are an instructor reviewing a student's brief check-in recording. The student "
    "was asked to discuss a topic from a recent quiz. Their speech is often informal, "
    "rambling, or incomplete. Your job: identify which of the provided quiz topics the "
    "student is actually discussing.\n\n"
    "RULES:\n"
    "- Choose ONLY from the provided list of topics. Do not invent new tags.\n"
    "- Match on meaning, not exact words — a student saying 'I got confused on the "
    "linked list one' counts as discussing 'linked lists'.\n"
    "- Return matched topics as a comma-separated list on a single line, lowercase.\n"
    "- If the student is clearly off-topic or the transcript is too vague to map to "
    "any topic, respond with the single word 'none'.\n"
    "- Do not include explanations, preamble, or numbering — just the comma-separated "
    "tags or 'none'."
)

_RECORDING_THEMES_SYSTEM_PROMPT = (
    "You are an instructor analyzing a small set of student check-in recordings to "
    "find recurring themes. The students were asked to discuss a topic from a recent "
    "quiz; transcripts are often informal and meandering. The quiz topics are provided "
    "as context — themes you identify may align with those topics, or may surface "
    "concerns that don't map to any single topic (study habits, confidence, pacing, "
    "specific examples that confused them, etc.).\n\n"
    "Identify 3-5 distinct themes that appear across multiple students. For each theme:\n"
    "- A short title (3-6 words, in bold).\n"
    "- One sentence describing what students are saying.\n"
    "- A list of student indices (1-based) who raised this theme.\n\n"
    "Format your response as Markdown bullets. Do not include preamble, headers, or a "
    "summary — just the themed bullets, one per theme. If fewer than 3 distinct themes "
    "are evident, return only what is genuinely present."
)


def _build_classify_recording_prompt(transcript, tags):
    """Build the user-side prompt for classifying a single transcript against a tag list."""
    parts = []
    parts.append(f"Quiz topics (choose only from this list): {', '.join(tags)}")
    parts.append(f"Student transcript: {transcript}")
    parts.append("Topics this student is discussing (comma-separated, or 'none'):")
    return "\n".join(parts)


def _parse_classify_response(response, valid_tags):
    """Parse a classify response into a list of tags drawn from ``valid_tags``.

    Tags are matched case-insensitively against ``valid_tags`` so the LLM can't
    smuggle in a tag that wasn't on the list. ``'none'`` returns an empty list.
    """
    if not response:
        return []
    line = response.strip().splitlines()[0].strip().strip(".").lower()
    if not line or line == "none":
        return []
    valid_lower = {t.lower(): t for t in valid_tags}
    out = []
    seen = set()
    for raw in line.split(","):
        candidate = raw.strip().strip("\"'")
        if not candidate or candidate == "none":
            continue
        canonical = valid_lower.get(candidate)
        if canonical and canonical not in seen:
            seen.add(canonical)
            out.append(canonical)
    return out


def _build_themes_prompt(transcripts, tags):
    """Build the user-side prompt for cohort-level theme extraction.

    ``transcripts`` is a list of strings (already filtered to non-empty); the
    1-based index of each appears in the prompt so the LLM can refer to students
    as ``Student 1``, ``Student 2``, etc.
    """
    parts = [f"Quiz topics (for context): {', '.join(tags)}", "", "Transcripts:"]
    for i, t in enumerate(transcripts, start=1):
        parts.append(f"Student {i}: {t}")
    parts.append("")
    parts.append("Recurring themes across these students (Markdown bullets):")
    return "\n".join(parts)


def analyze_recording_tags(transcripts, tags, client, model, progress=None):
    """Run a per-transcript LLM classification against ``tags``.

    ``transcripts`` is a list of strings. Returns a dict mapping each tag (the
    canonical form from the input ``tags`` list) to a list of 1-based transcript
    indices that mention it. Tags that no transcript mentions are still included
    with an empty list, so the caller can render a complete table.

    ``progress`` is an optional callable invoked as ``progress(i, total)`` after
    each transcript so the caller can update a spinner.
    """
    tag_to_indices = {t: [] for t in tags}
    total = len(transcripts)
    for i, transcript in enumerate(transcripts, start=1):
        prompt = _build_classify_recording_prompt(transcript, tags)
        try:
            resp = _chat_with_retry(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": _RECORDING_CLASSIFY_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                options={"temperature": 0.1},
            )
            matched = _parse_classify_response(resp["message"]["content"], tags)
        except Exception as e:
            logger.warning(f"Recording classify failed for transcript {i}: {e}")
            matched = []
        for tag in matched:
            tag_to_indices[tag].append(i)
        if progress:
            progress(i, total)
    return tag_to_indices


def extract_recording_themes(transcripts, tags, client, model):
    """Single-call cohort-level theme extraction. Returns a Markdown bullet list as a string."""
    prompt = _build_themes_prompt(transcripts, tags)
    try:
        resp = _chat_with_retry(
            client,
            model=model,
            messages=[
                {"role": "system", "content": _RECORDING_THEMES_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.3},
        )
        return resp["message"]["content"].strip()
    except Exception as e:
        logger.warning(f"Recording themes extraction failed: {e}")
        return f"_(theme extraction failed: {e})_"


# Auto-gradable Canvas question types we let the LLM emit. Open-ended types
# (essay_question, file_upload_question, short_answer_question, etc.) are
# excluded since they require manual grading.
QUIZ_QUESTION_TYPES = (
    "calculated_question",
    "fill_in_multiple_blanks_question",
    "matching_question",
    "multiple_answers_question",
    "multiple_choice_question",
    "multiple_dropdowns_question",
    "true_false_question",
)

_QUIZ_QUESTION_SYSTEM_PROMPT = (
    "You are an expert university instructor drafting auto-gradable Canvas quiz questions. "
    "Given an instructor's natural-language prompt, produce ONE complete quiz question as a "
    "single JSON object — no prose, no markdown fences, no commentary.\n\n"
    "Pick the question_type that best fits the prompt from this exact list:\n"
    "  - multiple_choice_question  (one correct answer among 4)\n"
    "  - multiple_answers_question (two or more correct answers among 4-6)\n"
    "  - true_false_question       (single correct answer: True or False)\n"
    "  - fill_in_multiple_blanks_question  (question_text contains [blank_id] tokens)\n"
    "  - multiple_dropdowns_question       (question_text contains [dropdown_id] tokens)\n"
    "  - matching_question         (left/right pairs)\n"
    "  - calculated_question       (numeric formula with variables)\n\n"
    "JSON schema (only include fields relevant to the chosen type):\n"
    "{\n"
    "  \"question_type\": \"<one of the types above>\",\n"
    "  \"question_name\": \"<short title>\",\n"
    "  \"question_text\": \"<the question, as plain text or simple HTML>\",\n"
    "  \"answers\": [ ... ]    # see per-type rules below\n"
    "}\n\n"
    "Per-type answers schema:\n"
    "  multiple_choice_question / multiple_answers_question / true_false_question:\n"
    "    [{\"answer_text\": \"...\", \"answer_weight\": 100|0}, ...]  "
    "(weight 100 = correct, 0 = incorrect)\n"
    "  fill_in_multiple_blanks_question:\n"
    "    [{\"blank_id\": \"name\", \"answer_text\": \"...\", \"answer_weight\": 100}, ...] "
    "and question_text MUST contain matching [name] tokens\n"
    "  multiple_dropdowns_question:\n"
    "    [{\"blank_id\": \"name\", \"answer_text\": \"...\", \"answer_weight\": 100|0}, ...] "
    "and question_text MUST contain matching [name] tokens\n"
    "  matching_question:\n"
    "    [{\"answer_match_left\": \"...\", \"answer_match_right\": \"...\"}, ...] "
    "and you may also include \"matching_answer_incorrect_matches\": "
    "\"distractor1\\ndistractor2\" (newline-separated string)\n"
    "  calculated_question:\n"
    "    [] (empty list); also include \"variables\": [{\"name\": \"x\", \"min\": 1, \"max\": 10, "
    "\"scale\": 0}, ...] and \"formulas\": [{\"formula\": \"x*2\"}], plus "
    "\"formula_decimal_places\": 0\n\n"
    "Rules:\n"
    "  - Output ONLY the JSON object — no ```json fences, no leading/trailing text.\n"
    "  - Do NOT include points_possible (the caller fixes points to 1).\n"
    "  - Write content suitable for a college-level course.\n"
    "  - Prefer correctness and completeness over polish — the instructor will refine in Canvas.\n"
    "  - For multiple_choice_question, supply exactly 4 answers with exactly 1 weighted 100.\n"
    "  - For multiple_answers_question, supply 4-6 answers with 2 or more weighted 100.\n"
    "  - For true_false_question, supply exactly 2 answers (\"True\" weighted 100 and \"False\" "
    "weighted 0, or vice-versa).\n"
)


def _summarize_draft_for_prompt(draft):
    """Render a previously-generated draft as a compact summary for the prompt."""
    if not isinstance(draft, dict):
        return ""
    qtype = draft.get("question_type", "?")
    qtext = draft.get("question_text", "")
    parts = [f"  Type: {qtype}", f"  Question: {qtext}"]
    answers = draft.get("answers") or []
    if qtype == "matching_question":
        for a in answers:
            if isinstance(a, dict):
                left = a.get("answer_match_left", "")
                right = a.get("answer_match_right", "")
                parts.append(f"  Match: {left} -> {right}")
    elif qtype == "calculated_question":
        for v in draft.get("variables") or []:
            parts.append(f"  Variable: {v}")
        for f in draft.get("formulas") or []:
            parts.append(f"  Formula: {f}")
    else:
        for a in answers:
            if not isinstance(a, dict):
                continue
            mark = "*" if a.get("answer_weight") == 100 else "-"
            blank = a.get("blank_id")
            label = f"[{blank}] " if blank else ""
            parts.append(f"  {mark} {label}{a.get('answer_text', '')}")
    return "\n".join(parts)


def _build_quiz_question_prompt(user_seed, prior_drafts=None):
    """Wrap the instructor's natural-language seed into the user message.

    If ``prior_drafts`` is non-empty, append a section listing the rejected
    drafts and instructing the model to produce a substantively different
    question — used by the [r]egenerate flow so successive drafts diverge.
    """
    seed = (user_seed or "").strip()
    parts = [f"Instructor prompt: {seed}"]
    if prior_drafts:
        parts.append("")
        parts.append(
            "The instructor REJECTED the following draft(s) on this topic. "
            "Produce a SUBSTANTIVELY DIFFERENT new draft — different scenario, "
            "different numbers/values, different angle, different specific examples, "
            "and ideally a different question_type if the topic supports it. "
            "Do NOT paraphrase, trivially modify, or repeat any of these:"
        )
        for i, draft in enumerate(prior_drafts, start=1):
            summary = _summarize_draft_for_prompt(draft)
            if summary:
                parts.append(f"\nRejected draft {i}:\n{summary}")
    parts.append("")
    parts.append("Produce the JSON object now.")
    return "\n".join(parts)


def _parse_quiz_question(content):
    """Parse the LLM's JSON-only response into a Canvas-shaped question dict, or None.

    Tolerates accidental ```json fences and prose around the object. Validates
    that question_type is in the allowlist and that question_text is non-empty.
    Strips any points_possible the model emitted (the caller forces 1).
    """
    if not content:
        return None

    text = content.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*```\s*$', '', text)
    brace_start = text.find('{')
    brace_end = text.rfind('}')
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        text = text[brace_start:brace_end + 1]

    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        logger.warning(f"Quiz-question JSON parse failed; raw response starts with: {content[:200]!r}")
        return None
    if not isinstance(data, dict):
        return None

    qtype = data.get("question_type")
    if qtype not in QUIZ_QUESTION_TYPES:
        logger.warning(f"Quiz-question rejected: unknown question_type {qtype!r}")
        return None

    qtext = data.get("question_text")
    if not isinstance(qtext, str) or not qtext.strip():
        logger.warning("Quiz-question rejected: missing or empty question_text")
        return None

    name = data.get("question_name")
    if not isinstance(name, str) or not name.strip():
        name = "Generated question"

    answers = data.get("answers")
    if answers is None:
        answers = []
    if not isinstance(answers, list):
        logger.warning(f"Quiz-question rejected: answers is not a list ({type(answers).__name__})")
        return None

    out = dict(data)
    out["question_type"] = qtype
    out["question_name"] = name.strip()
    out["question_text"] = qtext.strip()
    out["answers"] = answers
    out.pop("points_possible", None)
    return out


def generate_quiz_question(user_seed, client=None, model=None, prior_drafts=None):
    """Cloud-LLM call: turn an instructor's natural-language seed into a Canvas question dict.

    When ``prior_drafts`` is provided (a list of previously rejected question
    dicts), the prompt asks for a substantively different draft and the
    sampling temperature is bumped from 0.4 to 0.8 to encourage variety
    across the [r]egenerate loop.

    Returns the validated dict (without points_possible/position — the caller
    stamps those) or None if the model failed or produced an invalid payload.
    """
    if not user_seed or not user_seed.strip():
        return None
    try:
        import ollama  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "The 'ollama' package is required for question generation. Install with: pip install ollama"
        ) from e

    if client is None:
        client = _make_client(cloud=True)
    model = model or DEFAULT_TEXT_MODEL

    prompt = _build_quiz_question_prompt(user_seed, prior_drafts=prior_drafts)
    temperature = 0.8 if prior_drafts else 0.4
    try:
        resp = _chat_with_retry(
            client,
            model=model,
            messages=[
                {"role": "system", "content": _QUIZ_QUESTION_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": temperature},
        )
        return _parse_quiz_question(resp["message"]["content"])
    except Exception as e:
        logger.warning(f"LLM quiz-question generation failed: {e}")
        return None
