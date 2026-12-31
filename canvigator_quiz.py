import time
import random
import logging
import csv
import glob
import requests
import urllib3
import math
import numpy as np
import pandas as pd
import scipy.spatial.distance as distance
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sbn
import os
import re
import html
import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from requests.adapters import HTTPAdapter
from canvigator_utils import today_str, selectCSVFromList, find_latest_csv, spin, spin_done, format_due_date, prompt_for_index
from canvigator_utils import blank_empty_cells, cell_text
from canvigator_assignment import _fetchAudio

logger = logging.getLogger(__name__)


def _parse_points_possible_from_student_analysis(csv_path):
    """Return {question_id: points_possible} parsed from a Canvas student_analysis header.

    Canvas places a numeric points_possible cell immediately after each question-text
    cell (e.g. "10746018: When training...", "1.5"). Pandas mangles duplicate numeric
    headers (".1"/".2" suffixes), so we read the raw header with the csv module.
    """
    with open(csv_path, newline='') as f:
        raw_header = next(csv.reader(f))

    points_possible = {}
    for i, cell in enumerate(raw_header):
        m = re.match(r'^\s*(\d+)\s*:', cell or '')
        if not m or i + 1 >= len(raw_header):
            continue
        try:
            points_possible[int(m.group(1))] = float(raw_header[i + 1])
        except (TypeError, ValueError):
            continue
    return points_possible


def _firstNameForFilename(student_name):
    """Return the student's first name as a filename-safe token.

    Used to inject readable identifiers into reply filenames so the
    instructor can match a recording or drawing to a student at a glance
    without consulting the CSV. Falls back to ``'student'`` when the name
    is missing or whitespace-only; path separators are replaced with
    underscores defensively (Canvas names won't normally contain them).
    """
    if not isinstance(student_name, str):
        student_name = '' if student_name is None else str(student_name)
    tokens = student_name.split()
    if not tokens or tokens[0].lower() == 'nan':
        return 'student'
    return tokens[0].replace('/', '_').replace('\\', '_')


_RESIZABLE_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.gif', '.bmp', '.tiff'}
_MAX_IMAGE_EDGE = 1024  # px; long-edge cap for draw-mode attachments


def _resizeImageInPlace(image_path, max_edge=_MAX_IMAGE_EDGE, jpeg_quality=85):
    """Cap an image's long edge to ``max_edge`` pixels, overwriting in place.

    Phone-camera photos can be 3000+ px on the long edge and several MB on
    disk. Every draw-mode self-consistency pass re-encodes the full image
    and feeds those pixels through gemma4:31b's vision encoder, whose
    latency scales roughly linearly with input size. Down-sampling to
    1024 px keeps hand-drawn diagrams legible while substantially cutting
    per-call inference time. Aspect ratio and format are preserved; a
    no-op when the image is already small enough. Returns True on success
    (including the no-op path); False when Pillow is missing or the file
    can't be opened (caller logs + continues).
    """
    try:
        from PIL import Image
    except ImportError:
        logger.warning(f"Pillow not installed; skipping resize of {image_path.name}.")
        return False
    try:
        with Image.open(str(image_path)) as img:
            img.load()
            fmt = img.format
            if max(img.size) <= max_edge:
                return True
            img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            save_kwargs = {}
            if fmt == 'JPEG':
                save_kwargs = {'quality': jpeg_quality, 'optimize': True}
            elif fmt == 'PNG':
                save_kwargs = {'optimize': True}
            img.save(str(image_path), format=fmt, **save_kwargs)
        return True
    except Exception as e:
        logger.warning(f"Failed to resize {image_path.name}: {e}")
        return False


def _rasterizePdfToPng(pdf_path, png_path, dpi=100):
    """Rasterize page 1 of a PDF to a PNG via PyMuPDF.

    Returns True on success, False on failure (caller logs + skips). Some
    students submit phone-scanner output (Adobe Scan, CamScanner) as PDFs;
    Ollama's Gemma multimodal only accepts PNG/JPEG/WebP/GIF, so the raw
    PDF triggers ``image: unknown format``. Logs a warning if the PDF has
    multiple pages — a single follow-up answer should fit on one page;
    extra pages are dropped. The default DPI is 100 (≈850×1100 px for a
    US Letter page), enough fidelity for hand-drawn diagrams without
    creating a multi-MB intermediate that ``_resizeImageInPlace`` would
    immediately shrink.
    """
    try:
        import pymupdf
    except ImportError:
        logger.warning(
            f"pymupdf not installed; cannot convert {pdf_path.name} to image. "
            "Install with 'pip install pymupdf'."
        )
        return False
    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as e:
        logger.warning(f"Failed to open {pdf_path.name} as PDF: {e}")
        return False
    try:
        if doc.page_count == 0:
            logger.warning(f"{pdf_path.name}: PDF has no pages")
            return False
        if doc.page_count > 1:
            logger.warning(
                f"{pdf_path.name}: PDF has {doc.page_count} pages; rasterizing page 1 only"
            )
        pix = doc.load_page(0).get_pixmap(dpi=dpi)
        pix.save(str(png_path))
        return True
    except Exception as e:
        logger.warning(f"Failed to rasterize {pdf_path.name}: {e}")
        return False
    finally:
        doc.close()


def _hasRecentDryRunManifest(data_path, pattern, max_age_minutes=10):
    """Return True iff a ``*<pattern>_dryrun_*.csv`` mtime is within ``max_age_minutes``.

    The recency anchor for ``--send-all``: forces the instructor to run
    ``--dry-run`` of the same task within the window before bulk-sending,
    which means they've just seen the previews on screen.
    """
    latest = find_latest_csv(data_path, pattern + '_dryrun_')
    if latest is None:
        return False
    cutoff_ts = (datetime.now() - timedelta(minutes=max_age_minutes)).timestamp()
    return latest.stat().st_mtime >= cutoff_ts


def _discardRecentDryRunManifests(data_path, pattern):
    """Delete the dry-run manifests that would let ``--send-all`` skip a fresh, complete preview."""
    while _hasRecentDryRunManifest(data_path, pattern):
        find_latest_csv(data_path, pattern + '_dryrun_').unlink()


def _writeManifestCsv(manifest_df, csv_name, dry_run):
    """Write a send manifest, appending to today's file for real sends.

    Real-send manifests are the audit log of who was messaged and the source of
    conversation_ids for assess-replies, so a second run on the same day must
    not overwrite the first. Dry-run manifests are previews (and the
    ``--send-all`` recency anchor), so they are simply replaced.
    """
    csv_name = Path(csv_name)
    if not dry_run and csv_name.exists():
        try:
            existing = pd.read_csv(csv_name)
        except pd.errors.EmptyDataError:
            existing = None
        if existing is not None and not existing.empty:
            manifest_df = pd.concat([existing, manifest_df], ignore_index=True)
    manifest_df.to_csv(csv_name, index=False)


def _fetchProgressLabel(i, n_total):
    """Label for the submission-fetch spinner: 'student i/total', or just 'student i' once i passes the total.

    The total is the quiz report's student count, which leaves out the Test Student.
    """
    n = i + 1
    if n <= n_total:
        return f"Fetching submissions... student {n}/{n_total}"
    # Pad to the last 'n/total' label so the spinner's carriage-return overwrite leaves no stray characters.
    return f"Fetching submissions... student {n}".ljust(len(f"Fetching submissions... student {n_total}/{n_total}"))


def _normId(value):
    """Normalize an id read back from CSV (int, float, or str) to a digit string; '' when missing."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ''
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value).strip()


def _pickLatestReplyIndex(reply_rows, question_mode):
    """Return the index (into newest-first ``reply_rows``) of the reply to assess.

    That is the newest reply carrying the media the question asks for — audio
    for 'explain', an image attachment for 'draw' — so a later text-only
    message ("thanks!") doesn't hide the student's actual answer. Falls back to
    the newest reply when none carries that media; None when there are no replies.
    """
    if not reply_rows:
        return None
    media_key = 'attachment_path' if question_mode == 'draw' else 'audio_path'
    for i, row in enumerate(reply_rows):
        if row.get(media_key):
            return i
    return 0


def _findRecentSubmissionCsvs(data_path, quiz_prefix, quiz_id, max_age_minutes=10):
    """Return paths to the three submission CSVs if all are recent, else None.

    Looks up the latest dated ``*_all_submissions_*.csv``,
    ``*_all_subs_by_question_*.csv``, and ``*_all_subs_and_events_*.csv`` for
    the given quiz. Returns the tuple ``(submissions, by_q, events)`` only when
    all three exist AND each file's mtime is within ``max_age_minutes``. Pure
    disk inspection — no DataFrame loading or side effects. Lets the
    dry-run-then-real ``send-quiz-reminder`` workflow skip a Canvas refetch.
    """
    prefix_id = f"{quiz_prefix}{quiz_id}"
    paths = (
        find_latest_csv(data_path, f"{prefix_id}_all_submissions_"),
        find_latest_csv(data_path, f"{prefix_id}_all_subs_by_question_"),
        find_latest_csv(data_path, f"{prefix_id}_all_subs_and_events_"),
    )
    if any(p is None for p in paths):
        return None

    cutoff_ts = (datetime.now() - timedelta(minutes=max_age_minutes)).timestamp()
    if not all(p.stat().st_mtime >= cutoff_ts for p in paths):
        return None
    return paths


def _annotate_stats(ax, mean, std):
    """Render a small mean/sd text box in the upper-left of a matplotlib axis."""
    text = f'mean: {_fmt_stat(mean)}\nsd: {_fmt_stat(std)}'
    ax.text(
        0.04, 0.96, text,
        transform=ax.transAxes, va='top', ha='left', fontsize=8,
        bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=2),
    )


def _fmt_stat(x):
    """Format a number with at most 2 decimal places, trimming trailing zeros.

    Returns '—' for None or NaN. Examples: 0.5 → '0.5', 0.123 → '0.12',
    1.0 → '1', 0.0 → '0', None → '—'.
    """
    if x is None:
        return '—'
    try:
        if math.isnan(x):
            return '—'
    except TypeError:
        return '—'
    s = f'{x:.2f}'
    if '.' in s:
        s = s.rstrip('0').rstrip('.')
    return s or '0'


def _scoreHistogramBins(max_pts):
    """Return bin edges for a score histogram with fixed width based on ``max_pts``.

    Width is 0.1 when max_pts ≤ 1.5, 0.2 when ≤ 2.5, 0.5 when > 2.5. Uses
    ``np.linspace`` (not arange) to avoid float-precision issues at the upper
    edge. Falls back to ``10`` (a plain bin count) when ``max_pts`` is missing
    or non-positive.
    """
    if not max_pts or max_pts <= 0:
        return 10
    if max_pts <= 1.5:
        width = 0.1
    elif max_pts <= 2.5:
        width = 0.2
    else:
        width = 0.5
    n_bins = max(1, round(max_pts / width))
    return list(np.linspace(0, max_pts, n_bins + 1))


def _integerAlignedBins(data_by_q):
    """Return integer-aligned bin edges covering 0..ceil(overall_max)+1.

    Used by the timing (1-minute) and blur (1-count) histograms so every
    subplot shares the same x-axis and bar count. Returns ``None`` when
    there is no data across any question.
    """
    all_vals = [v for vals in data_by_q.values() for v in vals]
    if not all_vals:
        return None
    overall_max = max(all_vals)
    return list(range(0, math.ceil(overall_max) + 2))


def _render_missed_bullets(missed_rows, question_info):
    """Render the 'questions you missed' bullet section for one student's most recent attempt.

    `missed_rows` is an iterable of dicts (or a list of DataFrame row dicts) each with
    keys `question_id`, `points`, `points_possible`. `question_info` maps question_id
    (int) to a dict with at least `position` and `keywords`. Returns None if there is
    nothing to render (empty input, or no rows map to known questions).
    """
    rendered = []
    for row in missed_rows:
        qid = row.get('question_id')
        try:
            qid_int = int(qid) if qid is not None else None
        except (TypeError, ValueError):
            qid_int = None
        info = question_info.get(qid_int) if qid_int is not None else None
        if info is None:
            logger.warning(f"No question_info for question_id={qid}; skipping in missed-questions bullet")
            continue
        rendered.append({
            'position': info.get('position', 0),
            'keywords': info.get('keywords') or '',
            'points': row.get('points', 0.0),
            'points_possible': row.get('points_possible', 0.0),
        })

    if not rendered:
        return None

    rendered.sort(key=lambda r: r['position'])
    header = "\n\nThe questions that you missed on this most recent attempt covered the concepts/topics:\n"
    lines = [
        f"• Q{r['position']}: {r['keywords']} ({r['points']:.2f} / {r['points_possible']:.2f} pts)"
        for r in rendered
    ]
    return header + "\n".join(lines)


def _shortCourseLabel(code):
    """Return everything in ``code`` before the second hyphen, or before the second space if no hyphens.

    Hyphen split takes priority. Examples:
      ``CSI-3300-001-12345`` -> ``CSI-3300``
      ``CS-3120-001 - Spring 2026 - CRN: 32093`` -> ``CS-3120``
      ``MATH-101`` -> ``MATH-101``
      ``CS 3120 Spring 2026`` -> ``CS 3120``
      ``MATH101`` -> ``MATH101``
    Whitespace around split tokens is trimmed so the result is always tidy.
    """
    parts = [p.strip() for p in code.split('-') if p.strip()]
    if len(parts) >= 2:
        return '-'.join(parts[:2])
    parts = [p for p in code.split() if p]
    if len(parts) >= 2:
        return ' '.join(parts[:2])
    return code.strip()


def _composeConversationSubject(course_code, quiz_name, suffix, short_code=False):
    """Build a Canvas Conversation subject that includes course identity, quiz, and a per-message suffix.

    By default the course code is compacted to ``<prefix>-<number>-<CRN>`` by
    dropping the middle section component when it's present (Canvas codes
    typically look like ``CSI-3300-001-12345``); shorter codes pass through
    unchanged. When ``short_code=True``, the code is further truncated by
    ``_shortCourseLabel`` to the portion before the second hyphen (or before
    the second space if the code has no hyphens) — used for reminders and
    follow-up question subjects where the CRN/section/term suffix is noise.
    The suffix is the per-message tail (e.g. ``"Q3 Follow-Up"`` or
    ``"Reminder"``). The richer subject lets students/instructors group
    conversations across classes, quizzes, and questions; threads themselves
    are still tracked internally by ``conversation_id``, so subject changes
    are safe.
    """
    code = str(course_code).strip() if course_code else ''
    if short_code:
        course_label = _shortCourseLabel(code) or 'Course'
    else:
        code_parts = [p for p in code.split('-') if p]
        if len(code_parts) == 4:
            code_parts = [code_parts[0], code_parts[1], code_parts[3]]
        course_label = '-'.join(code_parts) if code_parts else 'Course'
    parts = [course_label, str(quiz_name).strip()]
    if suffix and str(suffix).strip():
        parts.append(str(suffix).strip())
    return ' - '.join(parts)


def _composeFollowUpFeedbackMessage(student_name, feedback, result):
    """Build the message body sent by send-follow-up-assessments.

    Wraps the instructor-curated `feedback` text with a friendly greeting
    (using the student's first name) and a closing line that depends on
    `result`: 'pass' gets an encouraging "Nice work!"; anything else (incl.
    'fail', empty, or unknown) gets a gentle nudge to try again.
    """
    name = (student_name or '').strip()
    if ',' in name:
        # Sortable form "Last, First" -> use the part after the comma.
        first_name = name.split(',', 1)[1].strip().split()[0] if name.split(',', 1)[1].strip() else 'there'
    elif name:
        first_name = name.split()[0]
    else:
        first_name = 'there'

    feedback = (feedback or '').strip()
    if (result or '').strip().lower() == 'pass':
        closing = "Nice work!"
    else:
        closing = "Please give it another try when you get a chance."
    return f"Hi {first_name},\n\n{feedback}\n\n{closing}"


def _printAssessmentSummary(results, n_total):
    """Print per-result counts for one assess-replies run and name the rows that need a manual look.

    ``no_media`` rows (no usable recording/image) carry a short draft note;
    ``error`` rows (the model failed on every run) have empty feedback and
    are never sent until the instructor writes some.
    """
    counts = {k: sum(1 for r in results if r['result'] == k) for k in ('pass', 'fail', 'no_media', 'error')}
    print(f"\n  New/updated this run: {len(results)} ({counts['pass']} pass, {counts['fail']} fail, "
          f"{counts['no_media']} no media, {counts['error']} error)")
    for label, key in (("No usable media — check the reply by hand", 'no_media'),
                       ("Model error — grade by hand (feedback left empty)", 'error')):
        names = [str(r.get('student_name', '?')) for r in results if r['result'] == key]
        if names:
            print(f"  {label}: {', '.join(names)}")
    print(f"  Total in assessments file: {n_total}")


def _composeFollowUpMessages(classification, enrolled_map, quiz_name, keywords, position, tail):
    """Build the send-follow-up-question message tuples ``(id, name, body, reason)``.

    ``classification`` maps student_id to 'missed' or 'correct' (latest
    attempt on the original question); the intro differs by status. Students
    missing from ``enrolled_map`` (e.g. dropped) are skipped.
    """
    messages = []
    for student_id, status in classification.items():
        student_name = enrolled_map.get(student_id)
        if student_name is None:
            continue
        first_name = student_name.split()[0]
        if status == 'correct':
            intro = (
                f"Hello {first_name}, nice job on {quiz_name}! Here is a slightly "
                f"more challenging follow-up question corresponding to one that "
                f"you answered correctly — this will be good practice to ensure "
                f"you have mastered the topic ({keywords})"
            )
        else:
            intro = (
                f"Hello {first_name}, based on your recent attempt on {quiz_name}, "
                f"here is a follow-up question to help reinforce your understanding "
                f"of the topic ({keywords})"
            )
        messages.append((student_id, student_name, f"{intro}:\n\n{tail}", f"{status} Q{position}"))
    return messages


def _render_blur_bullets(blurred_question_ids, question_info):
    """Render the 'questions with window focus change' bullet section.

    `blurred_question_ids` is a set (or iterable) of question_id ints that had
    at least one page_blurred event. `question_info` maps question_id (int) to
    a dict with at least `position` and `keywords`. Returns None if there is
    nothing to render.
    """
    rendered = []
    for qid in blurred_question_ids:
        info = question_info.get(qid)
        if info is None:
            logger.warning(f"No question_info for question_id={qid}; skipping in blur bullet")
            continue
        rendered.append({
            'position': info.get('position', 0),
            'keywords': info.get('keywords') or '',
        })

    if not rendered:
        return None

    rendered.sort(key=lambda r: r['position'])
    header = "\n\nThe questions that you changed window focus on covered the concepts/topics:\n"
    lines = [
        f"• Q{r['position']}: {r['keywords']}"
        for r in rendered
    ]
    return header + "\n".join(lines)


def _extract_question_ids(event):
    """Every quiz_question_id in a Canvas question_answered event, as ints, in event_data order, de-duplicated.

    One autosave can carry several questions (the first save of an attempt lists every question), so keeping only
    the first id loses the rest. Entries without a numeric id are skipped; [] when nothing is usable.
    """
    edata = getattr(event, 'event_data', None)
    ids = []
    for entry in edata if isinstance(edata, list) else []:
        if not isinstance(entry, dict):
            continue
        try:
            qid = int(entry.get('quiz_question_id'))
        except (TypeError, ValueError):
            continue
        if qid not in ids:
            ids.append(qid)
    return ids


def _is_blank(value):
    """None, '', [], {} or a dict/list holding only blank values."""
    if value is None or value == '' or value == [] or value == {}:
        return True
    if isinstance(value, dict):
        return all(_is_blank(v) for v in value.values())
    if isinstance(value, list):
        return all(_is_blank(v) for v in value)
    return False


def _is_blank_answer(answer, question_type):
    """Type-aware blank test, following Canvas's answer serializers.

    matching: an unanswered question is [{answer_id, match_id: None}, ...], so blank iff every match_id is empty.
    essay: rich text, so '<p></p>' is blank, i.e. blank iff nothing remains after removing tags and &nbsp;.
    Anything else: the generic test. The answer value itself is never returned or stored.
    """
    qtype = (question_type or '').removesuffix('_question')
    if qtype == 'matching' and isinstance(answer, list) and answer \
            and all(isinstance(x, dict) and 'match_id' in x for x in answer):
        return all(_is_blank(x.get('match_id')) for x in answer)
    if qtype == 'essay' and isinstance(answer, str):
        return not html.unescape(re.sub(r'<[^>]*>', '', answer)).replace('\xa0', ' ').strip()
    return _is_blank(answer)


def _extract_blank_question_ids(event, question_types):
    """The ids (subset of _extract_question_ids, same order) whose answer in this event is blank.

    question_types maps question id -> Canvas question_type (e.g. 'matching_question'). Note: in sandbox tests
    (Student View, Nov 2026) Canvas logged multiple dropdowns, matching and multiple answers with empty keys
    ({"": null}, answer_id "", []), although the answers were saved and graded. For those types "blank" therefore
    describes the log, not necessarily whether the student answered; check grades before reading it as "skipped".
    """
    edata = getattr(event, 'event_data', None)
    blanks = []
    for entry in edata if isinstance(edata, list) else []:
        if not isinstance(entry, dict):
            continue
        try:
            qid = int(entry.get('quiz_question_id'))
        except (TypeError, ValueError):
            continue
        if qid not in blanks and _is_blank_answer(entry.get('answer'), question_types.get(qid)):
            blanks.append(qid)
    return blanks


def _extract_question_id(event):
    """The first quiz_question_id of a question_answered event (int), or None. Kept for the blur/timing report."""
    ids = _extract_question_ids(event)
    return ids[0] if ids else None


EVENT_COLUMNS = ['id', 'attempt', 'event', 'timestamp', 'question_id', 'question_ids', 'blank_question_ids']


def _events_frame(rows):
    """Build the events DataFrame from _event_row rows; question_id stays an integer column with gaps (no '11526075.0' in the CSV)."""
    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    df['question_id'] = df['question_id'].astype('Int64')
    return df


def _event_row(user_id, attempt, event, question_types):
    """One row of the *_all_subs_and_events_* CSV. Question ids are ';'-joined; answer values are never included."""
    answered = event.event_type == 'question_answered'
    ids = _extract_question_ids(event) if answered else []
    blanks = _extract_blank_question_ids(event, question_types) if answered else []
    return {
        'id': user_id,
        'attempt': attempt,
        'event': event.event_type,
        'timestamp': event.created_at,
        'question_id': ids[0] if ids else None,
        'question_ids': ';'.join(map(str, ids)),
        'blank_question_ids': ';'.join(map(str, blanks)),
    }


def _collect_timing_and_blurs(student_events, timing_by_q, blurs_by_q):
    """Walk one student's first-attempt events and accumulate per-question timing and blur counts."""
    prev_time = None
    blur_count = 0

    for evt in student_events:
        if prev_time is None:
            prev_time = evt['timestamp']

        if evt['event'] == 'page_blurred':
            blur_count += 1

        if evt['event'] == 'question_answered':
            qid = evt.get('question_id')
            try:
                qid_str = str(int(float(qid))) if pd.notna(qid) else None
            except (TypeError, ValueError):
                qid_str = None
            if qid_str and qid_str in timing_by_q:
                delta_mins = (evt['timestamp'] - prev_time).total_seconds() / 60.0
                if 0 <= delta_mins < 10:
                    timing_by_q[qid_str].append(delta_mins)
                blurs_by_q[qid_str].append(blur_count)

            prev_time = evt['timestamp']
            blur_count = 0


def _warnMissingRubricsOrExemplars(results):
    """Log one warning naming candidates whose rubric, assessment guide or example answers came back empty.

    A single failed or unparseable model call leaves that candidate's rubric_json,
    assessment_guide or exemplar columns empty while the rest of the run succeeds; the
    grader then has less to go on for that question, so the instructor should know
    before choosing it.
    """
    missing = []
    n_candidates = 0
    seen = {}
    for r in results:
        if not r['open_ended_question']:
            continue
        n_candidates += 1
        seen[r['position']] = seen.get(r['position'], 0) + 1
        try:
            rubric = json.loads(r['rubric_json'])
        except (TypeError, ValueError):
            rubric = {}
        no_rubric = not rubric.get('canonical_answer') and not rubric.get('pass_criteria')
        if no_rubric or not r.get('assessment_guide') or not r['exemplar_pass'] or not r['exemplar_fail']:
            missing.append(f"Q{r['position']} candidate {seen[r['position']]}")
    if missing:
        logger.warning(
            f"{len(missing)} of {n_candidates} candidates {'is' if len(missing) == 1 else 'are'} missing a rubric, "
            f"assessment guide or example answers "
            f"({', '.join(missing)}). Choose another candidate for those questions, re-run, or fill them in by hand."
        )


# Text columns of *_open_ended_*.csv that the grading prompt is built from (open_ended_question itself is not
# one of them: a selected row is expected to have it).
_OPEN_ENDED_TEXT_COLUMNS = ['keywords', 'question_mode', 'assessment_guide', 'rubric_json', 'exemplar_pass',
                            'exemplar_pass_note', 'exemplar_fail', 'exemplar_fail_note', 'original_question_text']


def _dropRowsWithoutQuestionText(df, file_name):
    """Drop the rows of an open-ended CSV that would be used but have no question text.

    Those are the rows with ``selected_question == 1`` (every row, in the old format without that column) whose
    ``open_ended_question`` cell is empty. Used as it was, such a cell (NaN) reached create-follow-up-assignment as
    a question reading "nan" and ended send-follow-up-question in a TypeError. Returns the rows that are left and
    the question ids that were dropped; one warning names those. The tasks then print their usual lines for a
    question with nothing selected, so the warning says that the row counts as not marked.
    """
    text = df['open_ended_question']
    no_text = text.isna() | (text.astype(str).str.strip() == '')
    selected = 'selected_question' in df.columns
    if selected:
        no_text &= df['selected_question'] == 1
    qids = {int(q) for q in df.loc[no_text, 'question_id'].dropna()} if 'question_id' in df.columns else set()
    if qids:
        which = "a row marked selected_question=1" if selected else "the row"
        effect = ("so it is ignored as if it were not marked. Fill in its question or select another candidate."
                  if selected else "so it is ignored.")
        logger.warning(f"{file_name}: question_id(s) {sorted(qids)}: {which} has no question text, {effect}")
    return df[~no_text], qids


def generateOpenEndedQuestions(tagged_csv_path):
    """Generate open-ended questions from a *_questions_w_tags_*.csv.

    For each original quiz question, asks the LLM to classify the follow-up mode
    and produce 3 candidate open-ended questions, then prompts the instructor to
    pick one. The chosen question is saved to a *_open_ended_YYYYMMDD.csv next
    to the input file.
    """
    tagged_csv_path = Path(tagged_csv_path)
    marker = "_questions_w_tags_"
    if marker not in tagged_csv_path.name:
        raise ValueError(
            f"Expected filename containing '{marker}', got: {tagged_csv_path.name}"
        )
    prefix = tagged_csv_path.name.split(marker)[0] + "_"

    df = pd.read_csv(tagged_csv_path)
    if 'keywords' not in df.columns:
        raise RuntimeError(
            f"The file {tagged_csv_path.name} has no 'keywords' column. "
            f"Re-run 'get-quiz-questions --tag' first."
        )
    blank_empty_cells(df, ['keywords'])   # a question that failed tagging: no "Topic keywords: nan" in its prompts

    rows = df.to_dict('records')

    import canvigator_llm
    results = canvigator_llm.generate_open_ended_questions(rows, progress=(spin, spin_done))

    with_candidates = {r['question_id'] for r in results if r['open_ended_question']}
    failed = [f"Q{r.get('position')}" for r in rows if r.get('question_id') not in with_candidates]
    if rows and len(failed) == len(rows):
        raise RuntimeError(
            f"No follow-up candidates were generated for any of the {len(rows)} questions, so nothing was saved. "
            "See the warnings above, then re-run 'generate-follow-up-questions'."
        )
    if failed:
        logger.warning(
            f"{len(failed)} of {len(rows)} questions got no candidates ({', '.join(failed)}); "
            "their rows are empty. Re-run 'generate-follow-up-questions' to retry."
        )
    _warnMissingRubricsOrExemplars(results)

    out_df = pd.DataFrame(results, columns=[
        'selected_question', 'question_id', 'position', 'question_name',
        'keywords', 'question_mode', 'est_difficulty', 'open_ended_question', 'assessment_guide',
        'rubric_json', 'exemplar_pass', 'exemplar_pass_note',
        'exemplar_fail', 'exemplar_fail_note', 'original_question_text',
    ])
    csv_name = tagged_csv_path.parent / f"{prefix}open_ended_{today_str()}.csv"
    out_df.to_csv(csv_name, index=False)
    print(f"\nSaved {len(results)} candidate rows ({len(rows)} original questions x 3) to {csv_name}")
    print(
        "\nNext step: open this CSV and, for each group of 3 candidates sharing a question_id,\n"
        "set `selected_question` = 1 on the one candidate you want to send to students\n"
        "(leave the other two as 0). Then run `send-follow-up-question`."
    )
    logger.info(f"Open-ended questions saved: {csv_name}")


def _sendOrPreviewMessages(messages, subject_str, header_label):
    """Preview the collected messages in dry-run mode and print a summary.

    `header_label` is the one-line context string shown above the previews
    (e.g. "Quiz: <name> (<pts> points possible)" or
    "Course: <code> (consolidated reminder for N quiz(zes))").
    """
    if not messages:
        print("No reminders to send.")
        return

    print("\n=== DRY RUN MODE - No messages will be sent on Canvas ===\n")

    print(header_label)
    print(f"Reminders to send: {len(messages)}\n")

    for student_id, student_name, message_str, reason in messages:
        print(f"  [DRY RUN] To: {student_name} (id: {student_id}, {reason})")
        print(f"            Subject: {subject_str}")
        print(f"            Message: {message_str}\n")

    # Categories may overlap when one consolidated message covers multiple
    # quizzes with different reasons (e.g. "no attempt; page blur"), so the
    # counts are independent — they don't sum to len(messages).
    n_no_attempt = sum(1 for _, _, _, r in messages if 'no attempt' in r)
    n_blur = sum(1 for _, _, _, r in messages if 'page blur' in r)
    n_perfect_clean = sum(1 for _, _, _, r in messages if 'perfect clean' in r)
    n_imperfect = sum(1 for _, _, _, r in messages if 'score ' in r)
    summary_parts = []
    if n_no_attempt:
        summary_parts.append(f"{n_no_attempt} containing no-attempt")
    if n_imperfect:
        summary_parts.append(f"{n_imperfect} containing imperfect-score")
    if n_blur:
        summary_parts.append(f"{n_blur} containing page-blur")
    if n_perfect_clean:
        summary_parts.append(f"{n_perfect_clean} containing perfect-clean")
    if summary_parts:
        print(f"\n{len(messages)} reminder(s) would be sent ({', '.join(summary_parts)}).")
    else:
        print(f"\n{len(messages)} reminder(s) would be sent.")
    logger.info(f"Quiz reminders (dry run) would be sent: {len(messages)}")


def _quizNameFromTitle(title):
    """Return the file-name stem for a quiz title (e.g. 'Quiz 3' -> 'quiz3').

    Lower-cased, spaces become underscores, and 'quiz_3' becomes 'quiz3'. A '/'
    becomes '-' so a title like 'I/O' can't point into a subfolder (such files
    could never be saved); every other character is kept so existing quizzes keep
    the file prefix their earlier files were saved under.
    """
    name = title.lower().replace(" ", "_")
    # Remove underscore between 'quiz' and number so filenames read 'quizX_' not 'quiz_X_'
    name = re.sub(r'^quiz_(\d)', r'quiz\1', name)
    return name.replace("/", "-")


# Set when an interactive send or confirmation was stopped early (Ctrl-C / EOF);
# canvigator.py then exits non-zero instead of printing "Done".
SEND_STOPPED_EARLY = False

# Set when the instructor answered no at a confirmation (e.g. award-bonus); canvigator.py
# then prints "Cancelled" instead of "Done" (exit 0: a deliberate no is a normal outcome).
TASK_CANCELLED = False


def _bonusCommentText(p_bonus, r_bonus, bonus_val):
    """Return the submission comment describing a student's bonus breakdown."""
    comment_parts = []
    if p_bonus > 0:
        comment_parts.append(f"partner bonus = {p_bonus}")
    if r_bonus > 0:
        comment_parts.append(f"retake bonus = {r_bonus}")
    return "Bonus points: " + ", ".join(comment_parts) + f" (total = {bonus_val})"


def _interactiveSend(canvas, messages, subject_str, header_label, send_all=False):
    """Interactively prompt the instructor to send or skip each message.

    Default behavior is SKIP — the message is sent if and only if the user
    types ``y`` (case-insensitive) and presses Enter. Any other input,
    including a bare Enter, skips. With ``send_all=True``, the per-student
    prompt is bypassed and every message is sent. Returns the list of
    messages actually sent as 5-tuples (..., conversation_id). A send that
    Canvas gave no answer to (a timeout or a dropped connection) is not in
    the list: no conversation id came back to record.
    """
    if not messages:
        print("No messages to send!")
        return []

    print(f"\n{header_label}")
    print(f"Messages to review: {len(messages)}")
    if send_all:
        print("--send-all set — sending every message without per-student confirmation.\n")
    else:
        print("For each student, enter 'y' + Enter to send, or just Enter to skip (default).\n")

    global SEND_STOPPED_EARLY
    sent_messages = []
    # done: messages sent, skipped, failed or unconfirmed; unconfirmed: Canvas's answer never (fully) arrived;
    # in_flight: a stop landed during that message's Canvas call
    progress = {'done': 0, 'failed': 0, 'unconfirmed': 0, 'in_flight': 0}
    try:
        _sendEach(canvas, messages, subject_str, send_all, sent_messages, progress)
        # The closing summary is inside the try too: a Ctrl-C while it is written comes after
        # the sends, so it has to return them like a stop in the loop does.
        n_sent = len(sent_messages)
        n_skipped = len(messages) - n_sent - progress['failed'] - progress['unconfirmed']
        failed = f", {progress['failed']} failed" if progress['failed'] else ""
        maybe = f", {progress['unconfirmed']} may have been sent (check Canvas)" if progress['unconfirmed'] else ""
        print(f"\n{n_sent} message(s) sent, {n_skipped} skipped{failed}{maybe}.")
        logger.info(f"Interactive send: {n_sent} sent, {n_skipped} skipped{failed}{maybe}")
    except (KeyboardInterrupt, EOFError):
        SEND_STOPPED_EARLY = True
        # Return what was already sent so the caller still records it; otherwise a
        # re-run would message those students again.
        try:
            n_sent = len(sent_messages)
            n_skipped = progress['done'] - n_sent - progress['failed'] - progress['unconfirmed']
            maybe_sent = progress['unconfirmed'] + progress['in_flight']
            counts = [f"{n_sent} sent", f"{n_skipped} skipped"]
            if progress['failed']:
                counts.append(f"{progress['failed']} failed")
            if maybe_sent:
                counts.append(f"{maybe_sent} may have been sent (check Canvas)")
            counts.append(f"{len(messages) - progress['done'] - progress['in_flight']} not sent")
            saving = " Saving the record of the sent message(s)." if n_sent else ""
            print(f"\n\nStopped early: {', '.join(counts)}.{saving}")
            logger.info(f"Interactive send interrupted: {', '.join(counts)}")   # the line above is the console copy
        except KeyboardInterrupt:
            pass   # a second Ctrl-C, while the stop summary is written: what was sent is still returned
    return sent_messages


def _inFlightStopNotice(student_name, student_id):
    """Return the warning printed when a stop lands during the Canvas call that sends a student's message."""
    return (f"\n  Stopped while sending to {student_name} (id: {student_id}). The message may have "
            "reached Canvas without being recorded: check Canvas before re-running.")


def _deliveryUnconfirmed(error):
    """Return True when a send error leaves open whether Canvas accepted the message.

    That is so when the request went out and Canvas's answer never fully arrived: a timeout
    while waiting for it, or a connection dropped along the way. Canvas can accept the
    message before either happens. A connection that was never made (refused, no network,
    connect timeout) is not such an error: nothing was sent.

    The error does not always say how far the exchange got: a connection reset or stalled
    while it was still being set up (the TLS handshake) looks the same as one dropped after
    the request went out, so it counts as unconfirmed too. That errs toward "check Canvas".
    """
    if isinstance(error, requests.exceptions.ConnectTimeout):
        return False
    if isinstance(error, (requests.exceptions.Timeout, requests.exceptions.ChunkedEncodingError)):
        return True   # no answer in time, or the connection dropped partway through the answer
    if isinstance(error, requests.exceptions.ConnectionError):
        # requests wraps the urllib3 error that caused it: MaxRetryError when no connection was made,
        # ProtocolError when an open connection was dropped, ReadTimeoutError when the answer stalled.
        cause = error.args[0] if error.args else None
        return isinstance(cause, (urllib3.exceptions.ProtocolError, urllib3.exceptions.ReadTimeoutError))
    return False


def _unconfirmedSendNotice(student_name, student_id, error, lead="  -> "):
    """Return the warning printed when Canvas gave no answer to a send, so the message may or may not have gone out."""
    return (f"{lead}No answer from Canvas while sending to {student_name} (id: {student_id}): {error}\n"
            "     The message may have been sent: check Canvas before sending to this student again.")


def _sendEach(canvas, messages, subject_str, send_all, sent_messages, progress):
    """Prompt for and send each message, appending sent ones to ``sent_messages`` as it goes.

    ``progress`` counts the messages finished (``done``: sent, skipped, failed or
    unconfirmed), the failed sends (``failed``), the sends Canvas gave no answer to
    (``unconfirmed``: each may have been sent), and a message whose Canvas call a stop
    interrupted (``in_flight``: it may have been sent), so the summaries can report each
    apart from the messages never reached.
    """
    for i, (student_id, student_name, message_str, reason) in enumerate(messages, 1):
        print(f"--- Student {i}/{len(messages)} ---")
        print(f"  To: {student_name} (id: {student_id}, {reason})")
        print(f"  Subject: {subject_str}")
        print(f"  Message: {message_str}\n")

        if send_all:
            choice = 'y'
        else:
            # Strict 'y' check — N is the default; anything other than 'y' (case-insensitive)
            # skips. This includes 'yes', 'send', 'Y', empty, etc. — only a single 'y' sends.
            choice = input(f"  Send to {student_name}? [y/N]: ").strip().lower()
        if choice == 'y':
            try:
                convos = canvas.create_conversation(
                    [str(student_id)], message_str, subject=subject_str, force_new=True
                )
            except KeyboardInterrupt:
                # The message may have reached Canvas without being recorded.
                progress['in_flight'] = 1
                print(_inFlightStopNotice(student_name, student_id))
                raise
            except Exception as e:
                if _deliveryUnconfirmed(e):
                    # Not a confirmed failure. Count and log before printing, so a stop during the notice
                    # can't report it as not sent and the log still names the student.
                    progress['done'] += 1
                    progress['unconfirmed'] += 1
                    logger.info(f"create_conversation got no answer for student id={student_id}; "
                                f"the message may have been sent: {e}")   # INFO: the notice below is the console copy
                    print(_unconfirmedSendNotice(student_name, student_id, e) + "\n")
                    continue
                print(f"  -> ERROR sending: {e}\n")
                logger.warning(f"create_conversation failed for student id={student_id}: {e}")
                progress['done'] += 1
                progress['failed'] += 1
                continue
            convo_id = convos[0].id if convos else None
            # Record and count before printing, so a stop during the print can't lose a delivered message.
            sent_messages.append((student_id, student_name, message_str, reason, convo_id))
            progress['done'] += 1
            print(f"  -> Sent! (conversation_id={convo_id})\n")
        else:
            progress['done'] += 1
            print("  -> Skipped.\n")


REPORT_POLL_SECONDS = 2.0             # how often to ask Canvas whether the quiz report is ready
REPORT_DEADLINE_SECONDS = 300         # give up waiting for the report after this long
REPORT_REQUEST_TIMEOUT_SECONDS = 30   # one progress request may take at most this long


class QuizReportError(RuntimeError):
    """Canvas could not generate a quiz report (its job ended in 'failed')."""


class _TimeoutHTTPAdapter(HTTPAdapter):
    """HTTPAdapter that applies a default timeout when the caller didn't set one (canvasapi never does)."""

    def __init__(self, timeout, *args, **kwargs):
        self.timeout = timeout
        super().__init__(*args, **kwargs)

    def send(self, request, **kwargs):
        if kwargs.get('timeout') is None:
            kwargs['timeout'] = self.timeout
        return super().send(request, **kwargs)


@contextmanager
def _request_timeout(canvas, seconds):
    """While active, every request canvasapi sends through `canvas` times out after `seconds`.

    canvasapi's requests have no timeout, so one stalled connection used to freeze the report wait forever. The
    session's previous adapters are restored afterwards, so no other API call changes behavior. No-op if the
    session can't be found (e.g. a different canvasapi version).
    """
    session = getattr(getattr(canvas, '_Canvas__requester', None), '_session', None)
    if session is None:
        yield
        return
    saved = list(session.adapters.items())
    adapter = _TimeoutHTTPAdapter(seconds)
    session.mount('https://', adapter)
    session.mount('http://', adapter)
    try:
        yield
    finally:
        session.adapters.clear()
        for prefix, previous in saved:
            session.adapters[prefix] = previous
        adapter.close()


def _wait_for_progress(get_progress, progress_id, poll_s=None, deadline_s=None,
                       sleep=time.sleep, clock=time.monotonic, on_tick=None):
    """Poll a Canvas Progress until it completes and return it.

    - asks every `poll_s` seconds (it used to ask 10 times a second);
    - raises QuizReportError if Canvas reports the job as failed (that used to loop forever);
    - raises TimeoutError after `deadline_s` seconds;
    - retries a progress request that timed out or lost its connection.
    Defaults come from REPORT_POLL_SECONDS / REPORT_DEADLINE_SECONDS when the wait runs, so they can be changed.
    """
    poll_s = REPORT_POLL_SECONDS if poll_s is None else poll_s
    deadline_s = REPORT_DEADLINE_SECONDS if deadline_s is None else deadline_s
    start = clock()
    while True:
        progress = None
        try:
            progress = get_progress(progress_id)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            logger.warning(f"Progress request for quiz report stalled ({e.__class__.__name__}); retrying")
        if progress is not None:
            if progress.workflow_state == 'completed':
                return progress
            if progress.workflow_state == 'failed':
                raise QuizReportError(f"Canvas could not generate the quiz report: {getattr(progress, 'message', None) or 'no reason given'}")
            if on_tick:
                on_tick(progress)
        if clock() - start > deadline_s:
            raise TimeoutError(f"Quiz report not ready after {deadline_s:.0f} s. Try again later: Canvas reuses a "
                               "finished report, so a rerun is usually quick.")
        sleep(poll_s)


class CanvigatorQuiz:
    """A class for one quiz and associated attributes/data."""

    def __init__(self, canvas, canvas_course, canvas_quiz, config, verbose=False, skip_student_data=False):
        """Initialize quiz object by getting all quiz data from Canvas."""
        self.canvas = canvas
        self.canvas_course = canvas_course
        self.canvas_quiz = canvas_quiz
        self.published = canvas_quiz.published
        self.verbose = verbose
        self.config = config
        self.quiz_name = _quizNameFromTitle(self.canvas_quiz.title)
        self.config.modifyQuizPrefix(self.quiz_name + "_")

        self.quiz_df = None
        self.n_students = None
        self.question_stats = None
        self.dist_matrix = None
        self.question_points_possible = {}
        self.quiz_questions = []  # Can later get text for kth question using quiz_question[k].question_text

        if self.verbose:
            print(f"Quiz title: {self.canvas_quiz.title}")

        for i, quest in enumerate(canvas_quiz.get_questions()):
            self.quiz_questions.append(quest)
            if verbose:
                print(f"Question {i}: {quest}")
        self.quiz_question_ids = [str(c.id) for c in self.quiz_questions]
        if self.published and not skip_student_data:
            self.getQuizData()

    def getQuizData(self):
        """Download student_analysis csv quiz report."""
        frame = [0]

        def show(progress):
            self._spin(frame[0], f"Downloading {self.quiz_name} report... {int(progress.completion or 0)}%")
            frame[0] += 1

        # Every Canvas request of the report sequence is time-limited: requesting the report, waiting for it, and
        # fetching it (offline fault injection, 2026-11-10: a stall in create/get_quiz_report still hung forever).
        with _request_timeout(self.canvas, REPORT_REQUEST_TIMEOUT_SECONDS):
            quiz_report_request = self.canvas_quiz.create_report('student_analysis')
            request_id = quiz_report_request.progress_url.split('/')[-1]
            if self.verbose:
                print("type(quiz_report_request) = ", type(quiz_report_request))
                print("quiz_report_request.__dict__ = ", quiz_report_request.__dict__)
            _wait_for_progress(self.canvas.get_progress, request_id, on_tick=show)
            quiz_report = self.canvas_quiz.get_quiz_report(quiz_report_request)
        quiz_csv_url = quiz_report.file['url']
        quiz_csv = requests.get(quiz_csv_url, timeout=60)
        csv_name = self.config.data_path / f"{self.config.quiz_prefix}{self.canvas_quiz.id}_student_analysis_{today_str()}.csv"

        with open(csv_name, 'wb') as f:
            for content in quiz_csv.iter_content(chunk_size=2**20):
                if content:
                    f.write(content)

        self._spin_done(f"Saved: {csv_name.name}")
        logger.info(f"Quiz report downloaded: {self.quiz_name}")

        self.question_points_possible = _parse_points_possible_from_student_analysis(csv_name)

        self.quiz_df = pd.read_csv(csv_name)

        # rename columns to be shorter, cleaner, and with question_id as a column
        for old_col_name in self.quiz_df.columns:
            new_col_name = old_col_name.split(':')[0].replace(' ', '_').replace('.', '_')
            self.quiz_df.rename(columns={old_col_name: new_col_name}, inplace=True)

        for i, col in enumerate(self.quiz_df.columns):
            if col in self.quiz_question_ids:
                next_col = self.quiz_df.columns[i + 1]
                next_col_new_name = col + '_score'
                self.quiz_df.rename(columns={next_col: next_col_new_name}, inplace=True)
                self.quiz_df[next_col_new_name].apply(pd.to_numeric)

        self.n_students = self.quiz_df.shape[0]
        if self.verbose:
            print(f"Number of students who took quiz: {self.n_students}")
        if self.n_students == 0:
            return

        # dictionary w/ question id as key and summary stats for each question
        self.question_stats = dict()
        for q in self.quiz_question_ids:
            score_col = q + '_score'
            self.question_stats[q] = {
                'mean': self.quiz_df[score_col].mean(),
                'var': self.quiz_df[score_col].var(),
                'n_zeros': sum(self.quiz_df[score_col] == 0.0),
                'n_ones': sum(self.quiz_df[score_col] == 1.0),
            }

        if self.verbose:
            for key, val in self.question_stats.items():
                print("key =", key, "->", val)

    def getQuizQuestions(self, tag=False):
        """Save quiz metadata and questions to a CSV file."""
        quiz_id = self.canvas_quiz.id
        assignment_id = getattr(self.canvas_quiz, 'assignment_id', None)

        # Canvas's per-question `position` field is set at creation time and is not
        # reliably updated when questions are reordered or removed, so we ignore it
        # and number questions 1..N in the order Canvas returns them — which is the
        # order students see them. This `position` then flows through to the
        # `*_questions_w_tags_*.csv`, the `*_open_ended_*.csv`, and the
        # student-facing "Q{position}" bullets in send-quiz-reminder.
        fields = ['question_name', 'question_type', 'question_text', 'points_possible']
        rows = []
        for idx, q in enumerate(self.quiz_questions, start=1):
            row = {'quiz_id': quiz_id, 'assignment_id': assignment_id, 'question_id': getattr(q, 'id', None)}
            row['position'] = idx
            row.update({f: getattr(q, f, None) for f in fields})
            row['answers'] = json.dumps(getattr(q, 'answers', []))
            rows.append(row)

        if tag:
            import canvigator_llm
            canvigator_llm.tag_questions(rows, progress=(spin, spin_done))
            untagged = [f"Q{r['position']}" for r in rows if not r.get('keywords')]
            if rows and len(untagged) == len(rows):
                raise RuntimeError(
                    f"Tagging failed for all {len(rows)} questions, so no tagged questions file was saved. "
                    "See the warnings above, then re-run 'get-quiz-questions --tag'."
                )
            if untagged:
                logger.warning(
                    f"{len(untagged)} of {len(rows)} questions got no tags ({', '.join(untagged)}); "
                    "their keywords are empty. Re-run 'get-quiz-questions --tag' to retry."
                )

        columns = ['quiz_id', 'assignment_id', 'question_id', 'position', 'question_name', 'question_type']
        if tag:
            columns.append('keywords')
        columns += ['question_text', 'points_possible', 'answers']
        df = pd.DataFrame(rows, columns=columns)
        suffix = "questions_w_tags" if tag else "questions"
        csv_name = self.config.data_path / f"{self.config.quiz_prefix}{self.canvas_quiz.id}_{suffix}_{today_str()}.csv"
        df.to_csv(csv_name, index=False)
        print(f"Saved {len(rows)} questions to {csv_name}")
        logger.info(f"Quiz questions saved: {csv_name}")

    def _buildMissedBulletsForStudent(self, student_id, subs_by_q_df, question_info):
        """Return the missed-questions bullet section for one student, or None to skip."""
        if subs_by_q_df is None or subs_by_q_df.empty:
            return None
        student_rows = subs_by_q_df[subs_by_q_df['id'] == student_id]
        if student_rows.empty:
            return None
        latest_attempt = student_rows['attempt'].max()
        latest_rows = student_rows[student_rows['attempt'] == latest_attempt]

        missed = []
        for row in latest_rows.to_dict('records'):
            qid = row.get('question_id')
            try:
                qid_int = int(qid) if qid is not None and not pd.isna(qid) else None
            except (TypeError, ValueError):
                qid_int = None
            info = question_info.get(qid_int) if qid_int is not None else None

            # Canvas submission_data doesn't always include points_possible; prefer the
            # canonical value from the questions CSV when available.
            pp_row = row.get('points_possible')
            pp_info = info.get('points_possible') if info else None
            if pp_info is not None:
                pp = pp_info
            elif pp_row is not None and not pd.isna(pp_row):
                pp = pp_row
            else:
                continue

            points = row.get('points')
            if points is None or pd.isna(points):
                continue

            try:
                if float(points) < float(pp):
                    row['points_possible'] = pp
                    missed.append(row)
            except (TypeError, ValueError):
                continue

        if not missed:
            return None
        return _render_missed_bullets(missed, question_info)

    def _buildBlurBulletsForStudent(self, student_id, events_df, question_info):
        """Return the blur-questions bullet section for one student, or None to skip.

        Walks the student's most recent attempt events chronologically and attributes
        each page_blurred event to the next question_answered event. Returns a rendered
        bullet section listing the questions that had at least one blur.
        """
        if events_df is None or events_df.empty:
            return None
        student_events = events_df[events_df['id'] == student_id]
        if student_events.empty:
            return None
        latest_attempt = student_events['attempt'].max()
        attempt_events = student_events[student_events['attempt'] == latest_attempt].sort_values('timestamp')

        blur_pending = False
        blurred_qids = set()
        for evt in attempt_events.to_dict('records'):
            if evt['event'] == 'page_blurred':
                blur_pending = True
            elif evt['event'] == 'question_answered' and blur_pending:
                qid = evt.get('question_id')
                try:
                    qid_int = int(qid) if qid is not None and not pd.isna(qid) else None
                except (TypeError, ValueError):
                    qid_int = None
                if qid_int is not None:
                    blurred_qids.add(qid_int)
                blur_pending = False

        if not blurred_qids:
            return None
        return _render_blur_bullets(blurred_qids, question_info)

    def _loadQuestionInfo(self):
        """Load the latest *_questions_w_tags_*.csv and build a question_id -> info map.

        Raises FileNotFoundError if no tagged questions CSV exists for the quiz,
        meaning `get-quiz-questions --tag` has not been run yet.
        """
        file_prefix = f"{self.config.quiz_prefix}{self.canvas_quiz.id}_"
        tagged_pattern = file_prefix + "questions_w_tags_"

        latest_file = find_latest_csv(self.config.data_path, tagged_pattern)
        if latest_file is None:
            raise FileNotFoundError(
                f"No *_questions_w_tags_*.csv found for quiz '{self.quiz_name}'. "
                f"Run 'python canvigator.py --crn <CRN> --tag get-quiz-questions' first."
            )
        print(f"  Using question data from: {latest_file.name}")
        dc_df = pd.read_csv(latest_file)

        if 'keywords' not in dc_df.columns:
            raise RuntimeError(
                f"The file {latest_file.name} has no 'keywords' column. "
                f"Re-run 'get-quiz-questions --tag' first."
            )

        question_info = {}
        for idx, (_, row) in enumerate(dc_df.iterrows(), start=1):
            qid = row.get('question_id')
            if pd.isna(qid):
                continue
            pp = row.get('points_possible')
            question_info[int(qid)] = {
                'position': int(row['position']) if pd.notna(row.get('position')) else idx,
                'keywords': row.get('keywords') if pd.notna(row.get('keywords')) else '',
                'question_name': row.get('question_name') if pd.notna(row.get('question_name')) else '',
                'points_possible': float(pp) if pd.notna(pp) else None,
            }
        return question_info

    def _buildQuizScores(self):
        """Build a dict mapping student_id -> score from the student_analysis report."""
        quiz_scores = {}
        if self.quiz_df is not None and self.n_students is not None and self.n_students > 0:
            for _, row in self.quiz_df.iterrows():
                student_id = row['id']
                score = row['score']
                if pd.notna(score):
                    quiz_scores[student_id] = score
        return quiz_scores

    def _classifyStudentForQuiz(self, student_id, quiz_scores, points_possible,
                                subs_by_q_df, events_df, question_info):
        """Classify a student's state for one quiz. Returns ``(reason, bullets_or_None)``.

        ``reason`` is one of: ``'no attempt'``, ``f'score {score}/{points_possible}'``,
        ``'page blur'``, or ``'perfect clean'`` (perfect score with no
        page-blur events on the latest attempt — encourages retake while the
        quiz is still open).
        """
        if student_id not in quiz_scores:
            return ('no attempt', None)

        score = quiz_scores[student_id]
        if score < points_possible:
            bullets = self._buildMissedBulletsForStudent(student_id, subs_by_q_df, question_info)
            return (f"score {score}/{points_possible}", bullets)

        blur_bullets = self._buildBlurBulletsForStudent(student_id, events_df, question_info)
        if blur_bullets:
            return ('page blur', blur_bullets)
        return ('perfect clean', None)

    def sendQuizReminders(self, dry_run=False, send_all=False):
        """Send reminder messages to students who haven't taken the quiz, haven't achieved a perfect score, or had page blur events.

        With ``send_all=True``, the per-student ``[y/N]`` prompt is bypassed,
        but the task refuses unless a ``--dry-run`` of the same task ran in
        the last 10 minutes (verified via ``_hasRecentDryRunManifest``).
        """
        if send_all:
            pattern = f"{self.config.quiz_prefix}{self.canvas_quiz.id}_reminder_sent"
            if not _hasRecentDryRunManifest(self.config.data_path, pattern):
                raise RuntimeError(
                    "--send-all requires a fresh --dry-run of send-quiz-reminder "
                    "for this quiz within the last 10 minutes; none found."
                )
        quiz_name = self.canvas_quiz.title
        points_possible = self.canvas_quiz.points_possible

        # Prerequisite: a *_questions_w_tags_*.csv must exist for this quiz.
        # Fail fast with a clear instruction if not.
        question_info = self._loadQuestionInfo()

        # Refresh submission data, reusing CSVs from a recent run when present
        # (the dry-run-then-real workflow re-runs minutes apart).
        if not self._tryLoadRecentSubmissions():
            print("\nFetching latest submissions for missed-question details...")
            self.getAllSubmissionsAndEvents()
        subs_by_q_df = self.all_subs_by_question
        events_df = self.all_subs_and_events

        quiz_scores = self._buildQuizScores()
        enrolled = self.canvas_course.students

        no_attempt_template = (
            "You have not yet attempted {quiz_name}. Be sure to make an attempt soon "
            "to help stay on top of the content in this course. And remember, the best "
            "way to use the quiz as a learning tool is to try to answer the questions "
            "without going to outside references or AI tools. Trying to answer on your "
            "own, even if it feels like a struggle, is the best way to help learn this "
            "material. Good luck!"
        )

        imperfect_template = (
            "Nice work on attempting {quiz_name}, but you don't yet have a perfect "
            "score. Be sure to try it again soon to earn a perfect score. And remember, "
            "quizzes are most effective as learning tools when you try to answer the "
            "questions on your own without using any other resources. Learning happens best "
            "when it feels challenging to recall concepts and ideas, so embrace the struggle."
            " Good luck!"
        )

        blur_template = (
            "Nice work on earning a perfect score on {quiz_name}! However, it looks "
            "like you may have left the quiz window at some point during your most recent "
            "attempt. Remember, quizzes are most effective as learning tools when you try "
            "to answer the questions on your own without using any other resources. Learning "
            "happens best when it feels challenging to recall concepts and ideas, so embrace "
            "the struggle."
        )

        perfect_clean_template = (
            "Nice work on earning a perfect score on {quiz_name} and not needing to "
            "change window focus even once! This quiz isn't due until {due_date} though, "
            "so it's not a bad idea to take it once more to see if you're still able to "
            "answer without any external assistance."
        )

        note_str = (
            "\n\nNOTE: This is an auto-generated message that is currently being tested to see "
            "whether it helps encourage students to (re)take a quiz, so please let me know if "
            "you have any questions, concerns, or suggestions about it."
        )

        subject_str = _composeConversationSubject(
            self.canvas_course.canvas_course.course_code,
            quiz_name,
            "Reminder",
            short_code=True,
        )
        messages = []

        for student in enrolled:
            student_id = student['id']
            student_name = student['name']
            first_name = student_name.split()[0]

            classification = self._classifyStudentForQuiz(
                student_id, quiz_scores, points_possible, subs_by_q_df, events_df, question_info,
            )
            if classification is None:
                continue
            reason, bullets = classification

            if reason == 'no attempt':
                reminder = no_attempt_template.format(quiz_name=quiz_name)
            elif reason == 'page blur':
                reminder = blur_template.format(quiz_name=quiz_name) + (bullets or '')
            elif reason == 'perfect clean':
                due_date = format_due_date(getattr(self.canvas_quiz, 'due_at', None))
                reminder = perfect_clean_template.format(quiz_name=quiz_name, due_date=due_date)
            else:
                reminder = imperfect_template.format(quiz_name=quiz_name)
                if bullets:
                    reminder = reminder + bullets

            message_str = f"Hello {first_name}, {reminder}{note_str}"
            messages.append((student_id, student_name, message_str, reason))

        if dry_run:
            self._sendOrPreviewMessages(messages, subject_str, quiz_name, points_possible)
            self._saveReminderManifest(messages, subject_str, dry_run)
        else:
            sent_messages = self._interactiveSend(messages, subject_str, quiz_name, points_possible, send_all=send_all)
            if sent_messages:
                self._saveReminderManifest(sent_messages, subject_str, dry_run)

    def _sendOrPreviewMessages(self, messages, subject_str, quiz_name, points_possible):
        """Preview the collected messages in dry-run mode (single-quiz path).

        Thin wrapper around the module-level ``_sendOrPreviewMessages`` that
        builds the per-quiz header label.
        """
        header_label = f"Quiz: {quiz_name} ({points_possible} points possible)"
        _sendOrPreviewMessages(messages, subject_str, header_label)

    def sendFollowUpQuestions(self, dry_run=False, send_all=False):
        """Send the instructor-selected open-ended follow-up question to every student who attempted the quiz.

        With ``send_all=True``, the per-student ``[y/N]`` prompt is bypassed,
        but the task refuses unless a ``--dry-run`` of the same task ran in
        the last 10 minutes (verified via ``_hasRecentDryRunManifest``).

        Sends the row in the *_open_ended_*.csv with `selected_question == 1`
        (the instructor curates the choice offline); when several questions are
        selected, the instructor is asked which one to send. Every student who
        has at least one attempt receives the follow-up — the message wording
        differs based on whether their latest attempt got the corresponding
        original question right or wrong, and that status is logged in the
        manifest. Students who already received this follow-up in an earlier
        real send are skipped. Requires that get-quiz-questions --tag and
        generate-follow-up-questions have both been run for this quiz.
        Auto-refreshes submission data to pick up recent attempts.
        """
        if send_all:
            pattern = f"{self.config.quiz_prefix}{self.canvas_quiz.id}_followup_sent"
            if not _hasRecentDryRunManifest(self.config.data_path, pattern):
                raise RuntimeError(
                    "--send-all requires a fresh --dry-run of send-follow-up-question "
                    "for this quiz within the last 10 minutes; none found."
                )
        quiz_name = self.canvas_quiz.title

        # Load question metadata (from *_questions_w_tags_*.csv)
        question_info = self._loadQuestionInfo()

        # Load the open-ended questions CSV — already filtered to selected_question=1 rows
        open_ended_rows = self._loadOpenEndedQuestions()
        if not open_ended_rows:
            print("No `selected_question=1` rows found in the open-ended CSV.")
            print("Edit the CSV to mark exactly one row per group (or at least one row overall) and re-run.")
            return

        # Instructor curates the choice via the CSV; ask when more than one is selected.
        selected_qid = self._chooseFollowUpQuestion(open_ended_rows, question_info)
        oe_row = open_ended_rows[selected_qid]

        info = question_info.get(selected_qid)
        if info is None:
            print(f"Question {selected_qid} from open-ended CSV not found in questions metadata — re-run 'get-quiz-questions --tag'.")
            return
        position = info['position']
        keywords = info['keywords']

        question_mode = oe_row.get('question_mode', 'explain')
        open_ended_text = oe_row['open_ended_question']

        # One delivery method per question: both share the assessments CSV, keyed by (student, question).
        from canvigator_followup import _loadManifest
        manifest = _loadManifest(self)
        if (manifest['question_id'].astype(int) == int(selected_qid)).any():
            print(f"\nQ{position} already has a follow-up assignment (create-follow-up-assignment).")
            print("Use one delivery method per follow-up question; nothing was sent.")
            return

        print(f"\nSelected follow-up: Q{position} — {keywords}")
        print(f"  Mode: {question_mode}")
        print(f"  Follow-up: {open_ended_text[:120]}{'...' if len(open_ended_text) > 120 else ''}")

        # Refresh submission data so the recipient list reflects the latest attempts,
        # reusing CSVs from a recent run when present (e.g. send-quiz-reminder a few minutes ago).
        if not self._tryLoadRecentSubmissions():
            print("\nFetching latest submissions to identify students who missed this question...")
            self.getAllSubmissionsAndEvents()
        subs_by_q_df = self.all_subs_by_question

        if subs_by_q_df is None or subs_by_q_df.empty:
            print("No submission data available — cannot determine recipients.")
            return

        # Classify every attempter as 'missed' or 'correct' on this question
        classification = self._classifyStudentsByQuestionResult(selected_qid, subs_by_q_df, question_info)

        if not classification:
            print("No students have attempted this quiz yet — no follow-up to send.")
            return

        classification = self._dropStudentsAlreadySent(classification, selected_qid)
        if not classification:
            print("Every attempter has already received this follow-up — nothing new to send.")
            return

        n_missed = sum(1 for v in classification.values() if v == 'missed')
        n_correct = sum(1 for v in classification.values() if v == 'correct')
        print(f"  Sending follow-up to {len(classification)} students ({n_correct} correct, {n_missed} missed).")

        # Compose messages
        if question_mode == 'draw':
            instructions = (
                "Please draw your answer on paper (or a tablet) and reply to this "
                "message with a photo of your drawing attached using the attachment "
                "button (the paperclip icon)."
            )
        else:
            instructions = (
                "Please reply to this message with a voice recording explaining "
                "your answer. You can use the microphone button in the Canvas "
                "message editor to record your response."
            )

        subject_str = _composeConversationSubject(
            self.canvas_course.canvas_course.course_code,
            quiz_name,
            f"Q{position} Follow-Up",
            short_code=True,
        )
        enrolled = self.canvas_course.students
        enrolled_map = {s['id']: s['name'] for s in enrolled}

        tail = (
            f"{open_ended_text}\n\n"
            f"{instructions}\n\n"
            f"You can reply as many times as you'd like — only your most recent "
            f"response will be assessed.\n\n"
            f"NOTE: This is an auto-generated message, please let me know if you "
            f"have any questions/concerns/suggestions about it."
        )

        messages = _composeFollowUpMessages(classification, enrolled_map, quiz_name, keywords, position, tail)

        manifest_kwargs = dict(status_by_student=classification, open_ended_question=open_ended_text)
        if dry_run:
            self._sendOrPreviewMessages(messages, subject_str, quiz_name, self.canvas_quiz.points_possible)
            self._saveFollowUpManifest(messages, selected_qid, question_mode, subject_str, dry_run, **manifest_kwargs)
        else:
            sent_messages = self._interactiveSend(messages, subject_str, quiz_name, self.canvas_quiz.points_possible, send_all=send_all)
            if sent_messages:
                self._saveFollowUpManifest(sent_messages, selected_qid, question_mode, subject_str, dry_run, **manifest_kwargs)

    def _chooseFollowUpQuestion(self, open_ended_rows, question_info):
        """Return the question_id of the selected follow-up to send.

        With one selected question, that one. With several (one per question
        group, as generate-follow-up-questions suggests), list them in quiz
        order and ask — so earlier selections can stay marked, which
        assess-replies needs in order to find their rubrics later.
        """
        qids = sorted(open_ended_rows, key=lambda q: question_info.get(q, {}).get('position', 0))
        if len(qids) == 1:
            return qids[0]
        print("\nMore than one follow-up question is selected in the open-ended CSV:")
        for i, qid in enumerate(qids, start=1):
            info = question_info.get(qid, {})
            mode = open_ended_rows[qid].get('question_mode')
            mode = mode if isinstance(mode, str) else ''
            print(f"[ {i} ] Q{info.get('position', '?')} — {info.get('keywords', '')} ({mode})")
        idx = prompt_for_index("\nSelect the follow-up to send (using index in '[ ]'): ", len(qids) - 1)
        return qids[idx]

    def _dropStudentsAlreadySent(self, classification, question_id):
        """Remove students who already received this question's follow-up in a real send."""
        try:
            manifest = self._loadFollowUpManifest()
        except FileNotFoundError:
            return classification
        prior = manifest[manifest['question_id'].astype(int) == int(question_id)]
        already = set(prior['student_id'].astype(int))
        kept = {sid: status for sid, status in classification.items() if int(sid) not in already}
        n_skipped = len(classification) - len(kept)
        if n_skipped:
            print(f"  Skipping {n_skipped} student(s) who already received this follow-up.")
        return kept

    def _interactiveSend(self, messages, subject_str, quiz_name, points_possible, send_all=False):
        """Interactively prompt for send/skip per message (single-quiz path).

        Thin wrapper around the module-level ``_interactiveSend`` that builds
        the per-quiz header label and threads ``self.canvas`` through.
        """
        header_label = f"Quiz: {quiz_name} ({points_possible} points possible)"
        return _interactiveSend(self.canvas, messages, subject_str, header_label, send_all=send_all)

    def _classifyStudentsByQuestionResult(self, question_id, subs_by_q_df, question_info):
        """Return ``{student_id: 'missed' | 'correct'}`` for every student who attempted the quiz.

        Classification is by the student's **latest** attempt on the given question:
        ``'missed'`` if ``points < points_possible``, ``'correct'`` otherwise.
        Students with no attempts are absent from the result entirely (the
        follow-up question presupposes they saw the original).
        """
        pp = question_info.get(question_id, {}).get('points_possible')
        if pp is None:
            return {}

        max_attempt_per_student = subs_by_q_df.groupby('id')['attempt'].transform('max')
        latest_attempts = subs_by_q_df[subs_by_q_df['attempt'] == max_attempt_per_student]
        q_rows = latest_attempts[latest_attempts['question_id'] == question_id]

        result = {}
        for _, row in q_rows.iterrows():
            points = row.get('points')
            if points is None or pd.isna(points):
                continue
            result[row['id']] = 'missed' if float(points) < float(pp) else 'correct'
        return result

    def _loadOpenEndedQuestions(self):
        """Load the latest *_open_ended_*.csv and return a dict keyed by question_id.

        Raises FileNotFoundError if no open-ended CSV exists for the quiz.
        """
        file_prefix = f"{self.config.quiz_prefix}{self.canvas_quiz.id}_"
        oe_pattern = file_prefix + "open_ended_"

        latest_file = find_latest_csv(self.config.data_path, oe_pattern)
        if latest_file is None:
            raise FileNotFoundError(
                f"No *_open_ended_*.csv found for quiz '{self.quiz_name}'. "
                f"Run 'python canvigator.py generate-follow-up-questions' first."
            )
        print(f"  Using open-ended questions from: {latest_file.name}")

        df = pd.read_csv(latest_file)
        if 'open_ended_question' not in df.columns:
            raise RuntimeError(
                f"The file {latest_file.name} has no 'open_ended_question' column. "
                f"Re-run 'generate-follow-up-questions'."
            )
        # A candidate can lack a guide, a rubric or an example (generation warns about those): the grading
        # prompt then leaves that part out instead of giving the model "nan" for it.
        blank_empty_cells(df, _OPEN_ENDED_TEXT_COLUMNS)
        # An empty mode means 'explain' for every task that reads the row. Left empty, send-follow-up-question
        # recorded it that way, and the reply was then graded as a drawing.
        if 'question_mode' in df.columns:
            df.loc[df['question_mode'].astype(str).str.strip() == '', 'question_mode'] = 'explain'
        df, no_text_qids = _dropRowsWithoutQuestionText(df, latest_file.name)

        if 'selected_question' in df.columns:
            selected = df[df['selected_question'] == 1]
            all_qids = {int(q) for q in df['question_id'].dropna().unique()}
            chosen_qids = {int(q) for q in selected['question_id'].dropna().unique()}
            missing = all_qids - chosen_qids - no_text_qids   # those already have their own warning
            if missing:
                logger.warning(
                    f"{latest_file.name}: no `selected_question` row marked for question_id(s) "
                    f"{sorted(missing)} — they will be skipped."
                )
            dup_qids = selected['question_id'].value_counts()
            dup_qids = [int(q) for q, c in dup_qids.items() if c > 1]
            if dup_qids:
                logger.warning(
                    f"{latest_file.name}: multiple `selected_question=1` rows for question_id(s) "
                    f"{sorted(dup_qids)} — the first of each will be used."
                )
            rows_by_qid = {}
            for _, row in selected.iterrows():
                qid = row.get('question_id')
                if pd.notna(qid):
                    qid_int = int(qid)
                    if qid_int not in rows_by_qid:
                        rows_by_qid[qid_int] = row.to_dict()
            return rows_by_qid

        # Legacy format: one row per question_id, no selected_question column.
        rows_by_qid = {}
        for _, row in df.iterrows():
            qid = row.get('question_id')
            if pd.notna(qid):
                rows_by_qid[int(qid)] = row.to_dict()
        return rows_by_qid

    def _saveFollowUpManifest(self, messages, question_id, question_mode, subject_str, dry_run,
                              status_by_student=None, open_ended_question=''):
        """Save a CSV manifest of follow-up messages sent (or previewed in dry-run).

        Real sends populate ``conversation_id`` from the Canvas response; dry-run
        rows leave it empty (assess-replies skips dry-run manifests). ``status``
        records whether each student had missed or answered the original
        question at send time, and ``open_ended_question`` the text actually
        sent — both are study data. Real sends append to today's file.
        """
        status_by_student = status_by_student or {}
        sent_at = datetime.now(timezone.utc).isoformat()
        manifest_rows = []
        for entry in messages:
            # Real sends are 5-tuples (..., convo_id); dry-run previews are 4-tuples.
            if len(entry) == 5:
                student_id, student_name, _, reason, convo_id = entry
            else:
                student_id, student_name, _, reason = entry
                convo_id = None
            manifest_rows.append({
                'student_id': student_id,
                'student_name': student_name,
                'question_id': question_id,
                'question_mode': question_mode,
                'status': status_by_student.get(student_id, ''),
                'conversation_id': convo_id,
                'conversation_subject': subject_str,
                'open_ended_question': open_ended_question,
                'sent_at': sent_at,
            })

        manifest_df = pd.DataFrame(manifest_rows)
        suffix = "_dryrun" if dry_run else ""
        csv_name = self.config.data_path / (
            f"{self.config.quiz_prefix}{self.canvas_quiz.id}_followup_sent{suffix}_{today_str()}.csv"
        )
        _writeManifestCsv(manifest_df, csv_name, dry_run)
        print(f"  Manifest saved: {csv_name.name}")
        logger.info(f"Follow-up manifest saved: {csv_name}")

    def _saveReminderManifest(self, messages, subject_str, dry_run):
        """Save a CSV audit log of quiz-reminder messages sent (or previewed in dry-run).

        Reminders have no downstream task that consumes the manifest (students
        don't reply to a reminder), so this is purely an audit trail — useful
        for confirming who was nudged on which day and which Canvas thread
        carries the message. Real sends append to today's file.
        """
        sent_at = datetime.now(timezone.utc).isoformat()
        manifest_rows = []
        for entry in messages:
            # Real sends are 5-tuples (..., convo_id); dry-run previews are 4-tuples.
            if len(entry) == 5:
                student_id, student_name, _, reason, convo_id = entry
            else:
                student_id, student_name, _, reason = entry
                convo_id = None
            manifest_rows.append({
                'student_id': student_id,
                'student_name': student_name,
                'reason': reason,
                'conversation_id': convo_id,
                'conversation_subject': subject_str,
                'sent_at': sent_at,
            })

        manifest_df = pd.DataFrame(manifest_rows)
        suffix = "_dryrun" if dry_run else ""
        csv_name = self.config.data_path / (
            f"{self.config.quiz_prefix}{self.canvas_quiz.id}_reminder_sent{suffix}_{today_str()}.csv"
        )
        _writeManifestCsv(manifest_df, csv_name, dry_run)
        print(f"  Manifest saved: {csv_name.name}")
        logger.info(f"Reminder manifest saved: {csv_name}")

    # Canonical column order for the followup_replies CSV. Passed explicitly to
    # pd.DataFrame so the file always carries a header row — even when no student
    # has replied yet — so the downstream re-read in _loadFollowUpReplies can't
    # hit pandas' EmptyDataError on a column-less file.
    REPLIES_COLUMNS = [
        'student_id', 'student_name', 'question_id', 'question_mode',
        'conversation_id', 'message_id', 'reply_text', 'has_attachment',
        'attachment_path', 'has_audio', 'audio_path', 'replied_at', 'latest',
    ]

    def getFollowUpReplies(self, reply_window_days=5):
        """Retrieve student replies to follow-up questions from Canvas conversations.

        Loads every followup_sent manifest CSV for the quiz to know which
        conversations to look for, then uses the Canvas conversations API to
        fetch each thread and extract student replies (text, audio, image
        attachments). Downloads media to a replies/ subdirectory. Outputs a
        followup_replies CSV.
        """
        manifest = self._loadFollowUpManifest()
        now = datetime.now(timezone.utc)

        print(f"\nFetching follow-up replies (window: {reply_window_days} days per send)")

        # Get the instructor's user ID to filter out instructor messages
        instructor_id = self.canvas.get_current_user().id

        # Ensure the replies directory exists
        replies_dir = self.config.data_path / "replies"
        replies_dir.mkdir(exist_ok=True)

        # Iterate the manifest and fetch each conversation directly by its ID,
        # which was captured at send time. This replaces the older approach of
        # scanning the instructor's sent folder by subject — that scan proved
        # unreliable when Canvas paginated or filtered recent conversations.
        all_replies = []
        n_with_reply = 0
        file_prefix = f"{self.config.quiz_prefix}{self.canvas_quiz.id}_"

        print(f"  Fetching {len(manifest)} conversation(s) by ID...")
        for _, mrow in manifest.iterrows():
            send_replies = self._fetchRepliesForSend(
                mrow, instructor_id, now, reply_window_days, file_prefix, replies_dir
            )
            if send_replies:
                n_with_reply += 1
                all_replies.extend(send_replies)

        # Save the replies CSV (explicit columns so an empty all_replies still
        # writes a header row rather than a column-less file that would crash
        # the re-read in _loadFollowUpReplies with EmptyDataError).
        replies_df = pd.DataFrame(all_replies, columns=self.REPLIES_COLUMNS)
        csv_name = self.config.data_path / f"{file_prefix}followup_replies_{today_str()}.csv"
        replies_df.to_csv(csv_name, index=False)

        # Print summary (one manifest row = one follow-up sent to one student)
        n_expected = len(manifest)
        print(f"\n  Follow-ups sent: {n_expected}")
        print(f"  Replied: {n_with_reply}")
        print(f"  No reply: {n_expected - n_with_reply}")
        print(f"  Total reply messages: {len(all_replies)}")
        n_attachments = sum(1 for r in all_replies if r['has_attachment'])
        n_audio = sum(1 for r in all_replies if r['has_audio'])
        if n_attachments:
            print(f"  Image attachments downloaded: {n_attachments}")
        if n_audio:
            print(f"  Audio recordings downloaded: {n_audio}")
        print(f"  Replies saved: {csv_name.name}")
        logger.info(f"Follow-up replies saved: {csv_name}")

    def _loadFollowUpManifest(self):
        """Load every real-send *_followup_sent_*.csv manifest for the quiz as one frame.

        Follow-ups for a quiz may go out over several days (and for more than
        one question), so every non-dryrun manifest is read and rows are
        de-duplicated on conversation_id. Raises FileNotFoundError if no
        manifest exists for the quiz.
        """
        file_prefix = f"{self.config.quiz_prefix}{self.canvas_quiz.id}_"
        files = sorted(
            f for f in self.config.data_path.glob(glob.escape(file_prefix) + "followup_sent_*.csv")
            if '_dryrun_' not in f.name
        )
        if not files:
            raise FileNotFoundError(
                f"No *_followup_sent_*.csv found for quiz '{self.quiz_name}'. "
                f"Run 'send-follow-up-question' first."
            )

        required_cols = {'student_id', 'student_name', 'question_id', 'question_mode',
                         'conversation_id', 'conversation_subject', 'sent_at'}
        frames = []
        for f in files:
            df = pd.read_csv(f)
            missing = required_cols - set(df.columns)
            if missing:
                raise RuntimeError(f"Manifest {f.name} is missing columns: {missing}")
            frames.append(df)
        manifest = pd.concat(frames, ignore_index=True)
        has_convo = manifest['conversation_id'].notna()
        return pd.concat(
            [manifest[has_convo].drop_duplicates('conversation_id'), manifest[~has_convo]],
            ignore_index=True,
        )

    def _fetchRepliesForSend(self, mrow, instructor_id, now, reply_window_days, file_prefix, replies_dir):
        """Fetch one follow-up conversation and return its student replies as REPLIES_COLUMNS dicts.

        ``mrow`` is one manifest row. Media for every reply is downloaded to a
        per-message filename, and exactly one reply is flagged ``latest`` (see
        ``_pickLatestReplyIndex``). Returns [] when the row has no
        conversation_id, the fetch fails, or the student hasn't replied.
        """
        student_id = int(mrow['student_id'])
        student_name = mrow['student_name']
        question_id = int(mrow['question_id'])
        question_mode = mrow['question_mode']
        sent_at = datetime.fromisoformat(str(mrow['sent_at']).replace('Z', '+00:00'))
        cutoff = sent_at + timedelta(days=reply_window_days)
        if now < cutoff:
            remaining = cutoff - now
            logger.info(f"Reply window for {student_name} still open — "
                        f"{remaining.days}d {remaining.seconds // 3600}h remaining")
        convo_id_raw = mrow.get('conversation_id')
        if pd.isna(convo_id_raw):
            logger.warning(
                f"Manifest row for {student_name} (id={student_id}) has no "
                f"conversation_id — skipping (re-send the follow-up to capture one)."
            )
            return []
        convo_id = int(convo_id_raw)
        try:
            convo = self.canvas.get_conversation(convo_id, auto_mark_as_read=False)
        except Exception as e:
            logger.warning(f"get_conversation({convo_id}) failed for {student_name}: {e}")
            return []

        student_replies = self._extractStudentReplies(
            getattr(convo, 'messages', []), instructor_id, sent_at, cutoff
        )
        rows = []
        for msg in student_replies:  # newest-first from Canvas
            attachment_path, audio_path = self._downloadReplyMedia(
                msg, student_id, student_name, question_id, file_prefix, replies_dir
            )
            rows.append({
                'student_id': student_id,
                'student_name': student_name,
                'question_id': question_id,
                'question_mode': question_mode,
                'conversation_id': convo_id,
                'message_id': msg.get('id', ''),
                'reply_text': msg.get('body', ''),
                'has_attachment': bool(attachment_path),
                'attachment_path': attachment_path or '',
                'has_audio': bool(audio_path),
                'audio_path': audio_path or '',
                'replied_at': msg.get('created_at', ''),
                'latest': False,
            })
        latest_idx = _pickLatestReplyIndex(rows, question_mode)
        if latest_idx is not None:
            rows[latest_idx]['latest'] = True
        return rows

    def _extractStudentReplies(self, messages, instructor_id, sent_at, cutoff):
        """Filter conversation messages to only student replies within the reply window.

        Returns a list of message dicts, newest first (Canvas's default order).
        Messages from the instructor or outside the window are excluded.
        """
        replies = []
        for msg in messages:
            # Skip instructor's own messages
            if msg.get('author_id') == instructor_id:
                continue
            # Skip system-generated messages
            if msg.get('generated', False):
                continue
            # Check reply window
            created_str = msg.get('created_at', '')
            if created_str:
                try:
                    created = datetime.fromisoformat(created_str.replace('Z', '+00:00'))
                    if created < sent_at or created > cutoff:
                        logger.info(f"Skipping message {msg.get('id')} — outside reply window "
                                    f"(created: {created_str}, window: {sent_at} to {cutoff})")
                        continue
                except (ValueError, TypeError):
                    pass  # If we can't parse the timestamp, include the message
            replies.append(msg)
        return replies

    def _downloadReplyMedia(self, msg, student_id, student_name, question_id, file_prefix, replies_dir):
        """Download any attachment or audio from a reply message.

        Returns (attachment_path, audio_path) — each is a string path relative
        to the data directory, or None if no media of that type. The student's
        first name is embedded in the filename (``..._<firstname>_<qid>_<msgid>.<ext>``)
        so the instructor can recognize files at a glance; the message id keeps
        one reply's media from overwriting another's when a student replies
        more than once.
        """
        attachment_path = None
        audio_path = None
        first_name = _firstNameForFilename(student_name)
        msg_id = _normId(msg.get('id'))
        stem = f"{file_prefix}{student_id}_{first_name}_{question_id}" + (f"_{msg_id}" if msg_id else '')

        # Download image/file attachments. PDFs (phone-scanner output) get
        # rasterized to PNG so draw-mode assessment can hand a real image to
        # Ollama; the original .pdf is left on disk for instructor reference.
        attachments = msg.get('attachments', [])
        if attachments:
            att = attachments[0]  # Take the first attachment
            att_url = att.get('url', '')
            filename = att.get('filename', '') or att.get('display_name', 'attachment')
            ext = os.path.splitext(filename)[1] or '.bin'
            local_name = f"{stem}{ext}"
            local_path = replies_dir / local_name
            try:
                resp = requests.get(att_url, timeout=30)
                resp.raise_for_status()
                with open(local_path, 'wb') as f:
                    f.write(resp.content)
                attachment_path = str(local_path.relative_to(self.config.data_path.parent))
                logger.info(f"Downloaded attachment for student {student_id}: {local_name}")
                if ext.lower() == '.pdf':
                    png_path = local_path.with_suffix('.png')
                    if _rasterizePdfToPng(local_path, png_path):
                        _resizeImageInPlace(png_path)
                        attachment_path = str(png_path.relative_to(self.config.data_path.parent))
                        logger.info(f"Rasterized PDF for student {student_id}: {png_path.name}")
                elif ext.lower() in _RESIZABLE_IMAGE_EXTS:
                    _resizeImageInPlace(local_path)
            except Exception as e:
                logger.warning(f"Failed to download attachment for student {student_id}: {e}")

        # Download audio/video media comment. Canvas serves media-recording
        # playback as a DASH manifest, not a raw audio file, so a plain GET
        # writes the manifest XML to disk (unplayable). ffmpeg follows the
        # manifest, pulls the fragments, and re-encodes to 16 kHz mono PCM
        # WAV — the only format Ollama's media detection routes to the
        # audio path on Gemma multimodal (AAC-in-m4a is misclassified as
        # `image: unknown format`).
        media_comment = msg.get('media_comment')
        if media_comment:
            media_url = media_comment.get('url', '')
            local_name = f"{stem}.wav"
            local_path = replies_dir / local_name
            if _fetchAudio(media_url, local_path):
                audio_path = str(local_path.relative_to(self.config.data_path.parent))
                logger.info(f"Downloaded media for student {student_id}: {local_name}")
            else:
                logger.warning(f"Failed to download media for student {student_id}: {local_name}")

        return attachment_path, audio_path

    def assessFollowUpReplies(self, reply_window_days=5, chosen_model=None, save_transcript=False):
        """Fetch the latest student replies, then assess them with the local LLM.

        First refreshes replies from Canvas (writing the
        ``*_followup_replies_*.csv``), then filters to only the latest reply
        per student and question, loads each question's open-ended context,
        and calls the LLM to produce a pass/fail assessment with feedback.
        Merges results into a single persistent followup_assessments CSV (no
        date suffix). A reply already assessed under the same ``message_id``
        is not re-graded, so instructor edits to unsent feedback survive
        re-runs; rows where ``sent_assessment=1`` are preserved verbatim, and a
        newer reply after sent feedback is assessed as a new row. ``llm_result``
        / ``llm_confidence`` / ``llm_feedback`` keep the model's original
        verdict beside the instructor-editable ``result`` / ``feedback``.
        ``chosen_model`` overrides the default grading model (``OLLAMA_MODEL``)
        when set — used by ``--choose-model`` to let the instructor pick a
        smaller local gemma4 at runtime. ``save_transcript`` writes each audio
        transcription to a sibling .txt for debugging (``--save-transcript``).
        """
        self.getFollowUpReplies(reply_window_days=reply_window_days)
        replies_df = self._loadFollowUpReplies()
        latest_replies = replies_df[replies_df['latest'] == True].to_dict('records')  # noqa: E712

        if not latest_replies:
            print("No student replies to assess.")
            return

        open_ended_rows = self._loadOpenEndedQuestions()
        existing_df = self._loadOrMigrateAssessments()
        to_assess = self._selectRepliesToAssess(latest_replies, self._indexAssessments(existing_df))
        if not to_assess:
            print("  Nothing new to assess.")
            self._writeAssessmentsCsv(existing_df)
            return

        self._absolutizeMediaPaths(to_assess)
        convo_lookup = self._buildConversationLookup()
        results = []
        for question_id in sorted({int(r['question_id']) for r in to_assess}):
            group = [r for r in to_assess if int(r['question_id']) == question_id]
            oe_row = open_ended_rows.get(question_id)
            if oe_row is None:
                print(f"\nNo selected open-ended question found for question_id {question_id} — skipping "
                      f"{len(group)} reply(ies). Mark it with selected_question=1 in the open-ended CSV.")
                continue
            results.extend(self._assessQuestionReplies(
                question_id, group, oe_row, existing_df, chosen_model, save_transcript, convo_lookup,
            ))

        merged_df = self._mergeAssessments(existing_df, results) if results else existing_df
        self._writeAssessmentsCsv(merged_df)
        _printAssessmentSummary(results, len(merged_df))

    def _selectRepliesToAssess(self, latest_replies, existing_index):
        """Return the latest replies that need (re)grading, printing what was skipped.

        Skipped: replies whose feedback was already sent (unless the student
        has since sent a newer reply), and replies already assessed under the
        same ``message_id`` with a usable result — re-grading those would
        overwrite the instructor's unsent edits and repeat minutes of local
        inference. Assessments from before ``message_id`` was recorded are
        re-graded once.
        """
        to_assess = []
        n_sent = n_unchanged = 0
        for r in latest_replies:
            existing = existing_index.get((int(r['student_id']), int(r['question_id'])))
            if existing is not None:
                existing_msg = _normId(existing.get('message_id'))
                same_reply = existing_msg != '' and existing_msg == _normId(r.get('message_id'))
                if int(existing.get('sent_assessment', 0) or 0) == 1:
                    # A row sent before message_id was recorded can't be compared; keep it as before.
                    if same_reply or existing_msg == '':
                        n_sent += 1
                        continue
                elif same_reply and str(existing.get('result', '')) != 'error':
                    n_unchanged += 1
                    continue
            to_assess.append(r)
        if n_sent:
            print(f"  Skipping {n_sent} reply(ies) whose feedback was already sent.")
        if n_unchanged:
            print(f"  Keeping {n_unchanged} existing assessment(s) — no newer reply since they were graded.")
        return to_assess

    def _absolutizeMediaPaths(self, replies):
        """Resolve each reply's relative media paths to absolute ones in place (ollama opens by path)."""
        data_root = self.config.data_path.parent
        for r in replies:
            for key in ('attachment_path', 'audio_path'):
                p = r.get(key, '')
                if pd.isna(p) or not p:
                    r[key] = ''
                    continue
                p = str(p)
                r[key] = p if os.path.isabs(p) else str(data_root / p)

    def _assessQuestionReplies(self, question_id, replies, oe_row, existing_df, chosen_model, save_transcript, convo_lookup):
        """Assess the latest replies to one follow-up question and return result dicts ready to merge."""
        print(f"\nAssessing {len(replies)} student replies for question_id {question_id}")
        print(f"  Question: {str(oe_row.get('open_ended_question', ''))[:100]}...")
        # A send record written while an empty mode was passed through has an empty mode cell. That student
        # was sent the voice instructions (every mode but 'draw' gets them), so the reply is graded as
        # 'explain' whatever the row says now; with the empty mode it would be graded as a drawing.
        for reply in replies:
            if not cell_text(reply.get('question_mode')):
                reply['question_mode'] = 'explain'
        print(f"  Mode: {replies[0].get('question_mode', 'explain')}")

        locked_examples = self._collectLockedExamples(existing_df, question_id)
        if locked_examples:
            print(f"  Using {len(locked_examples)} instructor-approved example(s) for calibration.")

        import canvigator_llm
        results = canvigator_llm.assess_replies(
            replies, oe_row, model=chosen_model,
            locked_examples=locked_examples, save_transcript=save_transcript,
        )

        # Carry conversation_id from the reply (or fall back to manifest lookup) and
        # freeze the model's verdict so instructor edits to result/feedback stay comparable.
        replies_by_key = {(int(r['student_id']), int(r['question_id'])): r for r in replies}
        for res in results:
            key = (int(res['student_id']), int(res['question_id']))
            reply_row = replies_by_key.get(key, {})
            convo_id = reply_row.get('conversation_id')
            if convo_id is None or pd.isna(convo_id):
                convo_id = convo_lookup.get(key)
            res['conversation_id'] = int(convo_id) if convo_id else ''
            res['message_id'] = _normId(reply_row.get('message_id'))
            res['sent_assessment'] = 0
            res['llm_result'] = res['result']
            res['llm_confidence'] = res['confidence']
            res['llm_feedback'] = res['feedback']
        return results

    def _loadFollowUpReplies(self):
        """Load the latest *_followup_replies_*.csv.

        Raises FileNotFoundError if no replies CSV exists for the quiz.
        """
        file_prefix = f"{self.config.quiz_prefix}{self.canvas_quiz.id}_"
        replies_pattern = file_prefix + "followup_replies_"

        latest_file = find_latest_csv(self.config.data_path, replies_pattern)
        if latest_file is None:
            raise FileNotFoundError(
                f"No *_followup_replies_*.csv found for quiz '{self.quiz_name}'. "
                f"Run 'assess-replies' first."
            )
        print(f"  Using replies from: {latest_file.name}")
        return pd.read_csv(latest_file)

    # result/confidence/feedback are the instructor-editable columns; the llm_*
    # columns are written once at assessment time and never edited, so draft vs.
    # final feedback and instructor–LLM agreement stay measurable. The columns
    # from assignment_id on are filled only for follow-ups delivered as a Canvas
    # assignment (canvigator_followup); conversation_id / message_id only for
    # follow-ups delivered as a Canvas message.
    ASSESSMENTS_COLUMNS = [
        'student_id', 'student_name', 'question_id', 'question_mode',
        'conversation_id', 'message_id', 'result', 'confidence', 'feedback', 'transcript',
        'criteria_evaluations', 'assessed_at', 'sent_assessment', 'sent_at',
        'llm_result', 'llm_confidence', 'llm_feedback',
        'assignment_id', 'attempt', 'submitted_at', 'quiz_status', 'media_path',
        'instructor_result', 'reviewed_at',
    ]

    def _assessmentsPath(self):
        """Return the persistent (non-dated) assessments CSV path for this quiz."""
        file_prefix = f"{self.config.quiz_prefix}{self.canvas_quiz.id}_"
        return self.config.data_path / f"{file_prefix}followup_assessments.csv"

    def _loadOrMigrateAssessments(self):
        """Load the persistent assessments CSV, falling back to the latest dated file.

        Returns an empty DataFrame with the canonical column set if neither exists.
        """
        path = self._assessmentsPath()
        if path.exists():
            df = pd.read_csv(path)
        else:
            file_prefix = f"{self.config.quiz_prefix}{self.canvas_quiz.id}_"
            latest = find_latest_csv(self.config.data_path, file_prefix + "followup_assessments_")
            if latest is not None:
                print(f"  Migrating prior assessments file: {latest.name} -> {path.name}")
                df = pd.read_csv(latest)
            else:
                df = pd.DataFrame(columns=self.ASSESSMENTS_COLUMNS)
        # Ensure all canonical columns exist (older files may be missing some).
        for col in self.ASSESSMENTS_COLUMNS:
            if col not in df.columns:
                df[col] = 0 if col == 'sent_assessment' else ''
        df['sent_assessment'] = df['sent_assessment'].fillna(0).astype(int)
        return df

    def _indexAssessments(self, df):
        """Index an assessments DataFrame by (student_id, question_id) -> dict row.

        When a key has several rows (sent feedback followed by an assessment of
        a newer reply), the last — most recent — row wins.
        """
        out = {}
        for _, row in df.iterrows():
            sid = row.get('student_id')
            qid = row.get('question_id')
            if pd.notna(sid) and pd.notna(qid):
                out[(int(sid), int(qid))] = row.to_dict()
        return out

    LOCKED_EXAMPLES_PER_BUCKET = 3

    def _collectLockedExamples(self, df, question_id):
        """Sample locked (sent_assessment=1) explain-mode prior assessments for question_id.

        Returns a list of {response, result, feedback} dicts — up to
        LOCKED_EXAMPLES_PER_BUCKET passes and the same number of fails. Draw mode
        is skipped because its `transcript` field is empty (the response is the
        image, which we can't put in a text prompt).
        """
        if df is None or df.empty:
            return []
        qid_match = df['question_id'].apply(lambda v: pd.notna(v) and int(v) == int(question_id))
        sent_match = df['sent_assessment'].fillna(0).astype(int) == 1
        mode_match = df['question_mode'].fillna('explain').astype(str).str.lower() == 'explain'
        sub = df[qid_match & sent_match & mode_match]
        if sub.empty:
            return []

        examples = []
        for label in ('pass', 'fail'):
            bucket = sub[sub['result'].astype(str).str.lower() == label]
            if bucket.empty:
                continue
            bucket = bucket.tail(self.LOCKED_EXAMPLES_PER_BUCKET)
            for _, row in bucket.iterrows():
                transcript = cell_text(row.get('transcript'))   # an empty cell is '', not "nan"
                feedback = cell_text(row.get('feedback'))
                if not transcript:
                    continue
                examples.append({
                    'response': transcript,
                    'result': label,
                    'feedback': feedback,
                })
        return examples

    def _buildConversationLookup(self):
        """Scan all *_followup_sent_*.csv manifests for (student_id, question_id) -> conversation_id."""
        file_prefix = f"{self.config.quiz_prefix}{self.canvas_quiz.id}_"
        lookup = {}
        for f in self.config.data_path.glob(glob.escape(file_prefix) + "followup_sent_*.csv"):
            if '_dryrun_' in f.name:
                continue
            try:
                m = pd.read_csv(f)
            except Exception as e:
                logger.debug(f"skipping unreadable manifest {f.name}: {e}")
                continue
            for _, row in m.iterrows():
                sid = row.get('student_id')
                qid = row.get('question_id')
                cid = row.get('conversation_id')
                if pd.notna(sid) and pd.notna(qid) and pd.notna(cid):
                    lookup.setdefault((int(sid), int(qid)), int(cid))
        return lookup

    def _mergeAssessments(self, existing_df, new_results):
        """Merge new assessment dicts into existing_df, replacing unsent rows with the same (student_id, question_id).

        Rows already sent (``sent_assessment=1``) are kept verbatim; a new
        result for the same key — the assessment of a newer reply — is
        appended after them.
        """
        if existing_df.empty:
            return pd.DataFrame(new_results, columns=self.ASSESSMENTS_COLUMNS)
        keys_to_replace = {(int(r['student_id']), int(r['question_id'])) for r in new_results}
        keep_mask = existing_df.apply(
            lambda row: (int(row['student_id']), int(row['question_id'])) not in keys_to_replace or
            int(row.get('sent_assessment', 0) or 0) == 1,
            axis=1,
        )
        kept = existing_df[keep_mask]
        new_df = pd.DataFrame(new_results, columns=self.ASSESSMENTS_COLUMNS)
        merged = pd.concat([kept, new_df], ignore_index=True)
        return merged[self.ASSESSMENTS_COLUMNS]

    def _writeAssessmentsCsv(self, df):
        """Write the assessments DataFrame to the persistent (non-dated) path."""
        path = self._assessmentsPath()
        df.to_csv(path, index=False, columns=self.ASSESSMENTS_COLUMNS)
        print(f"  Assessments saved: {path.name}")
        logger.info(f"Follow-up assessments saved: {path}")

    def sendFollowUpAssessments(self, dry_run=False, send_all=False):
        """Send instructor-curated feedback back to students on their follow-up threads.

        With ``send_all=True``, the per-student ``[y/N]`` prompt is bypassed,
        but the task refuses unless a ``--dry-run`` of the same task ran in
        the last 10 minutes (verified via ``_hasRecentDryRunManifest``).

        Reads the persistent ``*_followup_assessments.csv`` for this quiz and, for
        every row with ``sent_assessment=0`` and a non-empty ``feedback`` value,
        posts the feedback text as a reply to the existing Canvas conversation
        (using the ``conversation_id`` captured at send time). Successful sends
        flip ``sent_assessment`` to ``1`` and stamp ``sent_at``; the file is
        rewritten in place after each one.
        """
        pattern = f"{self.config.quiz_prefix}{self.canvas_quiz.id}_assessments_sent"
        if send_all:
            if not _hasRecentDryRunManifest(self.config.data_path, pattern):
                raise RuntimeError(
                    "--send-all requires a fresh --dry-run of send-follow-up-assessments "
                    "for this quiz within the last 10 minutes; none found."
                )
        path = self._assessmentsPath()
        if not path.exists():
            raise FileNotFoundError(
                f"No assessments file found at {path.name}. Run 'assess-replies' first."
            )
        df = pd.read_csv(path)
        for col in self.ASSESSMENTS_COLUMNS:
            if col not in df.columns:
                df[col] = 0 if col == 'sent_assessment' else ''
        df['sent_assessment'] = df['sent_assessment'].fillna(0).astype(int)
        df['sent_at'] = df['sent_at'].astype(object).where(df['sent_at'].notna(), '')

        convo_lookup = self._buildConversationLookup()

        to_send = self._collectAssessmentsToSend(df, convo_lookup)

        if not to_send:
            print("\nNo unsent feedback to send.")
            return

        print(f"\n{'[DRY-RUN] ' if dry_run else ''}Sending feedback for {len(to_send)} student(s).")
        if dry_run:
            pass  # no per-student prompt
        elif send_all:
            print("--send-all set — sending every feedback without per-student confirmation.")
        else:
            print("For each student, enter 'y' + Enter to send, or just Enter to skip (default).")
        n_sent, stopped, n_unconfirmed = self._sendAssessmentRows(df, to_send, dry_run, send_all)

        if dry_run and stopped:
            # A partial preview must not count as a reviewed dry run, and neither may an earlier full
            # one (its feedback may have been edited since), or either would unlock --send-all.
            _discardRecentDryRunManifests(self.config.data_path, pattern)
            print("\n\n[DRY-RUN] Preview stopped early, so no dry-run record is kept and --send-all stays "
                  "locked until a full --dry-run.")
            return
        if dry_run:
            self._saveAssessmentsDryRunManifest(to_send)
            print(f"\n[DRY-RUN] Would have sent {len(to_send)} feedback message(s). No changes written.")
            return

        df.to_csv(path, index=False, columns=self.ASSESSMENTS_COLUMNS)
        prefix = "\n\nStopped early. " if stopped else "\n"
        maybe = f", {n_unconfirmed} may have been sent (check Canvas)" if n_unconfirmed else ""
        print(f"{prefix}Sent {n_sent} feedback message(s){maybe}; updated {path.name}.")
        logger.info(f"Sent {n_sent} follow-up feedback messages{maybe}; updated {path}")

    def _sendAssessmentRows(self, df, to_send, dry_run, send_all):
        """Send (or preview) each row; return (n_sent, stopped_early, n_unconfirmed).

        The CSV is saved after each send, so even a crash partway through can't
        lose the record (sent_assessment=1) and make a re-run send a row again.
        A Ctrl-C / EOF stops the loop but is not re-raised, so the caller still
        saves once more (in case the stop cut a save short) and prints its
        summary. ``n_unconfirmed`` counts the replies that may have
        reached Canvas although their rows stay unsent: Canvas gave no answer,
        or the stop landed while the reply was being posted.
        """
        global SEND_STOPPED_EARLY
        n_sent = 0
        progress = {'unconfirmed': 0}
        try:
            for idx, convo_id, row in to_send:
                if self._sendOneAssessment(df, idx, convo_id, row, dry_run, send_all=send_all, progress=progress):
                    n_sent += 1
                    df.to_csv(self._assessmentsPath(), index=False, columns=self.ASSESSMENTS_COLUMNS)
        except (KeyboardInterrupt, EOFError):
            SEND_STOPPED_EARLY = True
            logger.warning(f"send-follow-up-assessments {'preview ' if dry_run else ''}interrupted after {n_sent} sent")
            return n_sent, True, progress['unconfirmed']
        return n_sent, False, progress['unconfirmed']

    def _saveAssessmentsDryRunManifest(self, to_send):
        """Write a *_assessments_sent_dryrun_YYYYMMDD.csv listing rows that would be sent.

        Mirrors the dry-run manifest written by send-quiz-reminder and
        send-follow-up-question, and serves as the recency anchor consulted
        by ``--send-all`` on this task.
        """
        rows = []
        for _, convo_id, row in to_send:
            feedback = str(row.get('feedback', '')).strip()
            preview = feedback if len(feedback) <= 200 else feedback[:200] + '...'
            rows.append({
                'student_id': row.get('student_id', ''),
                'student_name': row.get('student_name', ''),
                'question_id': row.get('question_id', ''),
                'conversation_id': convo_id,
                'feedback_preview': preview,
            })
        out_df = pd.DataFrame(rows, columns=['student_id', 'student_name', 'question_id', 'conversation_id', 'feedback_preview'])
        csv_name = self.config.data_path / (
            f"{self.config.quiz_prefix}{self.canvas_quiz.id}_assessments_sent_dryrun_{today_str()}.csv"
        )
        out_df.to_csv(csv_name, index=False)
        print(f"  Dry-run manifest saved: {csv_name.name}")
        logger.info(f"Assessments dry-run manifest saved: {csv_name}")

    def _collectAssessmentsToSend(self, df, convo_lookup):
        """Filter the assessments DataFrame to rows that should be sent now.

        Returns a list of ``(row_index, conversation_id, row_dict)`` tuples,
        one per row with ``sent_assessment=0``, non-empty ``feedback``, and a
        resolvable ``conversation_id`` (from the row itself or the manifest
        lookup as a fallback). A row with a blank ``result``, which decides the
        message's closing line, is skipped with a warning. Rows for a
        follow-up assignment are left to review-return-follow-up-assignment.
        """
        to_send = []
        for idx, row in df.iterrows():
            if int(row.get('sent_assessment', 0) or 0) == 1:
                continue
            if _normId(row.get('assignment_id')):
                continue
            feedback = row.get('feedback', '')
            if pd.isna(feedback) or not str(feedback).strip():
                continue
            if not cell_text(row.get('result')):
                logger.warning(
                    f"'result' is blank for {row.get('student_name')} "
                    f"(student_id={row['student_id']}, question_id={row['question_id']}) — skipping. "
                    "Fill it in (pass or fail) and run this task again to send their feedback."
                )
                continue
            convo_id = row.get('conversation_id')
            if pd.isna(convo_id) or not convo_id:
                key = (int(row['student_id']), int(row['question_id']))
                convo_id = convo_lookup.get(key)
                if not convo_id:
                    logger.warning(
                        f"No conversation_id for {row.get('student_name')} "
                        f"(student_id={row['student_id']}, question_id={row['question_id']}) — skipping."
                    )
                    continue
            to_send.append((idx, int(convo_id), row))
        return to_send

    def _sendOneAssessment(self, df, idx, convo_id, row, dry_run, send_all=False, progress=None):
        """Send (or preview) feedback for a single assessment row.

        Updates ``df`` in place on a successful real send and returns True;
        returns False on dry-run, skip, or send failure. Real sends normally
        require per-message [y/N] confirmation — default (bare Enter or
        anything other than ``y``) is SKIP. ``send_all=True`` bypasses the
        per-message prompt. A reply that may have reached Canvas without being
        recorded (no answer from Canvas, or a stop while it was being posted)
        also returns False or re-raises, and is counted in
        ``progress['unconfirmed']``.
        """
        progress = progress if progress is not None else {'unconfirmed': 0}
        student_name = row.get('student_name', '?')
        feedback = str(row['feedback']).strip()
        result = row.get('result', '')
        message_body = _composeFollowUpFeedbackMessage(student_name, feedback, result)
        # Show the whole message: the [y/N] below approves exactly this text.
        print(f"\n  -> {student_name} (conversation_id={convo_id})")
        for line in message_body.splitlines():
            print(f"     {line}")
        if dry_run:
            return False
        if send_all:
            choice = 'y'
        else:
            choice = input(f"     Send to {student_name}? [y/N]: ").strip().lower()
        if choice != 'y':
            print(f"     Skipped {student_name}.")
            return False
        posting = False   # True once the conversation is fetched and the reply itself is on its way
        try:
            convo = self.canvas.get_conversation(convo_id, auto_mark_as_read=False)
            posting = True
            convo.add_message(message_body)
        except KeyboardInterrupt:
            if posting:
                # The feedback may have reached Canvas without sent_assessment being set.
                progress['unconfirmed'] += 1
                print(_inFlightStopNotice(student_name, row.get('student_id', '?')))
            raise   # a stop while the conversation was still being fetched posted nothing: no count, no notice
        except Exception as e:
            if posting and _deliveryUnconfirmed(e):
                # Not a confirmed failure: Canvas may have taken the reply, and the row stays unsent.
                # Count and log before printing, so a stop during the notice can't lose either.
                progress['unconfirmed'] += 1
                logger.info(f"add_message({convo_id}) got no answer for {student_name}; "
                            f"the feedback may have been sent: {e}")   # INFO: the notice below is the console copy
                print(_unconfirmedSendNotice(student_name, row.get('student_id', '?'), e, lead="     "))
                return False
            logger.warning(f"add_message({convo_id}) failed for {student_name}: {e}")
            print(f"     ERROR: {e}")
            return False
        df.at[idx, 'sent_assessment'] = 1
        df.at[idx, 'sent_at'] = datetime.now(timezone.utc).isoformat()
        return True

    def _spin(self, frame, message, indent=2):
        """Write a single spinner frame with a message — thin wrapper around canvigator_utils.spin."""
        spin(frame, message, indent=indent)

    def _spin_done(self, message, indent=2):
        """Clear the spinner line and write a completion message — wrapper around canvigator_utils.spin_done."""
        spin_done(message, indent=indent)

    def figurePath(self, figure_name):
        """Return a figure output path with the date suffix at the end."""
        return self.config.figures_path / f"{self.config.quiz_prefix}{self.canvas_quiz.id}_{figure_name}_{today_str()}.png"

    def generateQuestionHistograms(self):
        """Draw a histogram of scores of each question."""
        mpl.style.use('seaborn-v0_8')
        n_questions = len(self.quiz_question_ids)
        figure, axis = plt.subplots(1, n_questions, sharey=True)
        if n_questions == 1:
            axis = [axis]
        figure.set_size_inches(13, 3)
        for i, q in enumerate(self.quiz_question_ids):
            score_col = q + '_score'
            col_data = self.quiz_df[score_col].dropna()
            max_pts = self.question_points_possible.get(int(q))
            bins = _scoreHistogramBins(max_pts)
            axis[i].hist(col_data, bins=bins, facecolor='#00447c', edgecolor='black', alpha=0.8)
            axis[i].axvline(col_data.mean(), color='black', linestyle='dashed', linewidth=1)
            axis[i].set_xlabel('score')
            axis[i].set_title(f'Q{i + 1}')
            if len(col_data) >= 2:
                _annotate_stats(axis[i], col_data.mean(), col_data.std())
        axis[0].set_ylabel('# of students')
        plt.tight_layout()  # Or try plt.subplots_adjust(left=0.05, right=0.98, bottom=0.15, top=0.9)
        fig_path = self.figurePath("score_histograms")
        figure.savefig(fig_path, dpi=200)
        plt.close('all')
        print(f"  ✓ Saved: {fig_path.name}")

    def _plotPerQuestionHistogram(self, data_by_q, xlabel, facecolor, figure_name, bins=None):
        """Plot a row of per-question histograms and save the figure.

        When ``bins`` is provided (a list of edges), every subplot shares it
        so bar widths and the x-axis match across questions. Falls back to
        ``bins=10`` per subplot when ``bins`` is None (e.g., no data at all).
        """
        question_ids = self.quiz_question_ids
        n_questions = len(question_ids)
        mpl.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(1, n_questions, sharey=True)
        if n_questions == 1:
            axes = [axes]
        fig.set_size_inches(13, 3)
        for i, qid in enumerate(question_ids):
            data = data_by_q[qid]
            if data:
                subplot_bins = bins if bins is not None else 10
                axes[i].hist(data, bins=subplot_bins, facecolor=facecolor, edgecolor='black', alpha=0.8)
                axes[i].axvline(sum(data) / len(data), color='black', linestyle='dashed', linewidth=1)
                if len(data) >= 2:
                    _annotate_stats(axes[i], float(np.mean(data)), float(np.std(data, ddof=1)))
            axes[i].set_xlabel(xlabel)
            axes[i].set_title(f'Q{i + 1}')
        axes[0].set_ylabel('# of students')
        plt.tight_layout()
        fig_path = self.figurePath(figure_name)
        fig.savefig(fig_path, dpi=200)
        plt.close('all')
        print(f"  ✓ Saved: {fig_path.name}")

    def generateFirstAttemptHistograms(self):
        """Generate per-question timing and page-blur histograms for first attempts only.

        Requires getAllSubmissionsAndEvents() to have been run first. Uses
        question_answered events to compute per-question time deltas and counts
        page_blurred events between consecutive answers.
        """
        events_df = getattr(self, 'all_subs_and_events', None)
        if events_df is None or events_df.empty:
            return

        first = events_df[events_df['attempt'] == 1].copy()
        if first.empty:
            return

        first['timestamp'] = pd.to_datetime(first['timestamp'])

        question_ids = self.quiz_question_ids
        if not question_ids:
            return

        timing_by_q = {qid: [] for qid in question_ids}
        blurs_by_q = {qid: [] for qid in question_ids}

        for sid in first['id'].unique():
            student_events = first[first['id'] == sid].sort_values('timestamp').to_dict('records')
            _collect_timing_and_blurs(student_events, timing_by_q, blurs_by_q)

        has_data = any(timing_by_q[qid] or blurs_by_q[qid] for qid in question_ids)
        if not has_data:
            print("  (No per-question event data available for timing/blur histograms)")
            return

        timing_bins = _integerAlignedBins(timing_by_q)
        blur_bins = _integerAlignedBins(blurs_by_q)
        self._plotPerQuestionHistogram(timing_by_q, 'minutes', '#00447c', 'timing_first_attempt', bins=timing_bins)
        self._plotPerQuestionHistogram(blurs_by_q, '# of page blurs', '#c44e52', 'blurs_first_attempt', bins=blur_bins)

    def generateDistanceMatrix(self, only_present, distance_type='euclid'):
        """Calculate vector distance between all possible student pairs."""
        if only_present and getattr(self, 'df_quiz_scores_present', None) is None:
            raise RuntimeError("openPresentCSV() must be called before generateDistanceMatrix(only_present=True)")

        quiz_df_local = self.df_quiz_scores_present.copy() if only_present else self.quiz_df.copy()
        student_ids = list(quiz_df_local['id'])
        student_ids.sort()
        self.dist_matrix = pd.DataFrame(0.0, columns=student_ids, index=student_ids)

        for i, id1 in enumerate(student_ids):
            x = quiz_df_local.loc[quiz_df_local.id == id1, quiz_df_local.columns.str.endswith('_score')].to_numpy().flatten()
            x = [0.0 if pd.isna(val) else val for val in x]
            if self.verbose:
                print(id1, "values =", x)
            for j, id2 in enumerate(student_ids):
                if i < j:
                    y = quiz_df_local.loc[quiz_df_local.id == id2, quiz_df_local.columns.str.endswith('_score')].to_numpy().flatten()
                    y = [0.0 if pd.isna(val) else val for val in y]
                    if self.verbose:
                        print(id2, "    values =", y)
                    if distance_type == 'euclid':
                        dist = distance.euclidean(x, y)
                    elif distance_type == 'cosine':
                        dist = distance.cosine(x, y)
                    if dist == 0:
                        dist = 1E-4
                    self.dist_matrix.loc[id1, id2] = dist
                    self.dist_matrix.loc[id2, id1] = dist

        mpl.style.use('seaborn-v0_8')
        plt.figure(figsize=(16, 16))
        sbn.heatmap(
            self.dist_matrix,
            square=True,
            cmap="YlGnBu",
            linewidth=0.5,
            annot=True,
            cbar=False
        )
        plt.tight_layout()
        plt.rc('font', size=9)
        fig_path = self.figurePath(f"dist_{distance_type}")
        plt.savefig(fig_path, dpi=200)
        plt.close()
        print(f"Saved distance matrix heatmap to {fig_path.name}")

    def openPresentCSV(self, csv_path=None):
        """Prompt user for a local CSV file and return a pandas dataframe."""
        if not csv_path:
            csv_path = self.config.data_path

        selected = selectCSVFromList(
            csv_path, 'present',
            "\nSelect csv of students present from above using index: ",
            verbose=self.verbose
        )

        # Open the file and remove those that are not present today, then return this dataframe.
        df_present_all = pd.read_csv(selected)
        self.df_present = df_present_all[df_present_all['present'] == 1]
        print(f"  *** (double check there are {len(self.df_present)} students present today) ***")

        self.df_quiz_scores_present = pd.merge(self.df_present[['name', 'id']], self.quiz_df.drop(columns=['name'], errors='ignore'), on='id', how='left')
        # replace missing vals with zero (for people who missed pre-quiz)
        with pd.option_context("future.no_silent_downcasting", True):
            self.df_quiz_scores_present = self.df_quiz_scores_present.fillna(0).infer_objects(copy=False)
        if self.verbose:
            print(f"self.df_quiz_scores_present.columns = {self.df_quiz_scores_present.columns}")
        assert len(self.df_quiz_scores_present) == len(self.df_present)

    def createStudentPairings(self, method='med', write_csv=True):
        """Generate student pairings using one of several methods, but not saved unless write_csv is True."""
        if self.dist_matrix is None:
            raise RuntimeError("generateDistanceMatrix() must be called before createStudentPairings()")

        dm = self.dist_matrix.copy()
        pairings = []

        while dm.shape[0] > 2:

            # retrieve max entry in each column/row and corresponding index
            # (note that indices and columns are canvas student ids)
            col_maximums = dm.max()
            col_max_indices = dm.idxmax()

            # 'max' is a greedy approach taking largest pair difference first
            if method == 'max':
                person_A = col_maximums.idxmax()
            # 'med' is median difference and generally leads to highest mean diff and lowest variance
            elif method == 'med':
                col_maximums.sort_values(inplace=True)
                person_A = col_maximums.index[len(col_maximums) // 2]
            # 'min' uses conservative approach by taking min pair difference (among maxes) but often leads to high var
            elif method == 'min':
                person_A = col_maximums.idxmin()
            elif method == 'rand':
                people = list(dm.index)
                random.shuffle(people)
                person_A = people[0]
                person_B = people[1]
                pairings.append((person_A, person_B, dm.loc[person_A, person_B]))
            else:
                raise ValueError("vectorDistancePairings(): invalid method")

            if method != 'rand':
                person_B = col_max_indices[person_A]
                pairings.append((person_A, person_B, col_maximums[person_A]))

            dm.drop(index=person_A, axis=0, inplace=True)
            dm.drop(person_A, axis=1, inplace=True)
            dm.drop(index=person_B, axis=0, inplace=True)
            dm.drop(person_B, axis=1, inplace=True)

            assert dm.shape[0] == dm.shape[1]

        # only two people left in dm so they must be paired together
        if dm.shape[0] == 2:
            pairings.append((dm.index[0], dm.index[1], dm.iat[0, 1]))
        # only one person left in dm so add them to the last pair that was created and use max distance among the three 3c2 possible distances among them
        else:
            assert dm.shape == (1, 1)
            temp_tuple = pairings[-1]
            pairings[-1] = (temp_tuple[0], temp_tuple[1], dm.index[0],
                            max(temp_tuple[2], self.dist_matrix.loc[temp_tuple[0], dm.index[0]], self.dist_matrix.loc[temp_tuple[1], dm.index[0]]))

        if self.verbose:
            print("Pairings:")
            print(pairings)

        stats_tmp = [x[-1] for x in pairings]
        mean_pair_dist = sum(stats_tmp) / len(stats_tmp)
        var_pair_dist = sum([(x[-1] - mean_pair_dist)**2 for x in pairings]) / len(stats_tmp)

        if self.verbose:
            print(f"Pairing via {method} method:")
            print(f"    mean(pair distances) = {mean_pair_dist}")
            print(f"     var(pair distances) = {var_pair_dist}")

        if write_csv:
            self.writePairingsCSV(method, pairings)
        return pairings

    def comparePairingMethods(self):
        """Compare the median, max, min, and rand methods of pairing students."""
        if self.dist_matrix is None:
            raise RuntimeError("generateDistanceMatrix() must be called before comparePairingMethods()")

        pairs_med = self.createStudentPairings(method='med', write_csv=False)
        pairs_max = self.createStudentPairings(method='max', write_csv=False)
        pairs_min = self.createStudentPairings(method='min', write_csv=False)
        pairs_rand = self.createStudentPairings(method='rand', write_csv=False)
        pairs_med_distances = pd.Series([x[-1] for x in pairs_med])
        pairs_max_distances = pd.Series([x[-1] for x in pairs_max])
        pairs_min_distances = pd.Series([x[-1] for x in pairs_min])
        pairs_rand_distances = pd.Series([x[-1] for x in pairs_rand])

        plt.figure(edgecolor='black')
        fig, axes = plt.subplots(1, 4, figsize=(20, 4))
        fig.patch.set_facecolor('white')
        bin_breaks = [x / 2 for x in range(0, (8 + 1))]
        pairs_med_distances.hist(bins=bin_breaks, ax=axes[0], edgecolor='black')
        pairs_max_distances.hist(bins=bin_breaks, ax=axes[1], edgecolor='black')
        pairs_min_distances.hist(bins=bin_breaks, ax=axes[2], edgecolor='black')
        pairs_rand_distances.hist(bins=bin_breaks, ax=axes[3], edgecolor='black')
        axes[0].set_xlabel('Pairing via: Median-Max Approach')
        axes[1].set_xlabel('Max-Max Approach')
        axes[2].set_xlabel('Min-Max Approach')
        axes[3].set_xlabel('Randomized Pairs')
        axes[1].set_ylim(0, 9)
        axes[0].set_ylim(0, 9)
        axes[2].set_ylim(0, 9)
        axes[3].set_ylim(0, 9)
        axes[0].set_ylabel('# of Student Pairs')
        plt.tight_layout()
        fig_path = self.figurePath("compare_pairing_methods")
        plt.savefig(fig_path, dpi=200)
        plt.close()
        print(f"Saved pairing method comparison to {fig_path.name}")

    def writePairingsCSV(self, method, pairs):
        """Create an output csv file in data/ with the given student pairings."""
        if getattr(self, 'df_quiz_scores_present', None) is None:
            raise RuntimeError("openPresentCSV() must be called before writePairingsCSV()")

        df = self.df_quiz_scores_present.copy()
        name1 = []
        name2 = []
        name3 = []
        person1 = []
        person2 = []
        person3 = []

        for i, pair in enumerate(pairs):
            name1.append(df.name[df.id == pair[0]].to_string(index=False))
            name2.append(df.name[df.id == pair[1]].to_string(index=False))
            person1.append(pair[0])
            person2.append(pair[1])

            # Only needed for 3-tuple groups since there are 3 possible distances.
            # Note that when there are 3 the first distance is used since first two people were paired intentionally.
            if len(pair) == 2 + 1:
                dists = (self.dist_matrix.loc[pair[0], pair[1]], -1, -1)
            else:
                dists = (self.dist_matrix.loc[pair[0], pair[1]], self.dist_matrix.loc[pair[0], pair[2]], self.dist_matrix.loc[pair[1], pair[2]])

            if self.verbose:
                print(f"pair = {pair}, dists = {dists}")

            if len(pair) == 2 + 1:
                name3.append(None)
                person3.append(-1)
            if len(pair) == 3 + 1:
                name3.append(df.name[df.id == pair[2]].to_string(index=False))
                person3.append(pair[2])
                if self.verbose:
                    print(f"    3-tuple {i + 1:2.0f}: {df.name[df.id == pair[0]].to_string(index=False)}, \
                          {df.name[df.id == pair[1]].to_string(index=False)}, {df.name[df.id == pair[2]].to_string(index=False)}")
                if self.verbose:
                    print(f"p1, p2, dist = {(pair[0], pair[1], self.dist_matrix.loc[pair[0], pair[1]])}")
                    print(f"p1, p3, dist = {(pair[0], pair[2], self.dist_matrix.loc[pair[0], pair[2]])}")
                    print(f"p2, p3, dist = {(pair[1], pair[2], self.dist_matrix.loc[pair[1], pair[2]])}")

        data = {'person1': name1, 'id1': person1, 'person2': name2, 'id2': person2}
        has_triples = any(v is not None for v in name3)
        if has_triples:
            data['person3'] = name3
            data['id3'] = person3
        data['distance'] = [x[-1] for x in pairs]
        df_pairs = pd.DataFrame(data)
        pairs_csv = self.config.data_path / f"pairings_based_on_{self.config.quiz_prefix}{self.canvas_quiz.id}_{today_str()}.csv"
        df_pairs.to_csv(pairs_csv, index=False)
        print(f"Saved pairings to {pairs_csv.name}")

    def _findMatchingPairs(self, student_ids, student_scores, student_timestamps, n_questions,
                           score_threshold, time_threshold_secs, time_overlap_threshold):
        """Compare all student pairs and return edges for those meeting score and timestamp thresholds."""
        partner_edges = []
        print(f"\nComparing {len(student_ids)} students across {n_questions} questions...")

        for i in range(len(student_ids)):
            for j in range(i + 1, len(student_ids)):
                id1, id2 = student_ids[i], student_ids[j]

                # Score comparison: fraction of questions with identical scores
                questions = set(student_scores.get(id1, {}).keys()) & set(student_scores.get(id2, {}).keys())
                if len(questions) < n_questions * score_threshold:
                    continue

                score_matches = sum(1 for q in questions
                                    if abs(student_scores[id1][q] - student_scores[id2][q]) < 0.001)
                score_overlap = score_matches / n_questions

                if score_overlap < score_threshold:
                    continue

                # Timestamp comparison: greedy closest-match on sorted timestamps
                ts1 = student_timestamps.get(id1, [])
                ts2 = student_timestamps.get(id2, [])

                if not ts1 or not ts2:
                    continue

                # Iterate over the shorter list, matching against the longer
                shorter, longer = (ts1, ts2) if len(ts1) <= len(ts2) else (ts2, ts1)
                longer_available = list(longer)
                time_matches = 0

                for t in shorter:
                    if not longer_available:
                        break
                    diffs = [abs((t_l - t).total_seconds()) for t_l in longer_available]
                    min_idx = diffs.index(min(diffs))
                    if diffs[min_idx] <= time_threshold_secs:
                        time_matches += 1
                        longer_available.pop(min_idx)

                time_overlap = time_matches / n_questions if n_questions > 0 else 0

                if time_overlap >= time_overlap_threshold:
                    partner_edges.append((id1, id2, score_overlap, time_overlap))

        return partner_edges

    def _groupPartnerEdges(self, student_ids, partner_edges):
        """Group matching pair edges into connected components using union-find (to detect triples)."""
        parent = {sid: sid for sid in student_ids}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for id1, id2, _, _ in partner_edges:
            union(id1, id2)

        groups = {}
        for id1, id2, so, to in partner_edges:
            root = find(id1)
            if root not in groups:
                groups[root] = {'members': set(), 'edges': []}
            groups[root]['members'].add(id1)
            groups[root]['members'].add(id2)
            groups[root]['edges'].append((id1, id2, so, to))

        return groups

    def _ensureFreshSubmissions(self):
        """Populate ``self.all_submissions`` / ``.all_subs_by_question`` / ``.all_subs_and_events``.

        Short-circuits if already loaded in this run; else reuses the 10-minute
        disk cache when present (``_tryLoadRecentSubmissions``); else fetches
        fresh from Canvas via ``getAllSubmissionsAndEvents``. Ensures the bonus
        flow always reflects attempts the student has made through "now",
        not whatever date the user happens to pick from a stale CSV.
        """
        if getattr(self, 'all_submissions', None) is not None:
            return
        if not self._tryLoadRecentSubmissions():
            print("\nFetching latest submissions from Canvas...")
            self.getAllSubmissionsAndEvents()

    def _selectSubmissionDataByDate(self):
        """Return first-attempt-filtered (events, subs_by_question, submissions) DataFrames."""
        self._ensureFreshSubmissions()

        events_df = self.all_subs_and_events[
            (self.all_subs_and_events['attempt'] == 1) &
            (self.all_subs_and_events['event'] == 'question_answered')
        ].copy()
        events_df['timestamp'] = pd.to_datetime(events_df['timestamp'])

        subs_by_q_df = self.all_subs_by_question[self.all_subs_by_question['attempt'] == 1].copy()
        subs_df = self.all_submissions[self.all_submissions['attempt'] == 1].copy()

        return events_df, subs_by_q_df, subs_df

    def _loadAllSubmissions(self):
        """Return all-attempt submission data, refreshed from Canvas when stale."""
        self._ensureFreshSubmissions()
        return self.all_submissions.copy()

    def _buildFirstAttemptTimes(self, student_ids, events_df, first_attempt_subs):
        """Build a dict mapping student id to first-attempt start/finish/minutes from event and submission data."""
        first_attempt_times = {}
        if first_attempt_subs is not None:
            for _, srow in first_attempt_subs.iterrows():
                first_attempt_times[srow['id']] = {'finish': srow['timestamp']}

        for sid in student_ids:
            ts = events_df[events_df['id'] == sid]['timestamp']
            if len(ts) > 0:
                start = ts.min()
                if sid in first_attempt_times:
                    finish = pd.to_datetime(first_attempt_times[sid]['finish'])
                else:
                    finish = ts.max()
                first_attempt_times.setdefault(sid, {})
                first_attempt_times[sid]['start'] = str(start)
                first_attempt_times[sid]['finish'] = str(finish)
                first_attempt_times[sid]['minutes'] = (finish - start).total_seconds() / 60.0

        return first_attempt_times

    def detectPartners(self, score_threshold=0.8, time_threshold_secs=5, time_overlap_threshold=0.8, bonus_amount=0.15):
        """Detect student partners by comparing first-attempt per-question scores and answer timestamps.

        Finds pairs (or triples) of students whose first-attempt data shows:
        - At least score_threshold fraction of questions with identical scores
        - At least time_overlap_threshold fraction of question_answered timestamps within time_threshold_secs
        """
        events_df, subs_by_q_df, first_attempt_subs = self._selectSubmissionDataByDate()

        # Build per-student score and timestamp profiles
        student_ids = sorted(subs_by_q_df['id'].unique())
        n_questions = subs_by_q_df['question'].nunique()
        name_map = dict(zip(self.quiz_df['id'], self.quiz_df['name']))

        student_scores = {}
        student_timestamps = {}

        for sid in student_ids:
            scores = subs_by_q_df[subs_by_q_df['id'] == sid]
            student_scores[sid] = dict(zip(scores['question'], scores['points']))

            ts = events_df[events_df['id'] == sid].sort_values('timestamp')['timestamp'].tolist()
            student_timestamps[sid] = ts

        # Find all matching pairs, then group into connected components
        partner_edges = self._findMatchingPairs(student_ids, student_scores, student_timestamps, n_questions,
                                                score_threshold, time_threshold_secs, time_overlap_threshold)
        groups = self._groupPartnerEdges(student_ids, partner_edges)

        # Print detected groups
        print(f"\nDetected {len(groups)} partner group(s):")
        for root, group in groups.items():
            members = sorted(group['members'])
            names = [name_map.get(m, str(m)) for m in members]
            print(f"  Group: {', '.join(names)}")
            for id1, id2, so, to in group['edges']:
                print(f"    {name_map.get(id1, str(id1))} & {name_map.get(id2, str(id2))}: "
                      f"score overlap={so:.0%}, time overlap={to:.0%}")

        # Calculate bonus amount
        if bonus_amount < 1.0:
            bonus = round(bonus_amount * self.canvas_quiz.points_possible, 2)
        else:
            bonus = bonus_amount

        # Build df_paired_students (same format awardBonusPoints() expects)
        paired_data = []
        pairs_output = []

        for root, group in groups.items():
            members = sorted(group['members'])
            if len(members) > 3:
                print(f"  WARNING: Group of {len(members)} detected — review manually, skipping bonus for this group")
                continue

            for m in members:
                paired_data.append({'name': name_map.get(m, str(m)), 'id': m, 'bonus': bonus})

            row = {
                'person1': name_map.get(members[0], ''),
                'id1': members[0],
                'person2': name_map.get(members[1], '') if len(members) > 1 else None,
                'id2': members[1] if len(members) > 1 else -1,
                'person3': name_map.get(members[2], '') if len(members) > 2 else None,
                'id3': members[2] if len(members) > 2 else -1,
            }
            avg_score = sum(e[2] for e in group['edges']) / len(group['edges'])
            avg_time = sum(e[3] for e in group['edges']) / len(group['edges'])
            row['score_overlap'] = round(avg_score, 3)
            row['time_overlap'] = round(avg_time, 3)
            pairs_output.append(row)

        self.df_paired_students = pd.DataFrame(paired_data) if paired_data else pd.DataFrame(columns=['name', 'id', 'bonus'])

        # Build first-attempt timestamp lookup for awardBonusPoints
        self.first_attempt_times = self._buildFirstAttemptTimes(student_ids, events_df, first_attempt_subs)

        # Save detected partners CSV
        df_detected = pd.DataFrame(pairs_output)
        detected_csv = self.config.data_path / f"{self.config.quiz_prefix}{self.canvas_quiz.id}_detected_partners_{today_str()}.csv"
        df_detected.to_csv(detected_csv, index=False)
        print(f"\nSaved detected partners to {detected_csv}")
        logger.info(f"Detected {len(groups)} partner groups, saved to {detected_csv}")

    def detectRetakers(self, min_attempts=3, min_days_between=1, bonus_amount=0.15):
        """Detect students who retook the quiz enough times with sufficient spacing to earn the retake bonus.

        A student qualifies if they have at least min_attempts submissions where each subsequent
        qualifying attempt is at least min_days_between day(s) after the previous one.
        """
        subs_df = self._loadAllSubmissions()
        name_map = dict(zip(self.quiz_df['id'], self.quiz_df['name']))

        if bonus_amount < 1.0:
            bonus = round(bonus_amount * self.canvas_quiz.points_possible, 2)
        else:
            bonus = bonus_amount

        retake_data = []
        for sid in subs_df['id'].unique():
            student_subs = subs_df[subs_df['id'] == sid].sort_values('timestamp')
            timestamps = pd.to_datetime(student_subs['timestamp']).tolist()

            # Count qualifying attempts: first always counts, then each subsequent one
            # must be at least min_days_between days after the previous qualifying attempt
            qualifying = [timestamps[0]]
            for ts in timestamps[1:]:
                if (ts - qualifying[-1]).total_seconds() >= min_days_between * 86400:
                    qualifying.append(ts)

            if len(qualifying) >= min_attempts:
                retake_data.append({
                    'name': name_map.get(sid, str(sid)),
                    'id': sid,
                    'retake_bonus': bonus,
                    'qualifying_attempts': len(qualifying),
                    'total_attempts': len(timestamps)
                })

        self.df_retake_students = pd.DataFrame(retake_data) if retake_data else pd.DataFrame(
            columns=['name', 'id', 'retake_bonus', 'qualifying_attempts', 'total_attempts'])

        print(f"\nDetected {len(retake_data)} student(s) qualifying for retake bonus "
              f"(>= {min_attempts} attempts, >= {min_days_between} day(s) apart):")
        for _, row in self.df_retake_students.iterrows():
            print(f"  {row['name']}: {row['qualifying_attempts']} qualifying attempts "
                  f"(of {row['total_attempts']} total)")

        retake_csv = self.config.data_path / f"{self.config.quiz_prefix}{self.canvas_quiz.id}_retake_qualified_{today_str()}.csv"
        self.df_retake_students.to_csv(retake_csv, index=False)
        print(f"\nSaved retake-qualified students to {retake_csv}")
        logger.info(f"Detected {len(retake_data)} retake-qualified students, saved to {retake_csv}")

    def _buildSubByQuestionRow(self, user_id, attempt_num, q_idx, qdata):
        """Build one row for the all_subs_by_question CSV from a Canvas submission_data entry.

        Canvas's per-submission submission_data does not reliably include points_possible;
        prefer the authoritative value parsed from the student_analysis CSV header.
        """
        qid = qdata.get('question_id')
        pp = self.question_points_possible.get(qid) if qid is not None else None
        if pp is None:
            pp = qdata.get('points_possible')
        return {
            'id': user_id,
            'attempt': attempt_num,
            'question': q_idx + 1,
            'question_id': qid,
            'points': qdata['points'],
            'points_possible': pp,
            'correct': qdata['correct'],
        }

    def _tryLoadRecentSubmissions(self, max_age_minutes=10):
        """Load cached submission CSVs if all three are recent; return ``True`` on hit.

        On a cache hit, populates ``self.all_submissions``,
        ``self.all_subs_by_question``, and ``self.all_subs_and_events`` from
        disk so the caller can skip ``getAllSubmissionsAndEvents``.
        """
        paths = _findRecentSubmissionCsvs(
            self.config.data_path,
            self.config.quiz_prefix,
            self.canvas_quiz.id,
            max_age_minutes=max_age_minutes,
        )
        if paths is None:
            return False
        submissions_csv, by_q_csv, events_csv = paths
        age_secs = int(datetime.now().timestamp() - min(p.stat().st_mtime for p in paths))
        msg = f"Reusing submissions fetched {age_secs}s ago (within {max_age_minutes}-min cache)."
        print(msg)
        logger.info(msg)
        self.all_submissions = pd.read_csv(submissions_csv)
        self.all_subs_by_question = pd.read_csv(by_q_csv)
        self.all_subs_and_events = pd.read_csv(events_csv)
        return True

    def getAllSubmissionsAndEvents(self):
        """Collect per-attempt submission history and events into three CSVs."""
        quiz_takers = self.quiz_df[['name', 'id']].copy()

        # Lists to collect data before creating DataFrames
        submissions_data = []
        subs_by_question_data = []
        subs_and_events_data = []

        n_total = self.n_students or 0
        question_types = {int(q.id): q.question_type for q in self.quiz_questions}
        subs = self.canvas_quiz.get_submissions(include=['submission_history'])
        for i, sub in enumerate(subs):
            self._spin(i, _fetchProgressLabel(i, n_total))
            if self.verbose:
                print(f"\nProcessing submission for student id {sub.user_id}")
            student_subs = self.canvas_course.canvas_course.get_multiple_submissions(
                student_ids=[sub.user_id],
                assignment_ids=[self.canvas_quiz.assignment_id],
                include=['submission_history'])[0]
            n_attempts = len(student_subs.submission_history)
            for a in range(n_attempts):
                attempt_data = student_subs.submission_history[a]
                attempt_num = attempt_data['attempt']

                # Compute raw score from per-question points to exclude any fudge points
                # that may have been added by a prior award-bonus run
                submission_data = attempt_data.get('submission_data', [])
                raw_score = sum(qdata['points'] for qdata in submission_data) if submission_data else attempt_data['score']

                if submission_data and abs(attempt_data['score'] - raw_score) >= 0.001:
                    logger.info(f"Student {sub.user_id} attempt {attempt_num}: Canvas score={attempt_data['score']}, "
                                f"raw score={raw_score} (fudge points excluded)")

                new_row = {
                    'id': sub.user_id,
                    'attempt': attempt_num,
                    'score': raw_score,
                    'timestamp': attempt_data['submitted_at']
                }
                submissions_data.append(new_row)

                # check that this an attempt/submission exists before trying to get all of the events for it
                if attempt_num is None:
                    break

                # now get question-level data for this attempt
                for q, qdata in enumerate(attempt_data['submission_data']):
                    subs_by_question_data.append(
                        self._buildSubByQuestionRow(sub.user_id, attempt_num, q, qdata)
                    )

                # see scratch_work.py for getting all events for this submission
                this_submission_events = sub.get_submission_events(attempt=attempt_num)

                try:
                    for event in this_submission_events:
                        subs_and_events_data.append(_event_row(sub.user_id, attempt_num, event, question_types))
                except Exception as e:
                    logger.warning(f"could not get events for student id {sub.user_id} for attempt {attempt_num}: {e}")
                    continue

        # Create DataFrames from the collected lists
        all_submissions = pd.DataFrame(submissions_data)
        all_subs_by_question = pd.DataFrame(subs_by_question_data)
        all_subs_and_events = _events_frame(subs_and_events_data)

        # do a full outer join of quiz_takers on 'id' to get names for the submission data
        if not all_submissions.empty:
            all_submissions = pd.merge(quiz_takers[['name', 'id']], all_submissions, on='id', how='inner')
        if not all_subs_by_question.empty:
            all_subs_by_question = pd.merge(quiz_takers[['name', 'id']], all_subs_by_question, on='id', how='inner')
        if not all_subs_and_events.empty:
            all_subs_and_events = pd.merge(quiz_takers[['name', 'id']], all_subs_and_events, on='id', how='inner')

        all_submissions_csv = self.config.data_path / f"{self.config.quiz_prefix}{self.canvas_quiz.id}_all_submissions_{today_str()}.csv"
        all_submissions.to_csv(all_submissions_csv, index=False)
        self._spin_done(f"Saved: {all_submissions_csv.name}")
        self.all_submissions = all_submissions

        all_subs_by_question_csv = self.config.data_path / f"{self.config.quiz_prefix}{self.canvas_quiz.id}_all_subs_by_question_{today_str()}.csv"
        all_subs_by_question.to_csv(all_subs_by_question_csv, index=False)
        print(f"  ✓ Saved: {all_subs_by_question_csv.name}")
        self.all_subs_by_question = all_subs_by_question

        all_sub_and_events_csv = self.config.data_path / f"{self.config.quiz_prefix}{self.canvas_quiz.id}_all_subs_and_events_{today_str()}.csv"
        all_subs_and_events.to_csv(all_sub_and_events_csv, index=False)
        print(f"  ✓ Saved: {all_sub_and_events_csv.name}")
        self.all_subs_and_events = all_subs_and_events

    def _populateTimestamps(self, quiz_summary, row_index, sub):
        """Fill in start/finish/minutes for a student row using first-attempt times if available."""
        first_times = getattr(self, 'first_attempt_times', {})
        if sub.user_id in first_times:
            fa = first_times[sub.user_id]
            quiz_summary.at[row_index, 'start'] = fa.get('start', 'n/a')
            quiz_summary.at[row_index, 'finish'] = fa.get('finish', 'n/a')
            quiz_summary.at[row_index, 'minutes'] = fa.get('minutes', 0.0)
        else:
            quiz_summary.at[row_index, 'start'] = sub.started_at
            quiz_summary.at[row_index, 'finish'] = sub.finished_at
            quiz_summary.at[row_index, 'minutes'] = sub.time_spent / 60.0

    def _confirmBonusAward(self, quiz_summary, submitted_ids):
        """Show what a live award-bonus run will change on Canvas and ask; True only on 'y'.

        Only students with a Canvas submission are counted, because the award loop walks
        the submissions; Ctrl-C or closed input at the prompt cancels.
        """
        global SEND_STOPPED_EARLY, TASK_CANCELLED
        awarded = quiz_summary[(quiz_summary['bonus'] > 0) & quiz_summary['id'].isin(submitted_ids)]
        if awarded.empty:
            return True
        total = awarded['bonus'].sum()
        print(f"\nAbout to award bonus points on Canvas for '{self.canvas_quiz.title}': "
              f"{len(awarded)} student(s), {total:g} point{'' if total == 1 else 's'} in total.")
        print("Canvas replaces (does not add to) a bonus already on an attempt, so a later partner-only "
              "or retake-only run won't add to this one and may replace it. Each student also gets a comment.")
        try:
            answer = input("Award these bonus points? [y/N]: ")
        except (EOFError, KeyboardInterrupt):
            print()   # end the prompt line that Ctrl-C / Ctrl-D left open
            SEND_STOPPED_EARLY = True   # exit 130, as for a stopped send
            answer = ''
        if answer.strip().lower() != 'y':
            print("Cancelled; nothing was changed on Canvas.")
            if not SEND_STOPPED_EARLY:
                TASK_CANCELLED = True
            return False
        return True

    def _detectedBonusIds(self):
        """Return the ids that partner and/or retake detection gave a bonus above 0.

        Detection can run on saved attempts, so an id here need not be in the fresh quiz report.
        """
        ids = set()
        for frame, column in ((getattr(self, 'df_paired_students', None), 'bonus'),
                              (getattr(self, 'df_retake_students', None), 'retake_bonus')):
            if frame is not None:
                ids.update(frame.loc[frame[column] > 0, 'id'].tolist())
        return ids

    def _warnBonusWithoutSubmission(self, quiz_summary, submitted_ids, subs_df):
        """Print the students who earned a bonus but have no Canvas submission to put it on.

        Starts from the ids detection gave a bonus, not from the quiz report: a qualifier found
        in saved attempts who has since left both the report and Canvas's submissions (the set
        ``submitted_ids``) has no row in ``quiz_summary``. Such a student is listed after the
        others, by the name the attempts data (``subs_df``) holds for them, or by id alone.
        """
        missing = self._detectedBonusIds() - submitted_ids
        in_report = quiz_summary[quiz_summary['id'].isin(missing)]
        listed = [f"{r['name']} (id: {r['id']})" for _, r in in_report.iterrows()]
        saved_names = {}
        if 'name' in subs_df.columns:
            named = subs_df.dropna(subset=['name'])
            saved_names = dict(zip(named['id'], named['name']))
        for sid in sorted(missing - set(quiz_summary['id'])):
            if sid in saved_names:
                listed.append(f"{saved_names[sid]} (id: {sid}, not in the quiz report)")
            else:
                listed.append(f"id: {sid} (not in the quiz report)")
        if listed:
            print(f"\nNote: {len(listed)} student(s) earned a bonus but have no Canvas submission, "
                  f"so none is awarded: {', '.join(listed)}")

    def awardBonusPoints(self, dry_run=False):
        """Award bonus points to students by setting fudge points (partner bonus, retake bonus, or both)."""
        has_partner = getattr(self, 'df_paired_students', None) is not None and not self.df_paired_students.empty
        has_retake = getattr(self, 'df_retake_students', None) is not None and not self.df_retake_students.empty
        if not has_partner and not has_retake:
            raise RuntimeError("detectPartners() and/or detectRetakers() must be called before awardBonusPoints()")

        # Load all_submissions to find each student's best attempt (highest score, latest attempt if tied)
        subs_df = self._loadAllSubmissions()
        subs_df = subs_df.sort_values(['id', 'score', 'attempt'], ascending=[True, True, True])
        best_attempts = subs_df.groupby('id').last()[['attempt']].rename(columns={'attempt': 'best_attempt'})
        best_attempt_map = best_attempts['best_attempt'].to_dict()

        quiz_summary = self.quiz_df[['name', 'id', 'n_correct', 'n_incorrect', 'score']].copy()

        # Merge in partner and retake bonuses
        quiz_summary['partner_bonus'] = 0.0
        quiz_summary['retake_bonus'] = 0.0

        if has_partner:
            partner_map = self.df_paired_students.set_index('id')['bonus']
            quiz_summary['partner_bonus'] = quiz_summary['id'].map(partner_map).fillna(0.0)

        if has_retake:
            retake_map = self.df_retake_students.set_index('id')['retake_bonus']
            quiz_summary['retake_bonus'] = quiz_summary['id'].map(retake_map).fillna(0.0)

        quiz_summary['bonus'] = quiz_summary['partner_bonus'] + quiz_summary['retake_bonus']

        # Create new columns for start, finish, minutes, and score_w_bonus
        quiz_summary['start'] = 'n/a'
        quiz_summary['finish'] = 'n/a'
        quiz_summary['minutes'] = 0.0
        # Until a bonus is given on Canvas, a student's score is unchanged (e.g. no Canvas submission to put it on).
        # astype(float): a whole-number score column would otherwise reject a fractional bonus (e.g. 8 + 1.5).
        quiz_summary['score_w_bonus'] = quiz_summary['score'].astype(float)
        quiz_summary['bonus_awarded'] = 0.0

        # Sort quiz_summary by the second word in 'name' column
        quiz_summary['lastname'] = quiz_summary['name'].str.split().str[1]
        quiz_summary.sort_values(by='lastname', inplace=True)
        quiz_summary.drop(columns='lastname', inplace=True)
        quiz_summary.reset_index(drop=True, inplace=True)

        # The awards walk Canvas submissions, so count and confirm against the same list.
        subs = list(self.canvas_quiz.get_submissions())
        submitted_ids = {sub.user_id for sub in subs}
        self._warnBonusWithoutSubmission(quiz_summary, submitted_ids, subs_df)

        if not dry_run and not self._confirmBonusAward(quiz_summary, submitted_ids):
            return

        # Get the Canvas Assignment corresponding to this quiz (needed for leaving submission comments)
        assignment = self.canvas_course.canvas_course.get_assignment(self.canvas_quiz.assignment_id)

        if dry_run:
            print("\n=== DRY RUN MODE - No changes will be made to Canvas ===\n")

        for sub in subs:
            # Get row from quiz_summary where column 'id' matches sub.user_id
            row = quiz_summary[quiz_summary['id'] == sub.user_id]
            if row.empty:
                # e.g. the Test Student: on Canvas but not in the quiz report, so there's no bonus to give
                logger.info(f"Skipping submission from user {sub.user_id}: not in the quiz report")
                continue

            # Canvas may return a lower score than the student_analysis report if the
            # student retook the quiz and did worse than on their best attempt(s); log a note when they differ.
            report_score = row['score'].values[0]
            if abs(sub.score - report_score) >= 0.001:
                student_name = quiz_summary.at[row.index[0], 'name']
                logger.info(f"Score differs for {student_name} (id: {sub.user_id}): "
                            f"Canvas={sub.score}, report={report_score} (likely a retake improvement)")

            self._populateTimestamps(quiz_summary, row.index[0], sub)

            # Check if bonus needs to be added
            bonus_val = row['bonus'].values[0]
            if bonus_val > 0:

                best_attempt = best_attempt_map.get(sub.user_id, sub.attempt)

                # Build a comment describing the bonus breakdown
                p_bonus = row['partner_bonus'].values[0]
                r_bonus = row['retake_bonus'].values[0]
                comment_text = _bonusCommentText(p_bonus, r_bonus, bonus_val)

                if dry_run:
                    student_name = quiz_summary.at[row.index[0], 'name']
                    parts = []
                    if p_bonus > 0:
                        parts.append(f"partner={p_bonus}")
                    if r_bonus > 0:
                        parts.append(f"retake={r_bonus}")
                    detail = ", ".join(parts)
                    attempt_note = f", attempt={best_attempt}" if best_attempt != sub.attempt else ""
                    print(f"  [DRY RUN] Would award {bonus_val} bonus points to {student_name} "
                          f"(id: {sub.user_id}, {detail}{attempt_note})")
                    print(f"            Comment: \"{comment_text}\"")
                    logger.info(f"[DRY RUN] Would award {bonus_val} bonus to student {sub.user_id}")
                else:
                    # Set points before fudge points are added
                    newattributes = {'excused?': True, 'score_before_regrade': sub.score}
                    sub.set_attributes(newattributes)

                    # Now set fudge points on the student's best attempt (combined partner + retake bonus)
                    update_obj = [{'attempt': best_attempt, 'fudge_points': bonus_val}]
                    sub.update_score_and_comments(quiz_submissions=update_obj)

                    # Leave a comment on the assignment submission describing the bonus
                    assgn_sub = assignment.get_submission(sub.user_id)
                    assgn_sub.edit(comment={'text_comment': comment_text})

                    if best_attempt != sub.attempt:
                        logger.info(f"Awarded {bonus_val} bonus to student {sub.user_id} "
                                    f"on best attempt {best_attempt} (latest was {sub.attempt})")
                    else:
                        logger.info(f"Awarded {bonus_val} bonus to student {sub.user_id}")

                quiz_summary.at[row.index[0], 'score_w_bonus'] = row['score'].values[0] + bonus_val
                quiz_summary.at[row.index[0], 'bonus_awarded'] = bonus_val

            else:
                quiz_summary.at[row.index[0], 'score_w_bonus'] = row['score'].values[0]

        suffix = "_dryrun" if dry_run else ""
        quiz_summary_csv = self.config.data_path / f"{self.config.quiz_prefix}{self.canvas_quiz.id}_scores_w_bonus{suffix}_{today_str()}.csv"
        quiz_summary.to_csv(quiz_summary_csv, index=False)

        if dry_run:
            print(f"\n[DRY RUN] No changes were made to Canvas. Review output: {quiz_summary_csv}")
        else:
            n_awarded = int((quiz_summary['bonus_awarded'] > 0).sum())
            print(f"\nAwarded bonus points to {n_awarded} student(s) on Canvas. Scores saved: {quiz_summary_csv}")
