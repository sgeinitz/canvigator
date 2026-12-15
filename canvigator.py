#!/usr/bin/env python3
import sys

# Tasks are organized into groups for the --help output. Within each group,
# tasks are ordered by their typical run order / dependency chain so an
# instructor reading the list top-to-bottom sees prerequisites before the
# tasks that depend on them.
task_groups = [
    ('Tasks for quizzes with peer instruction and retake incentives', [
        ('create-pairs', 'Create student pairings from quiz scores'),
        ('award-bonus', 'Award partner + retake bonus points for a quiz'),
        ('award-bonus-partner-only', 'Award only the partner bonus points'),
        ('award-bonus-retake-only', 'Award only the retake bonus points'),
    ]),
    ('Quiz Follow-up Questions: first steps (shared by both delivery methods)', [
        ('get-quiz-questions', 'Export quiz question content (use --tag to add the topic tags the follow-up tasks need)'),
        ('generate-follow-up-questions', 'Generate open-ended questions from a tagged quiz (requires get-quiz-questions --tag)'),
    ]),
    ('Quiz Follow-up Questions: deliver as a Canvas message (worded per student)', [
        ('send-follow-up-question', 'Send the instructor-selected follow-up question to every student who attempted the quiz'),
        ('assess-replies', 'Fetch the students\' replies from Canvas and assess them with a local LLM'),
        ('send-follow-up-assessments', 'Send instructor-curated assessment feedback back to students (requires assess-replies)'),
    ]),
    ('Quiz Follow-up Questions: deliver as a Canvas assignment (same question for every student)', [
        ('create-follow-up-assignment', 'Create a Canvas assignment for the instructor-selected follow-up question'),
        ('assess-follow-up-assignment', 'Download the students\' submissions from Canvas and assess them with a local LLM'),
        ('review-return-follow-up-assignment', 'Give your own verdict on each submission before the LLM\'s is shown, then return feedback + credit'),
    ]),
    ('Media Recording Check-Ins', [
        ('create-media-recording-assignment', 'Create a Canvas assignment that accepts only media_recording submissions'),
        ('get-media-recordings', 'Fetch + transcribe student audio submissions; review and grade each interactively (or use --auto-grade)'),
        ('analyze-media-recordings', 'Analyze transcripts: tag-grounded counts + LLM-extracted themes (requires get-media-recordings + a quiz tags CSV)'),
    ]),
    ('Miscellaneous tasks', [
        ('create-quiz', 'Create an unpublished placeholder quiz on Canvas'),
        ('export-anon-data', 'Export anonymized course data (no Canvas API needed)'),
        ('get-activity', 'Export student activity data'),
        ('get-quiz-submission-events', 'Export quiz submissions and events for a selected quiz (use --all for every quiz)'),
        ('get-conversations', 'Export Canvas conversations involving students in the selected course'),
        ('delete-old-conversations', 'Delete Canvas conversations older than N months (account-wide; default 6; override with --months/-m)'),
        ('get-gradebook', 'Export course gradebook'),
        ('get-roster', 'Export the full course roster (name, id, sis_id, enrollment_type)'),
        ('send-quiz-reminder', 'Send quiz reminder messages to students (use --all for one consolidated message across every published, future-due quiz)'),
        ('prep-class-digest', 'Synthesize a 1-page Markdown brief on cohort gaps from the last N days (default 7; override with --days/-n)'),
    ]),
]
task_descriptions = {name: desc for _, items in task_groups for name, desc in items}
tasks = list(task_descriptions.keys())


def print_help():
    """Print usage information with grouped task descriptions."""
    import canvigator_help as ch
    ch.print_global_help(task_groups)


def _run_assignment_task(task, course, canvas, canv_config, dry_run, auto_grade_flag, save_transcript=False):
    """Dispatch the media-recording-assignment tasks."""
    import canvigator_assignment as ca
    if task == 'create-media-recording-assignment':
        ca.createMediaRecordingAssignment(course)
        return
    assignment_choice = ca._selectMediaRecordingAssignment(course)
    print(f"\nSelected assignment: {assignment_choice.name}")
    cassign = ca.CanvigatorAssignment(canvas, course, assignment_choice, canv_config)
    if task == 'analyze-media-recordings':
        cassign.analyzeRecordings()
    else:
        cassign.getMediaRecordings(auto_grade=auto_grade_flag, dry_run=dry_run, save_transcript=save_transcript)


# Course-level tasks that need only `course` + a few primitives. Kept in a
# helper to keep the main if/elif chain under flake8's max-complexity limit.
COURSE_TASKS = frozenset({
    'get-activity', 'create-quiz', 'get-gradebook', 'get-roster',
    'get-conversations', 'prep-class-digest',
})


def _run_course_task(task, course, canv_config, n_days, cloud_questions):
    """Dispatch a course-level task that doesn't need quiz/assignment selection."""
    if task == 'get-activity':
        course.saveStudentActivity(canv_config.data_path)
    elif task == 'create-quiz':
        course.createQuiz()
    elif task == 'get-gradebook':
        course.exportGradebook(canv_config.data_path)
    elif task == 'get-roster':
        course.exportRoster(canv_config.data_path)
    elif task == 'get-conversations':
        course.exportConversations(canv_config.data_path)
    elif task == 'prep-class-digest':
        import canvigator_digest as cd
        cd.prepClassDigest(course, days=n_days, cloud_questions=cloud_questions)


def _stop_on_account_error(run, *args, **kwargs):
    """Run a task; if Ollama refuses the account (rejected key, no credit), report that and exit 1.

    The error says what to check, so its message is shown without the chained traceback. The
    blank print first ends the spinner line that the task may have left open.
    """
    from canvigator_llm import LLMAccountError
    try:
        return run(*args, **kwargs)
    except LLMAccountError as e:
        print()
        logger.error(str(e))
        print("\n*** Stopped: see the error above ***\n")
        sys.exit(1)


def _export_all_quiz_questions(canvas, course, course_choice, canv_config, tag):
    """Run get-quiz-questions for every published quiz: skip a quiz that fails, but stop on an account error."""
    from canvigator_llm import LLMAccountError
    all_course_quizzes = [q for q in course_choice.get_quizzes() if getattr(q, 'published', False)]
    print(f"\nFound {len(all_course_quizzes)} published quiz(zes).")
    not_exported = []
    for i, q in enumerate(all_course_quizzes, start=1):
        print(f"\n[{i}/{len(all_course_quizzes)}] {q.title}")
        quiz = cq.CanvigatorQuiz(canvas, course, q, canv_config, verbose=False, skip_student_data=True)
        try:
            quiz.getQuizQuestions(tag=tag)
        except LLMAccountError:
            raise  # every later quiz would fail the same way
        except RuntimeError as e:
            # e.g. tagging failed for every question in this quiz; the next quiz may still succeed
            print(f"\n  WARNING: Skipped '{q.title}': {e}")
            logger.warning(f"get-quiz-questions --all: skipped '{q.title}': {e}")
            not_exported.append(q.title)
    if not_exported:
        names = ", ".join(f"'{title}'" for title in not_exported)
        print(f"\n  WARNING: {len(not_exported)} of {len(all_course_quizzes)} quiz(zes) not exported: {names}")


def _run_quiz_task(task, quiz, dry_run, tag, reply_window_days, send_all=False, choose_model=False, save_transcript=False):
    """Dispatch a quiz-level task to the appropriate method."""
    if task == 'get-quiz-questions':
        quiz.getQuizQuestions(tag=tag)
    elif task == 'get-quiz-submission-events':
        quiz.generateQuestionHistograms()
        quiz.getAllSubmissionsAndEvents()
        quiz.generateFirstAttemptHistograms()
    elif task == 'assess-replies':
        chosen_model = None
        if choose_model:
            import canvigator_llm
            chosen_model = canvigator_llm.pickLocalGemmaModel()
        quiz.assessFollowUpReplies(
            reply_window_days=reply_window_days, chosen_model=chosen_model,
            save_transcript=save_transcript,
        )
    elif task == 'send-quiz-reminder':
        quiz.sendQuizReminders(dry_run=dry_run, send_all=send_all)
    elif task == 'send-follow-up-question':
        quiz.sendFollowUpQuestions(dry_run=dry_run, send_all=send_all)
    elif task == 'send-follow-up-assessments':
        quiz.sendFollowUpAssessments(dry_run=dry_run, send_all=send_all)
    elif task == 'create-pairs':
        quiz.openPresentCSV()
        quiz.generateDistanceMatrix(only_present=True)
        quiz.comparePairingMethods()
        quiz.createStudentPairings(method='med', write_csv=True)
    elif task == 'award-bonus':
        quiz.detectPartners()
        quiz.detectRetakers()
        quiz.awardBonusPoints(dry_run=dry_run)
    elif task == 'award-bonus-partner-only':
        quiz.detectPartners()
        quiz.awardBonusPoints(dry_run=dry_run)
    elif task == 'award-bonus-retake-only':
        quiz.detectRetakers()
        quiz.awardBonusPoints(dry_run=dry_run)


FOLLOWUP_ASSIGNMENT_TASKS = (
    'create-follow-up-assignment', 'assess-follow-up-assignment', 'review-return-follow-up-assignment',
)


def _run_followup_assignment_task(task, quiz, dry_run, choose_model=False, save_transcript=False):
    """Dispatch the tasks that deliver a follow-up question as a Canvas assignment."""
    import canvigator_followup as cf
    if task == 'create-follow-up-assignment':
        cf.createFollowUpAssignment(quiz, dry_run=dry_run)
    elif task == 'assess-follow-up-assignment':
        chosen_model = None
        if choose_model:
            import canvigator_llm
            chosen_model = canvigator_llm.pickLocalGemmaModel()
        cf.assessFollowUpAssignment(quiz, chosen_model=chosen_model, save_transcript=save_transcript)
    else:
        cf.reviewReturnFollowUpAssignment(quiz, dry_run=dry_run)


# Normalize short flag aliases to their long form so the rest of the parser
# can match a single canonical name per option.
_SHORT_TO_LONG = {
    '-d': '--dry-run',
    '-t': '--tag',
    '-a': '--all',
    '-c': '--crn',
    '-m': '--months',
    '-w': '--reply-window-days',
    '-g': '--auto-grade',
    '-n': '--days',
    '-q': '--cloud-questions',
    '-s': '--send-all',
    '-M': '--choose-model',
    '-S': '--save-transcript',
    '-h': '--help',
}
args = [_SHORT_TO_LONG.get(a, a) for a in sys.argv[1:]]

# --help is intentionally stripped before the rest of the parser so that
# `canvigator.py <task> --help` and `canvigator.py --help <task>` behave the
# same. The bare `canvigator.py --help` case falls through to the empty-args
# branch below, which prints global help.
help_requested = '--help' in args
while '--help' in args:
    args.remove('--help')

dry_run = '--dry-run' in args
while '--dry-run' in args:   # a repeated flag is harmless
    args.remove('--dry-run')

send_all = '--send-all' in args
while '--send-all' in args:   # a repeated flag is harmless
    args.remove('--send-all')

if dry_run and send_all:
    print("Error: --send-all/-s and --dry-run/-d are mutually exclusive.")
    sys.exit(1)

tag = '--tag' in args
while '--tag' in args:   # a repeated flag is harmless
    args.remove('--tag')

all_quizzes_flag = '--all' in args
while '--all' in args:   # a repeated flag is harmless
    args.remove('--all')

auto_grade_flag = '--auto-grade' in args
while '--auto-grade' in args:   # a repeated flag is harmless
    args.remove('--auto-grade')

cloud_questions_flag = '--cloud-questions' in args
while '--cloud-questions' in args:   # a repeated flag is harmless
    args.remove('--cloud-questions')

choose_model_flag = '--choose-model' in args
while '--choose-model' in args:   # a repeated flag is harmless
    args.remove('--choose-model')

save_transcript_flag = '--save-transcript' in args
while '--save-transcript' in args:   # a repeated flag is harmless
    args.remove('--save-transcript')

# A flag that takes a value can't be repeated: the two values could conflict
# (e.g. two CRNs), so stop and name it. `<task> --help` still shows help.
for _flag in ('--crn', '--consent', '--months', '--reply-window-days', '--days'):
    if args.count(_flag) > 1 and not help_requested:
        print(f"Error: {_flag} was given more than once; give it once.")
        sys.exit(1)

crn = None
if '--crn' in args:
    crn_idx = args.index('--crn')
    if crn_idx + 1 >= len(args):
        print("Error: --crn/-c requires a 5-digit CRN value")
        sys.exit(1)
    crn = args[crn_idx + 1]
    if not crn.isdigit() or len(crn) != 5:
        print(f"Error: CRN must be exactly 5 digits, got '{crn}'")
        sys.exit(1)
    args.pop(crn_idx)  # remove '--crn'
    args.pop(crn_idx)  # remove the CRN value

consent_csv = None
if '--consent' in args:
    c_idx = args.index('--consent')
    if c_idx + 1 >= len(args):
        print("Error: --consent requires the path to a CSV of consenting students")
        sys.exit(1)
    consent_csv = args[c_idx + 1]
    args.pop(c_idx)  # remove '--consent'
    args.pop(c_idx)  # remove the path

n_months = 6
if '--months' in args:
    m_idx = args.index('--months')
    if m_idx + 1 >= len(args):
        print("Error: --months/-m requires a numeric value (number of months)")
        sys.exit(1)
    try:
        n_months = int(args[m_idx + 1])
        if n_months < 1:
            raise ValueError
    except ValueError:
        print(f"Error: --months/-m must be a positive integer, got '{args[m_idx + 1]}'")
        sys.exit(1)
    args.pop(m_idx)  # remove '--months'
    args.pop(m_idx)  # remove the value

reply_window_days = 5
if '--reply-window-days' in args:
    rw_idx = args.index('--reply-window-days')
    if rw_idx + 1 >= len(args):
        print("Error: --reply-window-days/-w requires a numeric value")
        sys.exit(1)
    try:
        reply_window_days = int(args[rw_idx + 1])
        if reply_window_days < 1:
            raise ValueError
    except ValueError:
        print(f"Error: --reply-window-days/-w must be a positive integer, got '{args[rw_idx + 1]}'")
        sys.exit(1)
    args.pop(rw_idx)  # remove '--reply-window-days'
    args.pop(rw_idx)  # remove the value

n_days = 7
if '--days' in args:
    nd_idx = args.index('--days')
    if nd_idx + 1 >= len(args):
        print("Error: --days/-n requires a numeric value (number of days)")
        sys.exit(1)
    try:
        n_days = int(args[nd_idx + 1])
        if n_days < 1:
            raise ValueError
    except ValueError:
        print(f"Error: --days/-n must be a positive integer, got '{args[nd_idx + 1]}'")
        sys.exit(1)
    args.pop(nd_idx)  # remove '--days'
    args.pop(nd_idx)  # remove the value

if len(args) < 1:
    print_help()
    # Distinguish bare `canvigator.py --help` (success) from `canvigator.py`
    # with no args at all (usage error).
    sys.exit(0 if help_requested else 1)

task = args[0]

if task == "help":
    print_help()
    sys.exit(0)

if task not in tasks:
    print(f"Invalid task: '{task}'. Run with --help to see available tasks.")
    sys.exit(1)

if help_requested:
    import canvigator_help as ch
    ch.print_task_help(task)
    sys.exit(0)

# Every known flag has been removed from `args` above and no task takes a
# positional argument, so anything left over is a typo (e.g. `--dryrun`).
# Stop rather than run the task for real without it.
if len(args) > 1:
    print(f"Error: Unrecognized argument(s): {' '.join(args[1:])}. "
          f"Run 'python canvigator.py {task} --help' to see this task's options.")
    sys.exit(1)

# These tasks create things on Canvas and have no dry run; don't silently ignore -d.
NO_DRY_RUN_TASKS = frozenset({'create-quiz', 'create-media-recording-assignment'})
if dry_run and task in NO_DRY_RUN_TASKS:
    print(f"Error: {task} does not support --dry-run; it makes its changes on Canvas right away. "
          "Run it without --dry-run when you're ready.")
    sys.exit(1)


if consent_csv is not None and task != 'export-anon-data':
    print("Error: --consent applies only to export-anon-data.")
    sys.exit(1)

# export-anon-data works with local files only — no Canvas API needed
if task == 'export-anon-data':
    import logging
    from pathlib import Path
    import canvigator_utils as cu
    import canvigator_course as cc

    cu.setup_logging()
    logger = logging.getLogger(__name__)

    if consent_csv is not None and not Path(consent_csv).is_file():
        print(f"Error: consent file not found: {consent_csv}")
        sys.exit(1)

    data_base = Path.cwd() / "data"
    if not data_base.exists():
        print("No data directory found.")
        sys.exit(1)

    course_dirs = sorted([d for d in data_base.iterdir() if d.is_dir() and not d.name.startswith('.')])

    if crn:
        matches = [d for d in course_dirs if d.name.endswith(f"_{crn}")]
        if not matches:
            print(f"Error: No data directory found for CRN '{crn}'")
            sys.exit(1)
        course_data_path = matches[0]
    else:
        if not course_dirs:
            print("No course data directories found.")
            sys.exit(1)
        print("\nCourse data directories:")
        for i, d in enumerate(course_dirs, start=1):
            print(f"[ {i:2d} ] {d.name}")
        idx = cu.prompt_for_index("\nSelect course data directory: ", len(course_dirs) - 1)
        course_data_path = course_dirs[idx]

    print(f"\nSelected: {course_data_path.name}")
    cc.exportAnonymizedData(course_data_path, consent_csv=consent_csv)
    print("\n*** Done ***\n")
    sys.exit(0)

# delete-old-conversations is account-wide (Canvas conversations aren't course-scoped)
if task == 'delete-old-conversations':
    import os
    import logging
    import canvasapi
    import canvigator_utils as cu
    import canvigator_course as cc

    cu.setup_logging()
    logger = logging.getLogger(__name__)

    API_URL = os.environ.get("CANVAS_URL")
    API_KEY = os.environ.get("CANVAS_TOKEN")
    if not API_URL or not API_KEY:
        print("Error: CANVAS_URL and CANVAS_TOKEN must be set. Run 'source set_env.sh' first.")
        sys.exit(1)

    canvas = canvasapi.Canvas(API_URL, API_KEY)
    cc.deleteOldConversations(canvas, dry_run=dry_run, max_age_months=n_months)
    print("\n*** Done ***\n")
    sys.exit(0)

import os
import logging
import canvasapi
import canvigator_course as cc
import canvigator_quiz as cq
import canvigator_utils as cu

cu.setup_logging()
logger = logging.getLogger(__name__)

# User/instructor must first have created and downloaded a token in Canvas, and
# set up environment vars appropriately (e.g. 'source <file w/ canvas info>').
API_URL = os.environ.get("CANVAS_URL")
API_KEY = os.environ.get("CANVAS_TOKEN")
if not API_URL or not API_KEY:
    print("Error: CANVAS_URL and CANVAS_TOKEN must be set. Run 'source set_env.sh' first.")
    sys.exit(1)

canv_config = cu.CanvigatorConfig()

# Initialize a new Canvas object
canvas = canvasapi.Canvas(API_URL, API_KEY)

# Select course by CRN if provided, otherwise prompt user interactively
if crn:
    course_choice = cu.selectCourseByCRN(canvas, crn)
else:
    course_choice = cu.selectCourse(canvas)

print(f"\nSelected course: {course_choice.name}")

course = cc.CanvigatorCourse(canvas, course_choice, canv_config, verbose=False)

if task in COURSE_TASKS:
    _run_course_task(task, course, canv_config, n_days, cloud_questions_flag)

elif task == 'get-quiz-submission-events' and all_quizzes_flag:
    course.getAllQuizzesAndSubmissions()

elif task == 'send-quiz-reminder' and all_quizzes_flag:
    course.sendAllQuizReminders(dry_run=dry_run, send_all=send_all)

elif task in ('create-media-recording-assignment', 'get-media-recordings', 'analyze-media-recordings'):
    _run_assignment_task(task, course, canvas, canv_config, dry_run, auto_grade_flag, save_transcript=save_transcript_flag)

elif task == 'generate-follow-up-questions':
    # Driven by a pre-selected tagged-questions CSV, not a Canvas quiz
    tagged_csv = cu.selectCSVFromList(
        canv_config.data_path,
        'questions_w_tags',
        "\nSelect tagged questions CSV (using index in '[ ]'): ",
    )
    _stop_on_account_error(cq.generateOpenEndedQuestions, tagged_csv)

elif task == 'get-quiz-questions' and all_quizzes_flag:
    _stop_on_account_error(_export_all_quiz_questions, canvas, course, course_choice, canv_config, tag)

else:
    # All remaining tasks require quiz selection
    all_quizzes = list(course_choice.get_quizzes())
    if task == 'send-quiz-reminder':
        candidates = [q for q in all_quizzes if cu.is_quiz_open_for_reminder(q)]
        if not candidates:
            raise ValueError("No published quizzes with a future due date were found.")
    else:
        candidates = [q for q in all_quizzes if getattr(q, 'published', False)]
        if not candidates:
            raise ValueError("No published quizzes were found.")
    quiz_choice = cu.selectFromList(candidates, "quiz")
    print(f"\nSelected quiz: {quiz_choice.title}")
    skip = task in ('get-quiz-questions', 'assess-replies', 'send-follow-up-assessments') or task in FOLLOWUP_ASSIGNMENT_TASKS
    quiz = cq.CanvigatorQuiz(canvas, course, quiz_choice, canv_config, verbose=False, skip_student_data=skip)
    if task in FOLLOWUP_ASSIGNMENT_TASKS:
        _run_followup_assignment_task(
            task, quiz, dry_run, choose_model=choose_model_flag, save_transcript=save_transcript_flag,
        )
    else:
        _stop_on_account_error(
            _run_quiz_task, task, quiz, dry_run, tag, reply_window_days,
            send_all=send_all, choose_model=choose_model_flag, save_transcript=save_transcript_flag,
        )

if cq.SEND_STOPPED_EARLY:
    # Messages already sent were recorded; exit non-zero so the stop isn't mistaken for success.
    print("\n*** Exited early (code 130): see the messages above ***\n")
    sys.exit(130)

if cq.TASK_CANCELLED:
    print("\n*** Cancelled ***\n")
    sys.exit(0)

print("\n*** Done ***\n")
