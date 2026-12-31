"""Tests for canvigator utility functions and core algorithms."""
import hashlib
import subprocess
import pytest
import pandas as pd
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


@pytest.fixture(autouse=True)
def _clear_send_stopped_flag(monkeypatch):
    """Start every test with SEND_STOPPED_EARLY and TASK_CANCELLED clear, so one test can't leak into the next."""
    import canvigator_quiz as cq
    monkeypatch.setattr(cq, 'SEND_STOPPED_EARLY', False)
    monkeypatch.setattr(cq, 'TASK_CANCELLED', False, raising=False)


# ---------------------------------------------------------------------------
# canvigator_utils tests
# ---------------------------------------------------------------------------

class TestTodayStr:
    """Tests for today_str date formatting."""

    def test_format(self):
        """Verify today_str returns YYYYMMDD format."""
        from canvigator_utils import today_str
        result = today_str()
        assert len(result) == 8
        assert result.isdigit()
        # Should match today's actual date
        assert result == datetime.today().strftime('%Y%m%d')


class TestCanvigatorConfig:
    """Tests for CanvigatorConfig path management."""

    def test_default_paths(self):
        """Verify config initializes with cwd-relative data and figures paths."""
        from canvigator_utils import CanvigatorConfig
        config = CanvigatorConfig()
        assert config.data_path == Path.cwd() / "data"
        assert config.figures_path == Path.cwd() / "figures"
        assert config.quiz_prefix == "quiz"

    def test_modify_quiz_prefix(self):
        """Verify modifyQuizPrefix updates the prefix string."""
        from canvigator_utils import CanvigatorConfig
        config = CanvigatorConfig()
        config.modifyQuizPrefix("quiz3_")
        assert config.quiz_prefix == "quiz3_"

    def test_add_course_to_path(self, tmp_path):
        """Verify addCourseToPath appends course dir and creates directories."""
        from canvigator_utils import CanvigatorConfig
        config = CanvigatorConfig()
        config.data_path = tmp_path / "data"
        config.figures_path = tmp_path / "figures"
        config.data_path.mkdir()
        config.figures_path.mkdir()

        config.addCourseToPath("/cs3120_12345")
        assert config.data_path == tmp_path / "data" / "cs3120_12345"
        assert config.figures_path == tmp_path / "figures" / "cs3120_12345"
        assert config.data_path.exists()
        assert config.figures_path.exists()

    def test_add_course_to_path_idempotent(self, tmp_path):
        """Calling addCourseToPath when already at that dir does not nest."""
        from canvigator_utils import CanvigatorConfig
        config = CanvigatorConfig()
        config.data_path = tmp_path / "data" / "cs3120_12345"
        config.figures_path = tmp_path / "figures" / "cs3120_12345"
        config.data_path.mkdir(parents=True)
        config.figures_path.mkdir(parents=True)

        config.addCourseToPath("/cs3120_12345")
        # Should NOT nest: data/cs3120_12345/cs3120_12345
        assert config.data_path == tmp_path / "data" / "cs3120_12345"


class TestPromptForIndex:
    """Tests for prompt_for_index interactive input."""

    def test_valid_input(self):
        """Valid numeric input returns 0-based index."""
        from canvigator_utils import prompt_for_index
        with patch('builtins.input', return_value='2'):
            result = prompt_for_index("Pick: ", 4)
        assert result == 1

    def test_strips_non_digits(self):
        """Non-digit characters are stripped before parsing."""
        from canvigator_utils import prompt_for_index
        with patch('builtins.input', return_value='[ 3 ]'):
            result = prompt_for_index("Pick: ", 4)
        assert result == 2

    def test_retries_on_out_of_range(self):
        """Out-of-range input causes retry until valid."""
        from canvigator_utils import prompt_for_index
        with patch('builtins.input', side_effect=['99', '2']):
            result = prompt_for_index("Pick: ", 4)
        assert result == 1

    def test_retries_on_non_numeric(self):
        """Non-numeric input causes retry until valid."""
        from canvigator_utils import prompt_for_index
        with patch('builtins.input', side_effect=['abc', '1']):
            result = prompt_for_index("Pick: ", 4)
        assert result == 0

    @pytest.mark.parametrize('stop', [EOFError, KeyboardInterrupt])
    def test_ctrl_d_or_ctrl_c_cancels_without_a_traceback(self, stop, capsys):
        """Ctrl-D (EOFError) or Ctrl-C at a picker prints 'Cancelled.' and exits 130, not a traceback."""
        from canvigator_utils import prompt_for_index
        with patch('builtins.input', side_effect=stop()), pytest.raises(SystemExit) as exc:
            prompt_for_index("Pick: ", 4)
        assert exc.value.code == 130
        assert 'Cancelled.' in capsys.readouterr().out


class _StubQuiz:
    """Minimal stand-in for a canvasapi Quiz object."""

    def __init__(self, published=True, due_at=None):
        """Set published flag and due_at string for the stub."""
        self.published = published
        self.due_at = due_at


class TestIsQuizOpenForReminder:
    """Tests for is_quiz_open_for_reminder filter predicate."""

    def _now(self):
        """Return a frozen UTC reference timestamp for deterministic tests."""
        from datetime import timezone
        return datetime(2026, 4, 24, 12, 0, 0, tzinfo=timezone.utc)

    def test_published_with_future_due(self):
        """Published quiz with due_at after now returns True."""
        from canvigator_utils import is_quiz_open_for_reminder
        quiz = _StubQuiz(published=True, due_at="2026-04-25T12:00:00Z")
        assert is_quiz_open_for_reminder(quiz, now=self._now()) is True

    def test_published_with_past_due(self):
        """Published quiz with due_at before now returns False."""
        from canvigator_utils import is_quiz_open_for_reminder
        quiz = _StubQuiz(published=True, due_at="2026-04-23T12:00:00Z")
        assert is_quiz_open_for_reminder(quiz, now=self._now()) is False

    def test_unpublished_with_future_due(self):
        """Unpublished quiz returns False even with future due_at."""
        from canvigator_utils import is_quiz_open_for_reminder
        quiz = _StubQuiz(published=False, due_at="2026-04-25T12:00:00Z")
        assert is_quiz_open_for_reminder(quiz, now=self._now()) is False

    def test_due_at_none(self):
        """Quiz with due_at=None returns False."""
        from canvigator_utils import is_quiz_open_for_reminder
        quiz = _StubQuiz(published=True, due_at=None)
        assert is_quiz_open_for_reminder(quiz, now=self._now()) is False

    def test_due_at_empty_string(self):
        """Quiz with empty due_at returns False."""
        from canvigator_utils import is_quiz_open_for_reminder
        quiz = _StubQuiz(published=True, due_at="")
        assert is_quiz_open_for_reminder(quiz, now=self._now()) is False

    def test_due_at_malformed(self):
        """Malformed due_at strings are treated as not-open rather than raising."""
        from canvigator_utils import is_quiz_open_for_reminder
        quiz = _StubQuiz(published=True, due_at="not-a-date")
        assert is_quiz_open_for_reminder(quiz, now=self._now()) is False

    def test_due_at_exactly_now(self):
        """due_at equal to now is not strictly future, so returns False."""
        from canvigator_utils import is_quiz_open_for_reminder
        quiz = _StubQuiz(published=True, due_at="2026-04-24T12:00:00Z")
        assert is_quiz_open_for_reminder(quiz, now=self._now()) is False


class TestSelectCourse:
    """Tests for selectCourse handling of the course list returned by Canvas."""

    def _canvas(self):
        """Return a mock Canvas whose course list includes an access-restricted stub."""
        restricted = SimpleNamespace(id=107625, access_restricted_by_date=True)
        current = SimpleNamespace(id=1, name="Current Course", end_at=None)
        past = SimpleNamespace(id=2, name="Past Course", end_at="2020-01-01T00:00:00Z")
        canvas = MagicMock()
        canvas.get_courses.return_value = [restricted, current, past]
        canvas.get_course.side_effect = lambda cid: SimpleNamespace(id=cid, name=f"Course {cid}")
        return canvas

    def test_skips_access_restricted_course(self):
        """A stub course with no end_at/name is skipped instead of exiting."""
        from canvigator_utils import selectCourse
        canvas = self._canvas()

        with patch('canvigator_utils.prompt_for_index', side_effect=[0, 0]):
            result = selectCourse(canvas)

        canvas.get_course.assert_called_once_with(1)
        assert result.id == 1

    def test_past_courses_exclude_restricted_stub(self):
        """The restricted stub is not counted as a past course either."""
        from canvigator_utils import selectCourse
        canvas = self._canvas()

        with patch('canvigator_utils.prompt_for_index', side_effect=[1, 0]):
            result = selectCourse(canvas)

        canvas.get_course.assert_called_once_with(2)
        assert result.id == 2


# ---------------------------------------------------------------------------
# canvigator_course path-derivation tests
# ---------------------------------------------------------------------------

class TestCourseCodeToPath:
    """Tests for canvigator_course._courseCodeToPath."""

    def test_canonical_four_part_code(self):
        """The canonical 'SUBJ-NUM-SEC-CRN' code maps to '/subjnum_crn'."""
        from canvigator_course import _courseCodeToPath
        assert _courseCodeToPath('CSI-3300-001-12345') == '/csi3300_12345'

    def test_no_hyphen_code_does_not_crash(self):
        """A code with no hyphens falls back to the sanitized whole code (regression)."""
        from canvigator_course import _courseCodeToPath
        assert _courseCodeToPath('MATH101') == '/math101'

    def test_space_separated_code_does_not_crash(self):
        """A space-separated code with no hyphens is sanitized (spaces removed)."""
        from canvigator_course import _courseCodeToPath
        assert _courseCodeToPath('CS 3120 Spring 2026') == '/cs3120spring2026'

    def test_two_part_code_preserves_legacy_mapping(self):
        """A two-part code keeps the existing subject+number + last-5 mapping."""
        from canvigator_course import _courseCodeToPath
        # last-5 of 'CS-3120' is '-3120'; preserved for backward compatibility.
        assert _courseCodeToPath('CS-3120') == '/cs3120_-3120'

    def test_none_and_empty_are_safe(self):
        """A None or empty course_code yields '/' without raising."""
        from canvigator_course import _courseCodeToPath
        assert _courseCodeToPath(None) == '/'
        assert _courseCodeToPath('') == '/'


# ---------------------------------------------------------------------------
# canvigator_course anonymization tests
# ---------------------------------------------------------------------------

class TestMakeAnonId:
    """Tests for _make_anon_id hashing function."""

    def test_deterministic(self):
        """Same input always produces the same anon ID."""
        from canvigator_course import _make_anon_id
        assert _make_anon_id(12345) == _make_anon_id(12345)

    def test_different_inputs_differ(self):
        """Different student IDs produce different anon IDs."""
        from canvigator_course import _make_anon_id
        assert _make_anon_id(12345) != _make_anon_id(67890)

    def test_max_10_digits(self):
        """Anon ID is at most 10 digits."""
        from canvigator_course import _make_anon_id
        for sid in [1, 999999, 123456789]:
            result = _make_anon_id(sid)
            assert 0 <= result < 10_000_000_000

    def test_matches_sha256(self, monkeypatch):
        """Without CANVIGATOR_ANON_KEY the hash matches the plain SHA-256 derivation (earlier exports)."""
        from canvigator_course import _make_anon_id
        monkeypatch.delenv('CANVIGATOR_ANON_KEY', raising=False)
        sid = 42
        expected = int(hashlib.sha256(str(sid).encode()).hexdigest(), 16) % 10_000_000_000
        assert _make_anon_id(sid) == expected

    def test_keyed_hash_uses_hmac(self, monkeypatch):
        """With CANVIGATOR_ANON_KEY set the id is an HMAC-SHA256, different from the unkeyed hash."""
        import hmac
        from canvigator_course import _make_anon_id
        monkeypatch.delenv('CANVIGATOR_ANON_KEY', raising=False)
        unkeyed = _make_anon_id(42)
        monkeypatch.setenv('CANVIGATOR_ANON_KEY', 'secret')
        expected = int(hmac.new(b'secret', b'42', hashlib.sha256).hexdigest(), 16) % 10_000_000_000
        assert _make_anon_id(42) == expected
        assert _make_anon_id(42) == _make_anon_id(42)
        assert expected != unkeyed


class TestCollectStudentIds:
    """Tests for _collectStudentIds CSV scanning."""

    def test_standard_csv(self, tmp_path):
        """Collects IDs from a standard name/id CSV."""
        from canvigator_course import _collectStudentIds
        csv_file = tmp_path / "students.csv"
        df = pd.DataFrame({'name': ['Alice', 'Bob'], 'id': [100, 200]})
        df.to_csv(csv_file, index=False)

        result = _collectStudentIds([csv_file])
        assert 100 in result
        assert 200 in result
        assert result[100]['name'] == 'Alice'

    def test_pairing_csv(self, tmp_path):
        """Collects IDs from pairing-style person1/id1 columns."""
        from canvigator_course import _collectStudentIds
        csv_file = tmp_path / "pairings.csv"
        df = pd.DataFrame({
            'person1': ['Alice'], 'id1': [100],
            'person2': ['Bob'], 'id2': [200],
            'person3': [None], 'id3': [-1],
            'distance': [1.5]
        })
        df.to_csv(csv_file, index=False)

        result = _collectStudentIds([csv_file])
        assert 100 in result
        assert 200 in result
        # id3=-1 should be excluded
        assert -1 not in result

    def test_sis_id_preserved(self, tmp_path):
        """sis_id column is captured when present."""
        from canvigator_course import _collectStudentIds
        csv_file = tmp_path / "with_sis.csv"
        df = pd.DataFrame({'name': ['Alice'], 'id': [100], 'sis_id': ['A001']})
        df.to_csv(csv_file, index=False)

        result = _collectStudentIds([csv_file])
        assert result[100]['sis_id'] == 'A001'

    def test_multiple_files_dedup(self, tmp_path):
        """Same student appearing in multiple files is not duplicated."""
        from canvigator_course import _collectStudentIds
        f1 = tmp_path / "a.csv"
        f2 = tmp_path / "b.csv"
        pd.DataFrame({'name': ['Alice'], 'id': [100]}).to_csv(f1, index=False)
        pd.DataFrame({'name': ['Alice'], 'id': [100]}).to_csv(f2, index=False)

        result = _collectStudentIds([f1, f2])
        assert len(result) == 1

    def test_gradebook_csv(self, tmp_path):
        """Collects IDs from gradebook-style name/id columns."""
        from canvigator_course import _collectStudentIds
        csv_file = tmp_path / "gradebook.csv"
        df = pd.DataFrame({
            'name': ['Alice', 'Bob'],
            'sortable_name': ['Smith, Alice', 'Jones, Bob'],
            'id': [100, 200],
            'assignment_name': ['Quiz 1', 'Quiz 1'],
            'score': [95, 87],
        })
        df.to_csv(csv_file, index=False)

        result = _collectStudentIds([csv_file])
        assert 100 in result
        assert 200 in result
        assert result[100]['name'] == 'Alice'


class TestAnonymizeCsvFile:
    """Tests for _anonymizeCsvFile anonymization logic."""

    def test_standard_file(self, tmp_path):
        """Standard CSV: name/id replaced with anon_id, name and id columns dropped."""
        from canvigator_course import _anonymizeCsvFile
        csv_file = tmp_path / "input.csv"
        anon_dir = tmp_path / "anon"
        anon_dir.mkdir()

        df = pd.DataFrame({'name': ['Alice', 'Bob'], 'id': [100, 200], 'score': [95, 87]})
        df.to_csv(csv_file, index=False)

        id_to_anon = {100: 1111111111, 200: 2222222222}
        modified = _anonymizeCsvFile(csv_file, anon_dir, id_to_anon)

        assert modified is True
        result = pd.read_csv(anon_dir / "input.csv")
        assert 'name' not in result.columns
        assert 'id' not in result.columns
        assert 'anon_id' in result.columns
        assert list(result['anon_id']) == [1111111111, 2222222222]
        assert list(result['score']) == [95, 87]

    def test_pairing_file(self, tmp_path):
        """Pairing CSV: person1/id1 columns replaced with anon_id1."""
        from canvigator_course import _anonymizeCsvFile
        csv_file = tmp_path / "pairs.csv"
        anon_dir = tmp_path / "anon"
        anon_dir.mkdir()

        df = pd.DataFrame({
            'person1': ['Alice'], 'id1': [100],
            'person2': ['Bob'], 'id2': [200],
            'distance': [1.5]
        })
        df.to_csv(csv_file, index=False)

        id_to_anon = {100: 1111111111, 200: 2222222222}
        modified = _anonymizeCsvFile(csv_file, anon_dir, id_to_anon)

        assert modified is True
        result = pd.read_csv(anon_dir / "pairs.csv")
        assert 'person1' not in result.columns
        assert 'id1' not in result.columns
        assert 'anon_id1' in result.columns
        assert 'anon_id2' in result.columns

    def test_gradebook_file(self, tmp_path):
        """Gradebook CSV: name/sortable_name/id replaced with anon_id."""
        from canvigator_course import _anonymizeCsvFile
        csv_file = tmp_path / "gradebook_20240101.csv"
        anon_dir = tmp_path / "anon"
        anon_dir.mkdir()

        df = pd.DataFrame({
            'name': ['Alice', 'Bob'],
            'sortable_name': ['Smith, Alice', 'Jones, Bob'],
            'id': [100, 200],
            'assignment_name': ['Quiz 1', 'Quiz 1'],
            'assignment_id': [10, 10],
            'points_possible': [100, 100],
            'grade': ['95', '87'],
            'score': [95, 87],
        })
        df.to_csv(csv_file, index=False)

        id_to_anon = {100: 1111111111, 200: 2222222222}
        modified = _anonymizeCsvFile(csv_file, anon_dir, id_to_anon)

        assert modified is True
        result = pd.read_csv(anon_dir / "gradebook_20240101.csv")
        assert 'name' not in result.columns
        assert 'sortable_name' not in result.columns
        assert 'id' not in result.columns
        assert 'anon_id' in result.columns
        assert list(result['anon_id']) == [1111111111, 2222222222]
        assert list(result['score']) == [95, 87]

    def test_unrelated_file_not_modified(self, tmp_path):
        """CSV without name/id or pairing columns passes through unmodified."""
        from canvigator_course import _anonymizeCsvFile
        csv_file = tmp_path / "other.csv"
        anon_dir = tmp_path / "anon"
        anon_dir.mkdir()

        df = pd.DataFrame({'metric': ['latency'], 'value': [42]})
        df.to_csv(csv_file, index=False)

        id_to_anon = {}
        modified = _anonymizeCsvFile(csv_file, anon_dir, id_to_anon)

        assert modified is False
        result = pd.read_csv(anon_dir / "other.csv")
        assert list(result.columns) == ['metric', 'value']

    def test_events_question_ids_unchanged(self, tmp_path):
        """Question ids beside blank cells are copied as written, not as '11526075.0'."""
        from canvigator_course import _anonymizeCsvFile
        from canvigator_quiz import _events_frame
        anon_dir = tmp_path / "anon"
        anon_dir.mkdir()
        blurred = {'id': 100, 'attempt': 1, 'event': 'page_blurred', 'timestamp': 't', 'question_id': None,
                   'question_ids': '', 'blank_question_ids': ''}
        single = {**blurred, 'event': 'question_answered', 'question_id': 11526075,
                  'question_ids': '11526075', 'blank_question_ids': '11526075'}
        several = {**single, 'question_ids': '11526075;11526076'}

        # One multi-id event makes pandas read the whole column as text, so check files with and without one.
        for fname, rows in (('single.csv', [blurred, single]), ('several.csv', [blurred, single, several])):
            df = _events_frame(rows)
            df.insert(0, 'name', 'Alice')
            df.to_csv(tmp_path / fname, index=False)
            _anonymizeCsvFile(tmp_path / fname, anon_dir, {100: 111})

        header = 'anon_id,attempt,event,timestamp,question_id,question_ids,blank_question_ids\n'
        expected = header + '111,1,page_blurred,t,,,\n111,1,question_answered,t,11526075,11526075,11526075\n'
        assert (anon_dir / 'single.csv').read_text() == expected
        assert (anon_dir / 'several.csv').read_text() == (
            expected + '111,1,question_answered,t,11526075,11526075;11526076,11526075\n')

    def test_conversation_id_with_gap_unchanged(self, tmp_path):
        """A conversation_id too large for a float keeps every digit when another row has none."""
        from canvigator_course import _anonymizeCsvFile
        csv_file = tmp_path / "quiz_followup_sent_20270101.csv"
        anon_dir = tmp_path / "anon"
        anon_dir.mkdir()
        csv_file.write_text('student_id,student_name,question_id,conversation_id\n'
                            '100,Alice,7,12340000000000567\n200,Bob,7,\n')

        _anonymizeCsvFile(csv_file, anon_dir, {100: 111, 200: 222})

        assert (anon_dir / csv_file.name).read_text() == (
            'anon_id,question_id,conversation_id\n111,7,12340000000000567\n222,7,\n')


# ---------------------------------------------------------------------------
# canvigator_quiz algorithm tests
# ---------------------------------------------------------------------------

class TestGroupPartnerEdges:
    """Tests for _groupPartnerEdges union-find grouping."""

    def _make_quiz(self):
        """Create a minimal CanvigatorQuiz-like object with just the method we need."""
        from canvigator_quiz import CanvigatorQuiz

        class Dummy:
            pass

        dummy = Dummy()
        dummy._groupPartnerEdges = CanvigatorQuiz._groupPartnerEdges.__get__(dummy)
        return dummy

    def test_single_pair(self):
        """Single edge produces one group with two members."""
        quiz = self._make_quiz()
        edges = [(1, 2, 0.9, 0.85)]
        groups = quiz._groupPartnerEdges([1, 2, 3], edges)
        assert len(groups) == 1
        group = list(groups.values())[0]
        assert group['members'] == {1, 2}

    def test_two_disjoint_pairs(self):
        """Two separate edges produce two groups."""
        quiz = self._make_quiz()
        edges = [(1, 2, 0.9, 0.85), (3, 4, 0.95, 0.9)]
        groups = quiz._groupPartnerEdges([1, 2, 3, 4], edges)
        assert len(groups) == 2

    def test_triple_from_chain(self):
        """Edges (1,2) and (2,3) merge into a single group of three."""
        quiz = self._make_quiz()
        edges = [(1, 2, 0.9, 0.85), (2, 3, 0.9, 0.85)]
        groups = quiz._groupPartnerEdges([1, 2, 3], edges)
        assert len(groups) == 1
        group = list(groups.values())[0]
        assert group['members'] == {1, 2, 3}

    def test_no_edges(self):
        """No edges produces no groups."""
        quiz = self._make_quiz()
        groups = quiz._groupPartnerEdges([1, 2, 3], [])
        assert len(groups) == 0


class TestFindMatchingPairs:
    """Tests for _findMatchingPairs score/timestamp comparison."""

    def _make_quiz(self):
        """Create a minimal object with the _findMatchingPairs method."""
        from canvigator_quiz import CanvigatorQuiz

        class Dummy:
            pass

        dummy = Dummy()
        dummy._findMatchingPairs = CanvigatorQuiz._findMatchingPairs.__get__(dummy)
        return dummy

    def test_identical_students_detected(self):
        """Two students with identical scores and close timestamps are paired."""
        quiz = self._make_quiz()
        base = datetime(2024, 1, 1, 10, 0, 0)
        student_scores = {
            1: {1: 1.0, 2: 0.0, 3: 1.0, 4: 1.0, 5: 0.0},
            2: {1: 1.0, 2: 0.0, 3: 1.0, 4: 1.0, 5: 0.0},
        }
        # Need >= n_questions * time_overlap_threshold timestamps to match (5 * 0.8 = 4)
        from datetime import timedelta
        student_timestamps = {
            1: [base + timedelta(seconds=i) for i in range(5)],
            2: [base + timedelta(seconds=i) for i in range(5)],
        }
        edges = quiz._findMatchingPairs(
            [1, 2], student_scores, student_timestamps,
            n_questions=5, score_threshold=0.8,
            time_threshold_secs=10, time_overlap_threshold=0.8
        )
        assert len(edges) == 1
        assert edges[0][0] == 1 and edges[0][1] == 2

    def test_different_students_not_paired(self):
        """Students with very different scores are not paired."""
        quiz = self._make_quiz()
        base = datetime(2024, 1, 1, 10, 0, 0)
        student_scores = {
            1: {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0},
            2: {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0},
        }
        student_timestamps = {
            1: [base],
            2: [base],
        }
        edges = quiz._findMatchingPairs(
            [1, 2], student_scores, student_timestamps,
            n_questions=5, score_threshold=0.8,
            time_threshold_secs=10, time_overlap_threshold=0.8
        )
        assert len(edges) == 0

    def test_close_scores_distant_times_not_paired(self):
        """Matching scores but timestamps too far apart are not paired."""
        quiz = self._make_quiz()
        from datetime import timedelta
        base = datetime(2024, 1, 1, 10, 0, 0)
        student_scores = {
            1: {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0},
            2: {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0},
        }
        # Timestamps 1 hour apart
        student_timestamps = {
            1: [base],
            2: [base + timedelta(hours=1)],
        }
        edges = quiz._findMatchingPairs(
            [1, 2], student_scores, student_timestamps,
            n_questions=5, score_threshold=0.8,
            time_threshold_secs=10, time_overlap_threshold=0.8
        )
        assert len(edges) == 0


class TestCreateStudentPairings:
    """Tests for createStudentPairings pairing algorithm."""

    def _make_quiz_with_matrix(self, dist_matrix):
        """Create a minimal object with createStudentPairings and a distance matrix."""
        from canvigator_quiz import CanvigatorQuiz

        class Dummy:
            pass

        dummy = Dummy()
        dummy.createStudentPairings = CanvigatorQuiz.createStudentPairings.__get__(dummy)
        dummy.dist_matrix = dist_matrix
        dummy.verbose = False
        dummy.writePairingsCSV = lambda *a, **k: None
        return dummy

    def test_four_students_produces_two_pairs(self):
        """Four students yield exactly two pairs."""
        ids = [1, 2, 3, 4]
        dm = pd.DataFrame(0.0, index=ids, columns=ids)
        # Set some distances
        dm.loc[1, 2] = dm.loc[2, 1] = 3.0
        dm.loc[1, 3] = dm.loc[3, 1] = 1.0
        dm.loc[1, 4] = dm.loc[4, 1] = 2.0
        dm.loc[2, 3] = dm.loc[3, 2] = 2.5
        dm.loc[2, 4] = dm.loc[4, 2] = 1.5
        dm.loc[3, 4] = dm.loc[4, 3] = 2.0

        quiz = self._make_quiz_with_matrix(dm)
        pairs = quiz.createStudentPairings(method='med', write_csv=False)
        assert len(pairs) == 2

        # Every student appears exactly once
        all_ids = set()
        for p in pairs:
            for member in p[:-1]:  # last element is distance
                all_ids.add(member)
        assert all_ids == {1, 2, 3, 4}

    def test_odd_students_produces_one_triple(self):
        """Five students yield two pairs where one is a triple."""
        ids = [1, 2, 3, 4, 5]
        dm = pd.DataFrame(1.0, index=ids, columns=ids)
        for i in ids:
            dm.loc[i, i] = 0.0
        # Make one pair very strong
        dm.loc[1, 2] = dm.loc[2, 1] = 3.0
        dm.loc[3, 4] = dm.loc[4, 3] = 2.5

        quiz = self._make_quiz_with_matrix(dm)
        pairs = quiz.createStudentPairings(method='med', write_csv=False)
        assert len(pairs) == 2

        # One pair should have 3 members (triple) and one has 2
        sizes = sorted(len(p) - 1 for p in pairs)  # subtract 1 for distance element
        assert sizes == [2, 3]

    def test_raises_without_matrix(self):
        """Calling without distance matrix raises RuntimeError."""
        from canvigator_quiz import CanvigatorQuiz

        class Dummy:
            pass

        dummy = Dummy()
        dummy.createStudentPairings = CanvigatorQuiz.createStudentPairings.__get__(dummy)
        dummy.dist_matrix = None
        dummy.verbose = False
        with pytest.raises(RuntimeError, match="generateDistanceMatrix"):
            dummy.createStudentPairings(method='med', write_csv=False)

    def test_all_methods_valid(self):
        """All four pairing methods (med, max, min, rand) produce valid results."""
        ids = [1, 2, 3, 4]
        dm = pd.DataFrame(0.0, index=ids, columns=ids)
        dm.loc[1, 2] = dm.loc[2, 1] = 3.0
        dm.loc[1, 3] = dm.loc[3, 1] = 1.0
        dm.loc[1, 4] = dm.loc[4, 1] = 2.0
        dm.loc[2, 3] = dm.loc[3, 2] = 2.5
        dm.loc[2, 4] = dm.loc[4, 2] = 1.5
        dm.loc[3, 4] = dm.loc[4, 3] = 2.0

        for method in ['med', 'max', 'min', 'rand']:
            quiz = self._make_quiz_with_matrix(dm)
            pairs = quiz.createStudentPairings(method=method, write_csv=False)
            assert len(pairs) == 2
            all_ids = set()
            for p in pairs:
                for member in p[:-1]:
                    all_ids.add(member)
            assert all_ids == {1, 2, 3, 4}, f"Method {method} didn't pair all students"

    def test_invalid_method_raises(self):
        """Invalid method name raises ValueError."""
        ids = [1, 2, 3, 4]
        dm = pd.DataFrame(1.0, index=ids, columns=ids)
        for i in ids:
            dm.loc[i, i] = 0.0

        quiz = self._make_quiz_with_matrix(dm)
        with pytest.raises(ValueError, match="invalid method"):
            quiz.createStudentPairings(method='bogus', write_csv=False)


class TestSelectCSVFromList:
    """Tests for selectCSVFromList file selection."""

    def test_finds_matching_files(self, tmp_path):
        """Selects matching CSV by keyword and user input."""
        from canvigator_utils import selectCSVFromList
        (tmp_path / "quiz1_present_20240101.csv").write_text("a,b\n1,2\n")
        (tmp_path / "quiz1_present_20240102.csv").write_text("a,b\n1,2\n")
        (tmp_path / "quiz1_scores.csv").write_text("a,b\n1,2\n")

        with patch('canvigator_utils.prompt_for_index', return_value=0):
            result = selectCSVFromList(str(tmp_path), 'present', "Pick: ")
        assert result.name == "quiz1_present_20240101.csv"

    def test_no_match_raises(self, tmp_path):
        """Raises FileNotFoundError when no files match keyword."""
        from canvigator_utils import selectCSVFromList
        (tmp_path / "unrelated.csv").write_text("a\n1\n")

        with pytest.raises(FileNotFoundError, match="No CSV files"):
            selectCSVFromList(str(tmp_path), 'present', "Pick: ")


# ---------------------------------------------------------------------------
# canvigator_llm tests
# ---------------------------------------------------------------------------

class TestStripHtml:
    """Tests for _strip_html HTML-to-text conversion."""

    def test_empty(self):
        """Empty/None input yields empty string."""
        from canvigator_llm import _strip_html
        assert _strip_html("") == ""
        assert _strip_html(None) == ""

    def test_strips_tags(self):
        """Tags are removed and entities unescaped."""
        from canvigator_llm import _strip_html
        result = _strip_html("<p>What is <b>2 &amp; 3</b>?</p>")
        assert result == "What is 2 & 3?"

    def test_converts_breaks(self):
        """Break and closing-p tags become newlines."""
        from canvigator_llm import _strip_html
        result = _strip_html("line1<br>line2<br/>line3")
        assert "line1" in result and "line2" in result and "line3" in result
        assert "<br" not in result

    def test_collapses_whitespace(self):
        """Runs of spaces are collapsed."""
        from canvigator_llm import _strip_html
        assert _strip_html("a    b   c") == "a b c"

    def test_handles_nan_and_other_non_strings(self):
        """Non-string inputs (NaN, ints, lists) yield empty string instead of crashing.

        pd.read_csv returns NaN (a float) for empty cells; bool(NaN) is True so
        the historical `if not text` check let NaN through to the regex, which
        crashed with 'expected string or bytes-like object, got float'.
        """
        from canvigator_llm import _strip_html
        assert _strip_html(float('nan')) == ""
        assert _strip_html(0) == ""
        assert _strip_html(123) == ""
        assert _strip_html([]) == ""


class TestParseTags:
    """Tests for _parse_tags response parser."""

    def test_empty(self):
        """Empty response yields empty list."""
        from canvigator_llm import _parse_tags
        assert _parse_tags("") == []
        assert _parse_tags(None) == []

    def test_basic(self):
        """Comma-separated tags are lowercased and stripped."""
        from canvigator_llm import _parse_tags
        assert _parse_tags("Recursion, Base Case, Stack") == ["recursion", "base case", "stack"]

    def test_truncates_to_three(self):
        """Only the first three unique tags are kept."""
        from canvigator_llm import _parse_tags
        result = _parse_tags("a, b, c, d, e")
        assert result == ["a", "b", "c"]

    def test_dedupes(self):
        """Duplicate tags collapse."""
        from canvigator_llm import _parse_tags
        assert _parse_tags("loops, loops, iteration") == ["loops", "iteration"]

    def test_ignores_extra_lines(self):
        """Only the first non-empty line is parsed."""
        from canvigator_llm import _parse_tags
        assert _parse_tags("recursion, pointers\nExplanation: ...") == ["recursion", "pointers"]

    def test_strips_quotes(self):
        """Wrapping quotes are stripped."""
        from canvigator_llm import _parse_tags
        assert _parse_tags('"big-o", "sorting"') == ["big-o", "sorting"]


# ---------------------------------------------------------------------------
# canvigator_quiz._render_missed_bullets tests
# ---------------------------------------------------------------------------

class TestRenderMissedBullets:
    """Tests for the pure _render_missed_bullets helper."""

    def _question_info(self):
        """Return a simple question_info mapping used across tests."""
        return {
            101: {'position': 1, 'keywords': 'recursion, base case', 'question_name': 'Q1'},
            102: {'position': 2, 'keywords': 'big-o, sorting', 'question_name': 'Q2'},
            103: {'position': 3, 'keywords': 'pointers', 'question_name': 'Q3'},
        }

    def test_returns_none_when_empty(self):
        """Empty input returns None."""
        from canvigator_quiz import _render_missed_bullets
        assert _render_missed_bullets([], self._question_info()) is None

    def test_renders_bullet_lines_in_position_order(self):
        """Bullets are sorted by position and include keywords + score."""
        from canvigator_quiz import _render_missed_bullets
        rows = [
            {'question_id': 102, 'points': 0.0, 'points_possible': 1.0},
            {'question_id': 101, 'points': 0.5, 'points_possible': 1.0},
        ]
        result = _render_missed_bullets(rows, self._question_info())
        assert result is not None
        assert result.startswith("\n\nThe questions that you missed on this most recent attempt")
        lines = result.strip().splitlines()
        # Header + 2 bullets
        assert lines[-2] == "• Q1: recursion, base case (0.50 / 1.00 pts)"
        assert lines[-1] == "• Q2: big-o, sorting (0.00 / 1.00 pts)"

    def test_skips_unknown_question_ids(self):
        """Rows whose question_id isn't in question_info are skipped with a warning."""
        from canvigator_quiz import _render_missed_bullets
        rows = [
            {'question_id': 999, 'points': 0.0, 'points_possible': 1.0},
            {'question_id': 103, 'points': 0.25, 'points_possible': 1.0},
        ]
        result = _render_missed_bullets(rows, self._question_info())
        assert result is not None
        assert "pointers" in result
        assert "999" not in result

    def test_returns_none_when_all_unknown(self):
        """If every row is skipped, the helper returns None (no empty section)."""
        from canvigator_quiz import _render_missed_bullets
        rows = [{'question_id': 999, 'points': 0.0, 'points_possible': 1.0}]
        assert _render_missed_bullets(rows, self._question_info()) is None

    def test_handles_string_question_id(self):
        """question_id stored as a string (e.g. from CSV round-trip) still joins."""
        from canvigator_quiz import _render_missed_bullets
        rows = [{'question_id': '102', 'points': 0.0, 'points_possible': 1.0}]
        result = _render_missed_bullets(rows, self._question_info())
        assert result is not None
        assert "big-o" in result

    def test_score_formatting_uses_two_decimals(self):
        """Scores are formatted with exactly two decimals."""
        from canvigator_quiz import _render_missed_bullets
        rows = [{'question_id': 101, 'points': 0.6666, 'points_possible': 1.0}]
        result = _render_missed_bullets(rows, self._question_info())
        assert "Q1:" in result
        assert "(0.67 / 1.00 pts)" in result


# ---------------------------------------------------------------------------
# canvigator_quiz._render_blur_bullets tests
# ---------------------------------------------------------------------------

class TestRenderBlurBullets:
    """Tests for the pure _render_blur_bullets helper."""

    def _question_info(self):
        """Return a simple question_info mapping used across tests."""
        return {
            101: {'position': 1, 'keywords': 'recursion, base case'},
            102: {'position': 2, 'keywords': 'big-o, sorting'},
            103: {'position': 3, 'keywords': 'pointers'},
        }

    def test_returns_none_when_empty(self):
        """Empty input returns None."""
        from canvigator_quiz import _render_blur_bullets
        assert _render_blur_bullets(set(), self._question_info()) is None

    def test_renders_bullets_in_position_order(self):
        """Bullets are sorted by position and include Q number and keywords."""
        from canvigator_quiz import _render_blur_bullets
        result = _render_blur_bullets({102, 101}, self._question_info())
        assert result is not None
        assert "changed window focus" in result
        lines = result.strip().splitlines()
        assert lines[-2] == "• Q1: recursion, base case"
        assert lines[-1] == "• Q2: big-o, sorting"

    def test_skips_unknown_question_ids(self):
        """Question IDs not in question_info are skipped."""
        from canvigator_quiz import _render_blur_bullets
        result = _render_blur_bullets({999, 103}, self._question_info())
        assert result is not None
        assert "pointers" in result
        assert "999" not in result

    def test_returns_none_when_all_unknown(self):
        """If every question ID is unknown, returns None."""
        from canvigator_quiz import _render_blur_bullets
        assert _render_blur_bullets({999}, self._question_info()) is None

    def test_no_points_in_output(self):
        """Blur bullets should not include point scores."""
        from canvigator_quiz import _render_blur_bullets
        result = _render_blur_bullets({101}, self._question_info())
        assert "/ 1.00 pts)" not in result


# ---------------------------------------------------------------------------
# canvigator_llm._parse_question_mode tests
# ---------------------------------------------------------------------------

class TestParseQuestionMode:
    """Tests for _parse_question_mode classify response parser."""

    def test_returns_explain_for_explain(self):
        """Recognises 'explain' response."""
        from canvigator_llm import _parse_question_mode
        assert _parse_question_mode("explain") == "explain"

    def test_returns_draw_for_draw(self):
        """Recognises 'draw' response."""
        from canvigator_llm import _parse_question_mode
        assert _parse_question_mode("draw") == "draw"

    def test_case_insensitive(self):
        """Handles uppercase or mixed-case responses."""
        from canvigator_llm import _parse_question_mode
        assert _parse_question_mode("DRAW") == "draw"
        assert _parse_question_mode("Explain") == "explain"

    def test_strips_quotes_and_punctuation(self):
        """Strips surrounding quotes and trailing punctuation."""
        from canvigator_llm import _parse_question_mode
        assert _parse_question_mode('"draw"') == "draw"
        assert _parse_question_mode("'explain'.") == "explain"

    def test_defaults_to_explain_on_empty(self):
        """Empty/None defaults to explain."""
        from canvigator_llm import _parse_question_mode
        assert _parse_question_mode("") == "explain"
        assert _parse_question_mode(None) == "explain"

    def test_defaults_to_explain_on_unexpected(self):
        """Unexpected text defaults to explain."""
        from canvigator_llm import _parse_question_mode
        assert _parse_question_mode("I think you should draw it") == "explain"

    def test_uses_first_line_only(self):
        """Only the first line is considered."""
        from canvigator_llm import _parse_question_mode
        assert _parse_question_mode("draw\nBecause it is visual...") == "draw"


# ---------------------------------------------------------------------------
# canvigator_llm._build_classify_prompt tests
# ---------------------------------------------------------------------------

class TestBuildClassifyPrompt:
    """Tests for _build_classify_prompt construction."""

    def test_includes_keywords(self):
        """Keywords appear in the prompt."""
        from canvigator_llm import _build_classify_prompt
        result = _build_classify_prompt("linked lists", "What is a linked list?", None)
        assert "Topic keywords: linked lists" in result

    def test_ends_with_classify_cue(self):
        """The prompt ends with the classification cue."""
        from canvigator_llm import _build_classify_prompt
        result = _build_classify_prompt("sorting", "How does quicksort work?", None)
        assert result.endswith("Best assessment mode (explain or draw):")


# ---------------------------------------------------------------------------
# canvigator_llm._build_open_ended_prompt tests
# ---------------------------------------------------------------------------

class TestBuildOpenEndedPrompt:
    """Tests for _build_open_ended_prompt prompt construction."""

    def test_includes_keywords(self):
        """Keywords appear in the prompt under the Topic keywords label."""
        from canvigator_llm import _build_open_ended_prompt
        result = _build_open_ended_prompt("recursion, base case", "What is recursion?", None, "explain")
        assert "Topic keywords: recursion, base case" in result

    def test_includes_question_text(self):
        """Question text is stripped of HTML and included."""
        from canvigator_llm import _build_open_ended_prompt
        result = _build_open_ended_prompt("loops", "<p>What does a <b>for</b> loop do?</p>", None, "explain")
        assert "What does a for loop do?" in result
        assert "<p>" not in result

    def test_includes_answer_choices(self):
        """Answer choices from JSON are included."""
        import json
        from canvigator_llm import _build_open_ended_prompt
        answers = json.dumps([{"text": "O(n)"}, {"text": "O(n^2)"}])
        result = _build_open_ended_prompt("big-o", "What is the complexity?", answers, "explain")
        assert "O(n)" in result
        assert "O(n^2)" in result

    def test_explain_mode_cue(self):
        """Explain mode ends with the oral explanation cue."""
        from canvigator_llm import _build_open_ended_prompt
        result = _build_open_ended_prompt("sorting", "How does quicksort work?", None, "explain")
        assert result.endswith('Oral explanation question (must start with "Explain"):')

    def test_draw_mode_cue(self):
        """Draw mode ends with the visual assessment cue."""
        from canvigator_llm import _build_open_ended_prompt
        result = _build_open_ended_prompt("trees", "What is a binary tree?", None, "draw")
        assert result.endswith('Visual assessment question (must start with "Draw a diagram" or "Draw a figure"):')

    def test_handles_empty_inputs(self):
        """Empty/None inputs produce a minimal prompt with just the cue."""
        from canvigator_llm import _build_open_ended_prompt
        result = _build_open_ended_prompt("", "", None, "explain")
        assert "Oral explanation question" in result


def _run_generate_open_ended(rows, fake_classify, fake_candidates):
    """Run generate_open_ended_questions with every LLM call mocked."""
    import canvigator_llm

    def fake_guide(_row, _client, _model, _mode, _cand):
        return 'guide'

    def fake_rubric(_row, _client, _model, _mode, _cand):
        return canvigator_llm._empty_rubric('explain')

    def fake_exemplars(_row, _client, _model, _mode, _cand, _rub):
        return dict(canvigator_llm._EMPTY_EXEMPLARS)

    with patch.object(canvigator_llm, '_make_client', return_value=MagicMock()), \
         patch.object(canvigator_llm, 'classify_question_mode', side_effect=fake_classify), \
         patch.object(canvigator_llm, 'generate_open_ended_candidates', side_effect=fake_candidates), \
         patch.object(canvigator_llm, 'generate_assessment_guide', side_effect=fake_guide), \
         patch.object(canvigator_llm, 'generate_structured_rubric', side_effect=fake_rubric), \
         patch.object(canvigator_llm, 'generate_exemplars', side_effect=fake_exemplars):
        return canvigator_llm.generate_open_ended_questions(rows, n=3)


class TestGenerateOpenEndedQuestionsRecovery:
    """generate_open_ended_questions must survive a per-row LLM failure with partial output."""

    def test_one_failing_row_does_not_kill_the_loop(self):
        """A row that raises mid-pipeline yields placeholder rows; other rows succeed normally."""
        rows = [
            {'question_id': 1, 'question_name': 'Q1', 'question_text': '<p>Q1</p>', 'keywords': 'a', 'position': 1, 'answers': '[]'},
            {'question_id': 2, 'question_name': float('nan'), 'question_text': float('nan'), 'keywords': 'b', 'position': 2, 'answers': '[]'},
            {'question_id': 3, 'question_name': 'Q3', 'question_text': '<p>Q3</p>', 'keywords': 'c', 'position': 3, 'answers': '[]'},
        ]

        def fake_classify(row, _client, _model):
            # Simulate a transient API failure on the bad row.
            if row.get('question_id') == 2:
                raise RuntimeError("simulated API error on question 2")
            return 'explain'

        def fake_candidates(_row, _client, _model, _mode, n=3):
            return [f'candidate {i + 1}' for i in range(n)]

        results = _run_generate_open_ended(rows, fake_classify, fake_candidates)

        # 3 questions × 3 candidates = 9 rows total, regardless of failure.
        assert len(results) == 9
        # Q1 and Q3 produce real candidates, rated easy → medium → hard in order.
        for qid in (1, 3):
            qrows = [r for r in results if r['question_id'] == qid]
            assert all(r['open_ended_question'].startswith('candidate') for r in qrows)
            assert all(r['question_mode'] == 'explain' for r in qrows)
            assert [r['est_difficulty'] for r in qrows] == ['easy', 'medium', 'hard']
        # Q2 produces 3 placeholder rows: empty open_ended_question, mode, and difficulty.
        q2_rows = [r for r in results if r['question_id'] == 2]
        assert len(q2_rows) == 3
        assert all(r['open_ended_question'] == '' for r in q2_rows)
        assert all(r['question_mode'] == '' for r in q2_rows)
        assert all(r['est_difficulty'] == '' for r in q2_rows)
        # NaN question_text is coerced to empty string by _strip_html, not a crash.
        assert all(r['original_question_text'] == '' for r in q2_rows)

    def test_fewer_than_three_candidates_leaves_difficulty_blank(self):
        """With only 2 candidates it is unknown which level is missing, so none is guessed."""
        rows = [{'question_id': 1, 'question_name': 'Q1', 'question_text': '<p>Q1</p>', 'keywords': 'a', 'position': 1, 'answers': '[]'}]

        def fake_candidates(_row, _client, _model, _mode, n=3):
            return ['candidate 1', 'candidate 2']

        results = _run_generate_open_ended(rows, lambda *_: 'explain', fake_candidates)

        assert [r['open_ended_question'] for r in results] == ['candidate 1', 'candidate 2', '']
        assert all(r['est_difficulty'] == '' for r in results)

    def test_est_difficulty_follows_question_mode(self):
        """Result dicts place est_difficulty right after question_mode."""
        rows = [{'question_id': 1, 'question_name': 'Q1', 'question_text': '<p>Q1</p>', 'keywords': 'a', 'position': 1, 'answers': '[]'}]
        results = _run_generate_open_ended(
            rows, lambda *_: 'draw', lambda *_a, n=3: [f'c{i}' for i in range(n)])
        keys = list(results[0])
        assert keys[keys.index('question_mode') + 1] == 'est_difficulty'


class TestOpenEndedDifficultyPrompts:
    """Both candidate-generation system prompts ask for an easy → medium → hard spread."""

    @pytest.mark.parametrize('prompt_name', ['_EXPLAIN_SYSTEM_PROMPT', '_DRAW_SYSTEM_PROMPT'])
    def test_prompt_requests_increasing_difficulty(self, prompt_name):
        """The difficulty rule and the output-order instruction are in the prompt."""
        import canvigator_llm
        prompt = getattr(canvigator_llm, prompt_name)
        assert canvigator_llm._DIFFICULTY_RULE in prompt
        assert 'in order of increasing difficulty' in prompt
        assert '"1." the easy one, "2." the medium one, "3." the hard one' in prompt

    def test_levels_match_prompt_order(self):
        """Position i of a complete set maps to the i-th level named in the prompt."""
        import canvigator_llm
        assert canvigator_llm._DIFFICULTY_LEVELS == ('easy', 'medium', 'hard')


class TestGenerateOpenEndedQuestionsCsv:
    """generateOpenEndedQuestions writes est_difficulty as the column after question_mode."""

    def test_csv_column_order(self, tmp_path):
        """The saved *_open_ended_*.csv has est_difficulty right after question_mode."""
        import canvigator_llm
        import canvigator_quiz
        tagged = tmp_path / "quiz1_123_questions_w_tags_20261119.csv"
        pd.DataFrame([{'question_id': 1, 'position': 1, 'question_name': 'Q1',
                       'question_text': 'Q1?', 'answers': '[]', 'keywords': 'a'}]).to_csv(tagged, index=False)
        fake_results = [
            {'selected_question': 0, 'question_id': 1, 'position': 1, 'question_name': 'Q1',
             'keywords': 'a', 'question_mode': 'explain', 'est_difficulty': level,
             'open_ended_question': f'Explain {level}.', 'assessment_guide': '', 'rubric_json': '{}',
             'exemplar_pass': '', 'exemplar_pass_note': '', 'exemplar_fail': '',
             'exemplar_fail_note': '', 'original_question_text': 'Q1?'}
            for level in ('easy', 'medium', 'hard')
        ]
        with patch.object(canvigator_llm, 'generate_open_ended_questions', return_value=fake_results):
            canvigator_quiz.generateOpenEndedQuestions(tagged)

        out_files = list(tmp_path.glob("quiz1_123_open_ended_*.csv"))
        assert len(out_files) == 1
        out = pd.read_csv(out_files[0])
        cols = list(out.columns)
        assert cols[cols.index('question_mode') + 1] == 'est_difficulty'
        assert list(out['est_difficulty']) == ['easy', 'medium', 'hard']


# ---------------------------------------------------------------------------
# canvigator_llm._parse_candidates tests
# ---------------------------------------------------------------------------

class TestParseCandidates:
    """Tests for _parse_candidates numbered-response parser."""

    def test_empty_and_none(self):
        """Empty string or None returns an empty list."""
        from canvigator_llm import _parse_candidates
        assert _parse_candidates("") == []
        assert _parse_candidates(None) == []

    def test_numbered_dot_prefix(self):
        """Parses '1.' / '2.' / '3.' numbered output."""
        from canvigator_llm import _parse_candidates
        resp = "1. Explain recursion.\n2. Explain the base case.\n3. Explain stack frames."
        assert _parse_candidates(resp) == [
            "Explain recursion.",
            "Explain the base case.",
            "Explain stack frames.",
        ]

    def test_numbered_paren_prefix(self):
        """Parses '1)' / '2)' / '3)' style numbering."""
        from canvigator_llm import _parse_candidates
        resp = "1) First question?\n2) Second question?\n3) Third question?"
        assert _parse_candidates(resp) == [
            "First question?",
            "Second question?",
            "Third question?",
        ]

    def test_bulleted_prefix(self):
        """Parses '- ' and '* ' bulleted lines."""
        from canvigator_llm import _parse_candidates
        resp = "- first\n* second\n- third"
        assert _parse_candidates(resp) == ["first", "second", "third"]

    def test_strips_surrounding_quotes(self):
        """Surrounding single/double quotes are stripped."""
        from canvigator_llm import _parse_candidates
        resp = '1. "Explain A."\n2. \'Explain B.\'\n3. Explain C.'
        assert _parse_candidates(resp) == ["Explain A.", "Explain B.", "Explain C."]

    def test_skips_blank_lines(self):
        """Blank lines between candidates are dropped."""
        from canvigator_llm import _parse_candidates
        resp = "1. One\n\n2. Two\n\n\n3. Three"
        assert _parse_candidates(resp) == ["One", "Two", "Three"]

    def test_truncates_to_n(self):
        """Only the first n candidates are returned."""
        from canvigator_llm import _parse_candidates
        resp = "1. a\n2. b\n3. c\n4. d\n5. e"
        assert _parse_candidates(resp, n=3) == ["a", "b", "c"]

    def test_no_prefix_each_line_is_candidate(self):
        """Plain lines without numbering are still treated as candidates."""
        from canvigator_llm import _parse_candidates
        resp = "Explain one thing.\nExplain another thing.\nExplain a third thing."
        assert _parse_candidates(resp) == [
            "Explain one thing.",
            "Explain another thing.",
            "Explain a third thing.",
        ]

    def test_fewer_than_n_candidates(self):
        """Returns whatever was generated even if fewer than n."""
        from canvigator_llm import _parse_candidates
        resp = "1. Only one."
        assert _parse_candidates(resp) == ["Only one."]


# ---------------------------------------------------------------------------
# canvigator_quiz: follow-up question helper tests
# ---------------------------------------------------------------------------

def _make_subs_by_question_df(rows):
    """Build a DataFrame matching the all_subs_by_question schema."""
    return pd.DataFrame(rows, columns=['name', 'id', 'attempt', 'question', 'question_id', 'points', 'points_possible', 'correct'])


def _make_quiz_stub():
    """Return the CanvigatorQuiz class so unbound helper methods can be called with self=None."""
    from canvigator_quiz import CanvigatorQuiz
    return CanvigatorQuiz


class TestClassifyStudentsByQuestionResult:
    """Tests for CanvigatorQuiz._classifyStudentsByQuestionResult."""

    def _call(self, question_id, subs_rows, question_info):
        """Helper to call the classifier without a full quiz instance."""
        cls = _make_quiz_stub()
        df = _make_subs_by_question_df(subs_rows)
        return cls._classifyStudentsByQuestionResult(None, question_id, df, question_info)

    def test_classifies_correct_and_missed(self):
        """Each attempter is labeled 'missed' (points < pp) or 'correct' (points == pp)."""
        question_info = {100: {'position': 1, 'keywords': 'topic a', 'points_possible': 1.0}}
        rows = [
            ('A', 1, 1, 1, 100, 0.0, 1.0, False),
            ('B', 2, 1, 1, 100, 1.0, 1.0, True),
            ('C', 3, 1, 1, 100, 0.5, 1.0, False),
        ]
        result = self._call(100, rows, question_info)
        assert result == {1: 'missed', 2: 'correct', 3: 'missed'}

    def test_uses_latest_attempt(self):
        """A later attempt overrides the earlier one (fixed on retry → 'correct')."""
        question_info = {100: {'position': 1, 'keywords': 'topic a', 'points_possible': 1.0}}
        rows = [
            ('A', 1, 1, 1, 100, 0.0, 1.0, False),
            ('A', 1, 2, 1, 100, 1.0, 1.0, True),
        ]
        result = self._call(100, rows, question_info)
        assert result == {1: 'correct'}

    def test_all_correct(self):
        """When every latest attempt scored perfectly, every student is 'correct'."""
        question_info = {100: {'position': 1, 'keywords': 'topic a', 'points_possible': 1.0}}
        rows = [
            ('A', 1, 1, 1, 100, 1.0, 1.0, True),
            ('B', 2, 1, 1, 100, 1.0, 1.0, True),
        ]
        result = self._call(100, rows, question_info)
        assert result == {1: 'correct', 2: 'correct'}

    def test_question_missing_from_info_returns_empty(self):
        """Without a points_possible entry the classifier can't label anyone."""
        rows = [('A', 1, 1, 1, 100, 1.0, 1.0, True)]
        result = self._call(100, rows, question_info={})
        assert result == {}

    def test_no_attempts_returns_empty(self):
        """Students who never attempted the quiz are absent from the result."""
        question_info = {100: {'position': 1, 'keywords': 'topic a', 'points_possible': 1.0}}
        result = self._call(100, [], question_info)
        assert result == {}


# ---------------------------------------------------------------------------
# canvigator_quiz: reply extraction tests
# ---------------------------------------------------------------------------

class TestExtractStudentReplies:
    """Tests for CanvigatorQuiz._extractStudentReplies."""

    def _call(self, messages, instructor_id, sent_at, cutoff):
        """Helper to call _extractStudentReplies without a full quiz instance."""
        from canvigator_quiz import CanvigatorQuiz
        return CanvigatorQuiz._extractStudentReplies(None, messages, instructor_id, sent_at, cutoff)

    def _make_times(self):
        """Return (sent_at, cutoff) spanning a 5-day window for testing."""
        from datetime import datetime, timedelta, timezone
        sent = datetime(2026, 4, 10, 12, 0, 0, tzinfo=timezone.utc)
        cutoff = sent + timedelta(days=5)
        return sent, cutoff

    def test_filters_instructor_messages(self):
        """Messages from the instructor are excluded."""
        sent, cutoff = self._make_times()
        messages = [
            {'id': 1, 'author_id': 999, 'body': 'instructor msg', 'created_at': '2026-04-11T10:00:00Z'},
            {'id': 2, 'author_id': 42, 'body': 'student reply', 'created_at': '2026-04-11T10:00:00Z'},
        ]
        result = self._call(messages, instructor_id=999, sent_at=sent, cutoff=cutoff)
        assert len(result) == 1
        assert result[0]['author_id'] == 42

    def test_filters_messages_before_sent_at(self):
        """Messages created before the follow-up was sent are excluded."""
        sent, cutoff = self._make_times()
        messages = [
            {'id': 1, 'author_id': 42, 'body': 'old msg', 'created_at': '2026-04-09T10:00:00Z'},
        ]
        result = self._call(messages, instructor_id=999, sent_at=sent, cutoff=cutoff)
        assert len(result) == 0

    def test_filters_messages_after_cutoff(self):
        """Messages created after the reply window closes are excluded."""
        sent, cutoff = self._make_times()
        messages = [
            {'id': 1, 'author_id': 42, 'body': 'late msg', 'created_at': '2026-04-20T10:00:00Z'},
        ]
        result = self._call(messages, instructor_id=999, sent_at=sent, cutoff=cutoff)
        assert len(result) == 0

    def test_includes_messages_within_window(self):
        """Messages within the reply window from a student are included."""
        sent, cutoff = self._make_times()
        messages = [
            {'id': 1, 'author_id': 42, 'body': 'reply 1', 'created_at': '2026-04-12T10:00:00Z'},
            {'id': 2, 'author_id': 42, 'body': 'reply 2', 'created_at': '2026-04-13T10:00:00Z'},
        ]
        result = self._call(messages, instructor_id=999, sent_at=sent, cutoff=cutoff)
        assert len(result) == 2

    def test_skips_generated_messages(self):
        """System-generated messages are excluded."""
        sent, cutoff = self._make_times()
        messages = [
            {'id': 1, 'author_id': 42, 'body': 'auto', 'created_at': '2026-04-11T10:00:00Z', 'generated': True},
        ]
        result = self._call(messages, instructor_id=999, sent_at=sent, cutoff=cutoff)
        assert len(result) == 0

    def test_preserves_newest_first_order(self):
        """Canvas returns messages newest-first; this order is preserved."""
        sent, cutoff = self._make_times()
        messages = [
            {'id': 2, 'author_id': 42, 'body': 'newer', 'created_at': '2026-04-13T10:00:00Z'},
            {'id': 1, 'author_id': 42, 'body': 'older', 'created_at': '2026-04-11T10:00:00Z'},
        ]
        result = self._call(messages, instructor_id=999, sent_at=sent, cutoff=cutoff)
        assert result[0]['id'] == 2
        assert result[1]['id'] == 1


class TestFollowUpRepliesEmptyRoundTrip:
    """Regression: a no-reply followup_replies CSV must round-trip without crashing.

    When no student has replied yet, getFollowUpReplies writes a header-only CSV
    (built from REPLIES_COLUMNS); _loadFollowUpReplies must read it back as an
    empty frame so assessFollowUpReplies can print 'No student replies to assess.'
    instead of raising pandas' EmptyDataError on a column-less file.
    """

    def _make_quiz(self, tmp_path):
        """Build a CanvigatorQuiz bypassing __init__, pointed at tmp_path for I/O."""
        from canvigator_quiz import CanvigatorQuiz

        class _Config:
            def __init__(self, data_path):
                self.data_path = data_path
                self.quiz_prefix = 'quiz'

        class _CanvasQuiz:
            id = 999

        quiz = CanvigatorQuiz.__new__(CanvigatorQuiz)
        quiz.canvas_quiz = _CanvasQuiz()
        quiz.config = _Config(tmp_path)
        return quiz

    def test_empty_replies_csv_loads_without_error(self, tmp_path):
        """A header-only replies CSV (no data rows) loads as an empty frame with a 'latest' column."""
        from canvigator_quiz import CanvigatorQuiz
        quiz = self._make_quiz(tmp_path)
        # Mirror the fixed writer: empty list + explicit columns -> header-only CSV.
        csv_path = tmp_path / "quiz999_followup_replies_20260602.csv"
        pd.DataFrame([], columns=CanvigatorQuiz.REPLIES_COLUMNS).to_csv(csv_path, index=False)

        df = quiz._loadFollowUpReplies()  # must NOT raise EmptyDataError
        assert 'latest' in df.columns
        latest_replies = df[df['latest'] == True].to_dict('records')  # noqa: E712
        assert latest_replies == []


class TestAssessmentsMerge:
    """Tests for CanvigatorQuiz._mergeAssessments and _indexAssessments."""

    @property
    def COLS(self):
        """Pull the canonical column list from the production class so tests track it."""
        from canvigator_quiz import CanvigatorQuiz
        return list(CanvigatorQuiz.ASSESSMENTS_COLUMNS)

    def _stub(self):
        """Return a CanvigatorQuiz stand-in carrying just ASSESSMENTS_COLUMNS."""
        from canvigator_quiz import CanvigatorQuiz

        class _Stub:
            ASSESSMENTS_COLUMNS = CanvigatorQuiz.ASSESSMENTS_COLUMNS
            _mergeAssessments = CanvigatorQuiz._mergeAssessments
            _indexAssessments = CanvigatorQuiz._indexAssessments

        return _Stub()

    def _row(self, sid, qid, **overrides):
        """Build a canonical assessments row dict."""
        base = {
            'student_id': sid, 'student_name': f's{sid}', 'question_id': qid,
            'question_mode': 'explain', 'conversation_id': 100 + sid,
            'result': 'pass', 'confidence': 'high', 'feedback': 'fb',
            'transcript': '', 'criteria_evaluations': '',
            'assessed_at': '2026-04-22T00:00:00Z', 'sent_assessment': 0, 'sent_at': '',
        }
        base.update(overrides)
        return base

    def test_merge_into_empty(self):
        """Merging into an empty DataFrame produces all new rows."""
        import pandas as pd
        stub = self._stub()
        new = [self._row(1, 10), self._row(2, 10)]
        out = stub._mergeAssessments(pd.DataFrame(columns=self.COLS), new)
        assert len(out) == 2
        assert set(out.columns) == set(self.COLS)

    def test_merge_replaces_existing_match(self):
        """Rows with matching (student_id, question_id) are replaced, not duplicated."""
        import pandas as pd
        stub = self._stub()
        existing = pd.DataFrame([self._row(1, 10, feedback='OLD')], columns=self.COLS)
        new = [self._row(1, 10, feedback='NEW')]
        out = stub._mergeAssessments(existing, new)
        assert len(out) == 1
        assert out.iloc[0]['feedback'] == 'NEW'

    def test_merge_preserves_unrelated_rows(self):
        """Rows with non-matching keys are kept as-is."""
        import pandas as pd
        stub = self._stub()
        existing = pd.DataFrame(
            [self._row(1, 10, feedback='keep'), self._row(2, 10, feedback='also keep')],
            columns=self.COLS,
        )
        new = [self._row(3, 10, feedback='new')]
        out = stub._mergeAssessments(existing, new)
        assert len(out) == 3
        feedback_by_sid = dict(zip(out['student_id'], out['feedback']))
        assert feedback_by_sid[1] == 'keep'
        assert feedback_by_sid[2] == 'also keep'
        assert feedback_by_sid[3] == 'new'

    def test_index_keys_by_student_and_question(self):
        """_indexAssessments returns a dict keyed by (student_id, question_id)."""
        import pandas as pd
        stub = self._stub()
        df = pd.DataFrame(
            [self._row(1, 10), self._row(1, 11), self._row(2, 10)],
            columns=self.COLS,
        )
        index = stub._indexAssessments(df)
        assert set(index.keys()) == {(1, 10), (1, 11), (2, 10)}


class TestComposeFollowUpFeedbackMessage:
    """Tests for canvigator_quiz._composeFollowUpFeedbackMessage."""

    def _call(self, name, feedback, result):
        """Invoke the module-level helper."""
        from canvigator_quiz import _composeFollowUpFeedbackMessage
        return _composeFollowUpFeedbackMessage(name, feedback, result)

    def test_pass_uses_first_name_and_nice_work(self):
        """Pass result uses 'Nice work!' closing with the first name greeting."""
        out = self._call('Victor Salazar', 'Solid Venn diagram.', 'pass')
        assert out.startswith('Hi Victor,\n\n')
        assert 'Solid Venn diagram.' in out
        assert out.endswith('Nice work!')

    def test_fail_uses_try_again_closing(self):
        """Fail result uses the 'try again' closing."""
        out = self._call('Landon Strong', 'Missing the union step.', 'fail')
        assert out.startswith('Hi Landon,\n\n')
        assert out.endswith('Please give it another try when you get a chance.')

    def test_unknown_result_defaults_to_try_again(self):
        """Empty/unknown result falls through to the 'try again' closing."""
        out = self._call('Sam Lee', 'Some feedback.', '')
        assert out.endswith('Please give it another try when you get a chance.')

    def test_sortable_name_uses_part_after_comma(self):
        """A 'Last, First' style name extracts the first name from after the comma."""
        out = self._call('Salazar, Victor', 'fb', 'pass')
        assert out.startswith('Hi Victor,\n\n')

    def test_empty_name_falls_back_to_there(self):
        """An empty name produces a generic 'Hi there,' greeting."""
        out = self._call('', 'fb', 'pass')
        assert out.startswith('Hi there,\n\n')

    def test_pass_is_case_insensitive(self):
        """Result matching is case-insensitive."""
        out = self._call('Sam', 'fb', 'PASS')
        assert out.endswith('Nice work!')


class TestComposeConversationSubject:
    """Tests for canvigator_quiz._composeConversationSubject."""

    def _call(self, course_code, quiz_name, suffix, short_code=False):
        """Invoke the module-level helper."""
        from canvigator_quiz import _composeConversationSubject
        return _composeConversationSubject(course_code, quiz_name, suffix, short_code=short_code)

    def test_drops_section_from_four_part_code(self):
        """A four-part Canvas code drops the section component (3rd part)."""
        out = self._call('CSI-3300-001-12345', 'Quiz 1', 'Q3 Follow-Up')
        assert out == 'CSI-3300-12345 - Quiz 1 - Q3 Follow-Up'

    def test_reminder_suffix(self):
        """Reminder subjects use the 'Reminder' suffix without a Q-number."""
        out = self._call('CSI-3300-001-12345', 'Quiz 2', 'Reminder')
        assert out == 'CSI-3300-12345 - Quiz 2 - Reminder'

    def test_three_part_code_passes_through(self):
        """A code that already lacks a section component is preserved as-is."""
        out = self._call('CSI-3300-12345', 'Quiz 1', 'Reminder')
        assert out == 'CSI-3300-12345 - Quiz 1 - Reminder'

    def test_missing_course_code_falls_back_to_course_label(self):
        """An empty course code still produces a sensible subject with a 'Course' placeholder."""
        out = self._call('', 'Quiz 1', 'Reminder')
        assert out == 'Course - Quiz 1 - Reminder'

    def test_empty_suffix_is_omitted(self):
        """An empty suffix drops the trailing separator instead of leaving a dangling dash."""
        out = self._call('CSI-3300-12345', 'Quiz 1', '')
        assert out == 'CSI-3300-12345 - Quiz 1'

    def test_short_code_truncates_four_part_code(self):
        """short_code=True truncates CSI-3300-001-12345 to CSI-3300 (up to the second hyphen)."""
        out = self._call('CSI-3300-001-12345', 'Quiz 1', 'Q3 Follow-Up', short_code=True)
        assert out == 'CSI-3300 - Quiz 1 - Q3 Follow-Up'

    def test_short_code_truncates_three_part_code(self):
        """short_code=True truncates CSI-3300-12345 to CSI-3300."""
        out = self._call('CSI-3300-12345', 'Quiz 2', 'Q1 Follow-Up', short_code=True)
        assert out == 'CSI-3300 - Quiz 2 - Q1 Follow-Up'

    def test_short_code_preserves_single_hyphen_code(self):
        """A code with only one hyphen is unchanged (still only two parts)."""
        out = self._call('MATH-101', 'Quiz 1', 'Q1 Follow-Up', short_code=True)
        assert out == 'MATH-101 - Quiz 1 - Q1 Follow-Up'

    def test_short_code_preserves_hyphenless_code(self):
        """A code with no hyphens and no spaces passes through entirely."""
        out = self._call('MATH101', 'Quiz 1', 'Q1 Follow-Up', short_code=True)
        assert out == 'MATH101 - Quiz 1 - Q1 Follow-Up'

    def test_short_code_truncates_long_padded_code(self):
        """A long course_code with embedded ' - ' separators truncates to '<prefix>-<number>'."""
        # Models a Canvas course_code where extra metadata follows the section/CRN
        out = self._call('CS-3120-001 - Spring 2026 - CRN: 32093', 'Quiz 8', 'Reminder', short_code=True)
        assert out == 'CS-3120 - Quiz 8 - Reminder'

    def test_short_code_falls_back_to_space_split(self):
        """When the code has no hyphens, the second space is the truncation point."""
        out = self._call('CS 3120 Spring 2026 CRN 32093', 'Quiz 1', 'Reminder', short_code=True)
        assert out == 'CS 3120 - Quiz 1 - Reminder'

    def test_short_code_single_token_is_unchanged(self):
        """A single token (no hyphens, no spaces) is preserved verbatim."""
        out = self._call('STANDALONE', 'Quiz 1', 'Reminder', short_code=True)
        assert out == 'STANDALONE - Quiz 1 - Reminder'


# ---------------------------------------------------------------------------
# canvigator_quiz: histogram bin helpers
# ---------------------------------------------------------------------------

class TestFmtStat:
    """Tests for canvigator_quiz._fmt_stat."""

    def test_trims_trailing_zeros(self):
        """0.50 renders as '0.5', not '0.50'."""
        from canvigator_quiz import _fmt_stat
        assert _fmt_stat(0.5) == '0.5'

    def test_caps_at_two_decimals(self):
        """0.1234 rounds to '0.12'."""
        from canvigator_quiz import _fmt_stat
        assert _fmt_stat(0.1234) == '0.12'

    def test_integer_value_drops_decimal(self):
        """1.0 renders as '1', not '1.0' or '1.00'."""
        from canvigator_quiz import _fmt_stat
        assert _fmt_stat(1.0) == '1'

    def test_zero(self):
        """0.0 renders as '0'."""
        from canvigator_quiz import _fmt_stat
        assert _fmt_stat(0.0) == '0'

    def test_nan_and_none(self):
        """Renders NaN and None as an em-dash placeholder."""
        from canvigator_quiz import _fmt_stat
        import math as _m
        assert _fmt_stat(float('nan')) == '—'
        assert _fmt_stat(None) == '—'
        assert _fmt_stat(_m.nan) == '—'


class TestScoreHistogramBins:
    """Tests for canvigator_quiz._scoreHistogramBins."""

    def test_width_0_1_when_max_pts_1(self):
        """1-point question uses 0.1-wide bins across [0, 1]."""
        from canvigator_quiz import _scoreHistogramBins
        bins = _scoreHistogramBins(1.0)
        assert len(bins) == 11
        assert bins[0] == 0
        assert bins[-1] == 1.0
        assert abs(bins[1] - 0.1) < 1e-9

    def test_width_0_1_at_threshold_1_5(self):
        """max_pts = 1.5 still uses 0.1-wide bins (≤ 1.5 rule)."""
        from canvigator_quiz import _scoreHistogramBins
        bins = _scoreHistogramBins(1.5)
        assert len(bins) == 16

    def test_width_0_2_when_max_pts_2(self):
        """2-point question uses 0.2-wide bins."""
        from canvigator_quiz import _scoreHistogramBins
        bins = _scoreHistogramBins(2.0)
        assert len(bins) == 11
        assert bins[-1] == 2.0

    def test_width_0_5_when_max_pts_3(self):
        """3-point question uses 0.5-wide bins."""
        from canvigator_quiz import _scoreHistogramBins
        bins = _scoreHistogramBins(3.0)
        assert len(bins) == 7
        assert bins[-1] == 3.0

    def test_fallback_when_max_pts_missing(self):
        """None max_pts falls back to the integer bin count 10."""
        from canvigator_quiz import _scoreHistogramBins
        assert _scoreHistogramBins(None) == 10
        assert _scoreHistogramBins(0) == 10


class TestIntegerAlignedBins:
    """Tests for canvigator_quiz._integerAlignedBins."""

    def test_spans_zero_to_ceil_max_plus_one(self):
        """Edges cover [0, ceil(max)+1] so every integer value has a bucket."""
        from canvigator_quiz import _integerAlignedBins
        bins = _integerAlignedBins({'q1': [0, 1, 2], 'q2': [5]})
        assert bins == [0, 1, 2, 3, 4, 5, 6]

    def test_ceils_float_values(self):
        """Non-integer timing values round up so the max is covered."""
        from canvigator_quiz import _integerAlignedBins
        bins = _integerAlignedBins({'q1': [0.3, 2.7]})
        assert bins == [0, 1, 2, 3, 4]

    def test_returns_none_when_empty(self):
        """Empty data across all questions returns None."""
        from canvigator_quiz import _integerAlignedBins
        assert _integerAlignedBins({'q1': [], 'q2': []}) is None


# ---------------------------------------------------------------------------
# canvigator_llm: assessment helper tests
# ---------------------------------------------------------------------------

class TestBuildAssessmentPrompt:
    """Tests for canvigator_llm._build_assessment_prompt."""

    def test_includes_all_fields(self):
        """All provided fields appear in the prompt."""
        from canvigator_llm import _build_assessment_prompt
        result = _build_assessment_prompt(
            keywords="neural networks",
            open_ended_question="Explain backprop.",
            original_question_text="What is backprop?",
            transcript="It's a way to compute gradients.",
        )
        assert "neural networks" in result
        assert "Explain backprop." in result
        assert "What is backprop?" in result
        assert "It's a way to compute gradients." in result

    def test_omits_empty_fields(self):
        """Empty or None fields are omitted cleanly."""
        from canvigator_llm import _build_assessment_prompt
        result = _build_assessment_prompt(keywords="", open_ended_question="Q?", original_question_text="", transcript=None)
        assert "Topic keywords" not in result
        assert "Original quiz question" not in result
        assert "transcript" not in result.lower()
        assert "Q?" in result

    def test_works_for_draw_mode(self):
        """Prompt without transcript is suitable for draw assessments."""
        from canvigator_llm import _build_assessment_prompt
        result = _build_assessment_prompt(
            keywords="binary trees",
            open_ended_question="Draw a binary search tree.",
            original_question_text="What is a BST?",
            mode='draw',
        )
        assert "binary trees" in result
        assert "transcript" not in result.lower()

    def test_includes_assessment_guide(self):
        """Assessment guide is rendered with its instructor-framing label."""
        from canvigator_llm import _build_assessment_prompt
        result = _build_assessment_prompt(
            keywords="binary search",
            open_ended_question="Explain the time complexity.",
            original_question_text="What is O(log n)?",
            transcript="Binary search halves the search space each step.",
            assessment_guide="Student should mention halving, log n, and sorted input.",
        )
        assert "Assessment guide" in result
        assert "halving, log n, and sorted input" in result

    def test_omits_empty_assessment_guide(self):
        """Empty/None assessment_guide doesn't add a stray label."""
        from canvigator_llm import _build_assessment_prompt
        result = _build_assessment_prompt(
            keywords="k",
            open_ended_question="Q",
            original_question_text="O",
            transcript="t",
            assessment_guide="",
        )
        assert "Assessment guide" not in result

    def test_renders_rubric_block(self):
        """A rubric dict is rendered as bulleted sections in the prompt."""
        from canvigator_llm import _build_assessment_prompt
        rubric = {
            'canonical_answer': 'Halve the search space each step.',
            'model_answer': 'Binary search works by dividing the array in half...',
            'pass_criteria': ['mention halving', 'mention log n'],
            'acceptable_alternatives': ['logarithmic time'],
            'common_misconceptions': ['saying it is O(n)'],
            'fatal_errors': ['claims O(1)'],
        }
        result = _build_assessment_prompt(
            keywords="binary search",
            open_ended_question="Explain the complexity.",
            original_question_text="What is the runtime?",
            transcript="It's logarithmic because we halve each step.",
            rubric=rubric,
        )
        assert "Pass criteria" in result
        assert "mention halving" in result
        assert "mention log n" in result
        assert "Acceptable alternative framings" in result
        assert "logarithmic time" in result
        assert "Common misconceptions" in result
        assert "saying it is O(n)" in result
        assert "Fatal errors" in result
        assert "claims O(1)" in result
        assert "Model answer" in result
        assert "Canonical answer" in result

    def test_renders_required_visual_elements_for_draw(self):
        """Draw-mode rubric surfaces required_visual_elements as a checklist."""
        from canvigator_llm import _build_assessment_prompt
        rubric = {
            'canonical_answer': '',
            'model_answer': '',
            'pass_criteria': [],
            'acceptable_alternatives': [],
            'common_misconceptions': [],
            'fatal_errors': [],
            'required_visual_elements': ['root node labeled', 'three child nodes', 'arrows pointing down'],
        }
        result = _build_assessment_prompt(
            keywords="trees",
            open_ended_question="Draw a tree.",
            original_question_text="What is a tree?",
            rubric=rubric,
            mode='draw',
        )
        assert "Required visual elements" in result
        assert "root node labeled" in result
        assert "three child nodes" in result

    def test_renders_exemplars_block(self):
        """Pass/fail exemplars and notes are rendered as a calibration section."""
        from canvigator_llm import _build_assessment_prompt
        exemplars = {
            'exemplar_pass': 'Um, so binary search like cuts the array in half...',
            'exemplar_pass_note': 'Covers halving and runtime, informal but correct.',
            'exemplar_fail': 'It just goes through every element.',
            'exemplar_fail_note': 'Describes linear search, the wrong algorithm.',
        }
        result = _build_assessment_prompt(
            keywords="binary search",
            open_ended_question="Explain.",
            original_question_text="What is binary search?",
            transcript="...",
            exemplars=exemplars,
        )
        assert "Calibration exemplars" in result
        assert "Passing example" in result
        assert "cuts the array in half" in result
        assert "Failing example" in result
        assert "Describes linear search" in result

    def test_renders_locked_examples(self):
        """Instructor-approved few-shot examples are rendered when supplied."""
        from canvigator_llm import _build_assessment_prompt
        locked = [
            {'response': 'Binary search halves the array each step.', 'result': 'pass',
             'feedback': 'Solid — you got the key idea.'},
            {'response': 'It searches one item at a time.', 'result': 'fail',
             'feedback': 'You described linear search instead.'},
        ]
        result = _build_assessment_prompt(
            keywords="binary search",
            open_ended_question="Explain.",
            original_question_text="What is binary search?",
            transcript="...",
            locked_examples=locked,
        )
        assert "Previously-graded examples" in result
        assert "halves the array each step" in result
        assert "Example 1 verdict: pass" in result
        assert "searches one item at a time" in result
        assert "Example 2 verdict: fail" in result

    def test_omits_locked_examples_when_empty(self):
        """No locked-examples header when the list is empty."""
        from canvigator_llm import _build_assessment_prompt
        result = _build_assessment_prompt(
            keywords="k", open_ended_question="Q", original_question_text="O",
            transcript="t", locked_examples=[],
        )
        assert "Previously-graded examples" not in result


class TestBuildAssessmentGuidePrompt:
    """Tests for canvigator_llm._build_assessment_guide_prompt."""

    def test_includes_all_fields_explain(self):
        """Keywords, original question, mode, and open-ended question all appear."""
        from canvigator_llm import _build_assessment_guide_prompt
        result = _build_assessment_guide_prompt(
            keywords="recursion, base case",
            original_question_text="<p>What is a base case?</p>",
            answers_json=None,
            mode="explain",
            open_ended_question="Explain why every recursive function needs a base case.",
        )
        assert "recursion, base case" in result
        assert "What is a base case?" in result  # HTML stripped
        assert "explain" in result
        assert "Explain why every recursive function needs a base case." in result
        assert "Assessment guide:" in result

    def test_draw_mode_label(self):
        """Draw mode is labeled in the prompt."""
        from canvigator_llm import _build_assessment_guide_prompt
        result = _build_assessment_guide_prompt(
            keywords="linked list",
            original_question_text="What is a linked list?",
            answers_json=None,
            mode="draw",
            open_ended_question="Draw a diagram of a singly-linked list with 3 nodes.",
        )
        assert "draw" in result
        assert "Draw a diagram of a singly-linked list with 3 nodes." in result

    def test_includes_answer_choices(self):
        """Answer labels from the original question appear in the prompt."""
        import json
        from canvigator_llm import _build_assessment_guide_prompt
        answers = json.dumps([{"text": "O(1)"}, {"text": "O(log n)"}, {"text": "O(n)"}])
        result = _build_assessment_guide_prompt(
            keywords="big-o",
            original_question_text="What is the complexity?",
            answers_json=answers,
            mode="explain",
            open_ended_question="Explain the complexity.",
        )
        assert "O(log n)" in result


# ---------------------------------------------------------------------------
# canvigator_llm: structured rubric parser tests (Tier 1B coverage)
# ---------------------------------------------------------------------------

class TestParseStructuredRubric:
    """Tests for canvigator_llm._parse_structured_rubric."""

    def _clean_explain_json(self):
        """Fixture: a minimal valid explain-mode rubric as a JSON string."""
        return (
            '{"canonical_answer": "It runs in log time.",'
            ' "model_answer": "Binary search halves the array each step until found.",'
            ' "pass_criteria": ["mention halving", "mention sorted input"],'
            ' "acceptable_alternatives": ["logarithmic"],'
            ' "common_misconceptions": ["claim O(n)"],'
            ' "fatal_errors": ["claim O(1)"]}'
        )

    def test_parses_clean_explain_json(self):
        """Clean JSON with all explain-mode fields is parsed correctly."""
        from canvigator_llm import _parse_structured_rubric
        out = _parse_structured_rubric(self._clean_explain_json(), 'explain')
        assert out['canonical_answer'] == 'It runs in log time.'
        assert out['model_answer'].startswith('Binary search halves')
        assert out['pass_criteria'] == ['mention halving', 'mention sorted input']
        assert out['acceptable_alternatives'] == ['logarithmic']
        assert out['common_misconceptions'] == ['claim O(n)']
        assert out['fatal_errors'] == ['claim O(1)']
        # Explain mode should NOT have required_visual_elements
        assert 'required_visual_elements' not in out

    def test_handles_markdown_fences(self):
        """JSON wrapped in ```json ... ``` fences is unwrapped before parsing."""
        from canvigator_llm import _parse_structured_rubric
        wrapped = "```json\n" + self._clean_explain_json() + "\n```"
        out = _parse_structured_rubric(wrapped, 'explain')
        assert out['canonical_answer'] == 'It runs in log time.'

    def test_handles_prose_prefix(self):
        """JSON preceded by prose ('Here is the rubric: {...}') is still parsed."""
        from canvigator_llm import _parse_structured_rubric
        prose = "Here is the rubric you asked for: " + self._clean_explain_json() + "\nHope that helps!"
        out = _parse_structured_rubric(prose, 'explain')
        assert out['pass_criteria'] == ['mention halving', 'mention sorted input']

    def test_malformed_json_returns_empty_rubric(self):
        """Garbage in -> empty rubric (no crash, no partial fields)."""
        from canvigator_llm import _parse_structured_rubric
        out = _parse_structured_rubric('not json at all', 'explain')
        assert out['canonical_answer'] == ''
        assert out['model_answer'] == ''
        assert out['pass_criteria'] == []
        assert out['fatal_errors'] == []

    def test_empty_string_returns_empty_rubric(self):
        """Empty input returns the canonical empty rubric."""
        from canvigator_llm import _parse_structured_rubric
        out = _parse_structured_rubric('', 'explain')
        assert out['pass_criteria'] == []

    def test_draw_mode_includes_required_visual_elements(self):
        """Draw mode parses required_visual_elements as a list."""
        from canvigator_llm import _parse_structured_rubric
        draw_json = (
            '{"canonical_answer": "Tree with 3 nodes.",'
            ' "model_answer": "Root at top with two children below.",'
            ' "pass_criteria": ["root labeled"],'
            ' "acceptable_alternatives": [],'
            ' "common_misconceptions": [],'
            ' "fatal_errors": [],'
            ' "required_visual_elements": ["root node", "child nodes", "edges"]}'
        )
        out = _parse_structured_rubric(draw_json, 'draw')
        assert out['required_visual_elements'] == ['root node', 'child nodes', 'edges']

    def test_filters_empty_list_items(self):
        """List entries that are None or empty strings are dropped."""
        from canvigator_llm import _parse_structured_rubric
        json_with_empties = (
            '{"canonical_answer": "X",'
            ' "model_answer": "",'
            ' "pass_criteria": ["good", "", "  ", null, "also good"],'
            ' "acceptable_alternatives": [],'
            ' "common_misconceptions": [],'
            ' "fatal_errors": []}'
        )
        out = _parse_structured_rubric(json_with_empties, 'explain')
        assert out['pass_criteria'] == ['good', 'also good']

    def test_non_dict_root_returns_empty(self):
        """A JSON list (not an object) at the root returns empty rubric."""
        from canvigator_llm import _parse_structured_rubric
        out = _parse_structured_rubric('["just a list"]', 'explain')
        assert out['pass_criteria'] == []


# ---------------------------------------------------------------------------
# canvigator_llm: per-criterion assessment parsing
# ---------------------------------------------------------------------------

class TestParsePerCriterionResponse:
    """Tests for canvigator_llm._parse_per_criterion_response."""

    def test_parses_clean_explain_json(self):
        """A well-formed explain-mode response yields all three sections."""
        from canvigator_llm import _parse_per_criterion_response
        resp = (
            '{"pass_criteria_evaluations": ['
            '  {"criterion": "mention halving", "status": "met"},'
            '  {"criterion": "mention sorted input", "status": "missing"}'
            '],'
            ' "fatal_errors_evaluations": ['
            '  {"error": "claim O(1)", "status": "absent"}'
            '],'
            ' "feedback": "Solid coverage of halving but you missed sorted input."}'
        )
        out = _parse_per_criterion_response(resp, 'explain')
        assert out['pass_criteria_evaluations'] == [
            {'criterion': 'mention halving', 'status': 'met'},
            {'criterion': 'mention sorted input', 'status': 'missing'},
        ]
        assert out['fatal_errors_evaluations'] == [
            {'error': 'claim O(1)', 'status': 'absent'}
        ]
        assert 'sorted input' in out['feedback']
        # explain mode does not have visual_elements
        assert 'visual_elements_evaluations' not in out

    def test_parses_draw_mode_with_visual_elements(self):
        """Draw mode parses visual_elements_evaluations."""
        from canvigator_llm import _parse_per_criterion_response
        resp = (
            '{"pass_criteria_evaluations": [],'
            ' "fatal_errors_evaluations": [],'
            ' "visual_elements_evaluations": ['
            '  {"element": "root node", "status": "yes"},'
            '  {"element": "edges", "status": "no"}'
            '],'
            ' "feedback": "Root is there but no edges."}'
        )
        out = _parse_per_criterion_response(resp, 'draw')
        assert out['visual_elements_evaluations'] == [
            {'element': 'root node', 'status': 'yes'},
            {'element': 'edges', 'status': 'no'},
        ]

    def test_handles_markdown_fences(self):
        """Fenced JSON output is unwrapped before parsing."""
        from canvigator_llm import _parse_per_criterion_response
        resp = (
            '```json\n'
            '{"pass_criteria_evaluations": [{"criterion": "X", "status": "met"}],'
            ' "fatal_errors_evaluations": [],'
            ' "feedback": "ok"}'
            '\n```'
        )
        out = _parse_per_criterion_response(resp, 'explain')
        assert out['pass_criteria_evaluations'][0]['status'] == 'met'

    def test_invalid_status_degrades_to_worst_case(self):
        """A bogus status value never silently flips to a charitable default."""
        from canvigator_llm import _parse_per_criterion_response
        resp = (
            '{"pass_criteria_evaluations": [{"criterion": "X", "status": "kinda met"}],'
            ' "fatal_errors_evaluations": [{"error": "Y", "status": "maybe"}],'
            ' "feedback": "test"}'
        )
        out = _parse_per_criterion_response(resp, 'explain')
        assert out['pass_criteria_evaluations'][0]['status'] == 'missing'
        assert out['fatal_errors_evaluations'][0]['status'] == 'present'

    def test_malformed_returns_empty_shape(self):
        """Malformed JSON returns the canonical empty shape, not a crash."""
        from canvigator_llm import _parse_per_criterion_response
        out = _parse_per_criterion_response('not json', 'explain')
        assert out['pass_criteria_evaluations'] == []
        assert out['fatal_errors_evaluations'] == []
        assert out['feedback'] == ''


class TestAggregatePassFail:
    """Tests for canvigator_llm._aggregate_pass_fail."""

    def test_all_met_passes(self):
        """All pass criteria met, no fatal errors -> pass."""
        from canvigator_llm import _aggregate_pass_fail
        evals = {
            'pass_criteria_evaluations': [
                {'criterion': 'a', 'status': 'met'},
                {'criterion': 'b', 'status': 'met'},
            ],
            'fatal_errors_evaluations': [{'error': 'x', 'status': 'absent'}],
        }
        assert _aggregate_pass_fail(evals, 'explain') == 'pass'

    def test_all_missing_fails(self):
        """All criteria missing -> fail."""
        from canvigator_llm import _aggregate_pass_fail
        evals = {
            'pass_criteria_evaluations': [
                {'criterion': 'a', 'status': 'missing'},
                {'criterion': 'b', 'status': 'missing'},
            ],
            'fatal_errors_evaluations': [],
        }
        assert _aggregate_pass_fail(evals, 'explain') == 'fail'

    def test_partial_credit_at_threshold(self):
        """Two partial out of two = 0.5 score = exact threshold = pass."""
        from canvigator_llm import _aggregate_pass_fail
        evals = {
            'pass_criteria_evaluations': [
                {'criterion': 'a', 'status': 'partial'},
                {'criterion': 'b', 'status': 'partial'},
            ],
            'fatal_errors_evaluations': [],
        }
        assert _aggregate_pass_fail(evals, 'explain') == 'pass'

    def test_below_threshold_fails(self):
        """One partial + one missing = 0.25 score = below threshold -> fail."""
        from canvigator_llm import _aggregate_pass_fail
        evals = {
            'pass_criteria_evaluations': [
                {'criterion': 'a', 'status': 'partial'},
                {'criterion': 'b', 'status': 'missing'},
            ],
            'fatal_errors_evaluations': [],
        }
        assert _aggregate_pass_fail(evals, 'explain') == 'fail'

    def test_fatal_error_forces_fail(self):
        """A fatal error present forces fail, even with all criteria met."""
        from canvigator_llm import _aggregate_pass_fail
        evals = {
            'pass_criteria_evaluations': [
                {'criterion': 'a', 'status': 'met'},
                {'criterion': 'b', 'status': 'met'},
            ],
            'fatal_errors_evaluations': [{'error': 'x', 'status': 'present'}],
        }
        assert _aggregate_pass_fail(evals, 'explain') == 'fail'

    def test_empty_criteria_passes(self):
        """No pass criteria + no fatal errors -> pass (default 1.0 score)."""
        from canvigator_llm import _aggregate_pass_fail
        evals = {'pass_criteria_evaluations': [], 'fatal_errors_evaluations': []}
        assert _aggregate_pass_fail(evals, 'explain') == 'pass'

    def test_draw_mode_visual_elements_below_threshold_fails(self):
        """Draw mode: visual elements below threshold forces fail even if criteria met."""
        from canvigator_llm import _aggregate_pass_fail
        evals = {
            'pass_criteria_evaluations': [{'criterion': 'a', 'status': 'met'}],
            'fatal_errors_evaluations': [],
            'visual_elements_evaluations': [
                {'element': 'x', 'status': 'no'},
                {'element': 'y', 'status': 'no'},
            ],
        }
        assert _aggregate_pass_fail(evals, 'draw') == 'fail'

    def test_draw_mode_unclear_counts_as_half(self):
        """Draw mode: unclear visual elements count as 0.5."""
        from canvigator_llm import _aggregate_pass_fail
        evals = {
            'pass_criteria_evaluations': [{'criterion': 'a', 'status': 'met'}],
            'fatal_errors_evaluations': [],
            'visual_elements_evaluations': [
                {'element': 'x', 'status': 'unclear'},
                {'element': 'y', 'status': 'unclear'},
            ],
        }
        # 0.5 + 0.5 = 1.0 / 2 = 0.5 exactly = pass
        assert _aggregate_pass_fail(evals, 'draw') == 'pass'

    def test_draw_mode_no_visual_elements_defaults_to_pass_score(self):
        """Empty visual elements list defaults visual score to 1.0 (auto-pass on that axis)."""
        from canvigator_llm import _aggregate_pass_fail
        evals = {
            'pass_criteria_evaluations': [{'criterion': 'a', 'status': 'met'}],
            'fatal_errors_evaluations': [],
            'visual_elements_evaluations': [],
        }
        assert _aggregate_pass_fail(evals, 'draw') == 'pass'


class TestVoteAssessments:
    """Tests for canvigator_llm._vote_assessments."""

    def test_unanimous_pass_yields_high_confidence(self):
        """3-0 pass -> result=pass, confidence=high."""
        from canvigator_llm import _vote_assessments
        runs = [
            ('pass', 'Good.', {'pass_criteria_evaluations': []}),
            ('pass', 'Solid.', {'pass_criteria_evaluations': []}),
            ('pass', 'OK.', {'pass_criteria_evaluations': []}),
        ]
        result, confidence, feedback, _ = _vote_assessments(runs)
        assert result == 'pass'
        assert confidence == 'high'
        assert feedback == 'Good.'  # First matching run's feedback

    def test_majority_pass_yields_borderline(self):
        """2-1 pass -> result=pass, confidence=borderline."""
        from canvigator_llm import _vote_assessments
        runs = [
            ('fail', 'Off-topic.', {}),
            ('pass', 'Mostly there.', {}),
            ('pass', 'Acceptable.', {}),
        ]
        result, confidence, feedback, _ = _vote_assessments(runs)
        assert result == 'pass'
        assert confidence == 'borderline'
        assert feedback == 'Mostly there.'  # First matching run

    def test_majority_fail_yields_borderline(self):
        """1-2 fail -> result=fail, confidence=borderline."""
        from canvigator_llm import _vote_assessments
        runs = [
            ('pass', 'Looks good.', {}),
            ('fail', 'Missed it.', {}),
            ('fail', 'Off-topic.', {}),
        ]
        result, confidence, feedback, _ = _vote_assessments(runs)
        assert result == 'fail'
        assert confidence == 'borderline'
        assert feedback == 'Missed it.'

    def test_empty_runs_returns_error(self):
        """Empty runs list returns 'error' with empty feedback, so nothing can be sent."""
        from canvigator_llm import _vote_assessments
        result, confidence, feedback, _ = _vote_assessments([])
        assert result == 'error'
        assert feedback == ''

    def test_error_runs_are_ignored(self):
        """Errored runs don't vote and their (empty) feedback is never chosen; one valid run of three is 'low', not 'high'."""
        from canvigator_llm import _vote_assessments
        runs = [
            ('error', '', {}),
            ('fail', 'Missed the base case.', {}),
            ('error', '', {}),
        ]
        result, confidence, feedback, _ = _vote_assessments(runs)
        assert result == 'fail'
        assert confidence == 'low'
        assert feedback == 'Missed the base case.'

    def test_split_with_an_errored_run_is_borderline(self):
        """A split among the valid runs stays 'borderline' (the digest's struggle signal) even when a run errored."""
        from canvigator_llm import _vote_assessments
        result, confidence, _, _ = _vote_assessments([('pass', 'ok', {}), ('error', '', {}), ('fail', 'no', {})])
        assert (result, confidence) == ('pass', 'borderline')

    def test_all_error_runs_return_error(self):
        """When every run errored the verdict is 'error', not a default fail or pass."""
        from canvigator_llm import _vote_assessments
        result, confidence, feedback, _ = _vote_assessments([('error', '', {})] * 3)
        assert (result, confidence, feedback) == ('error', '', '')


# ---------------------------------------------------------------------------
# canvigator_llm: exemplar parsing
# ---------------------------------------------------------------------------

class TestParseExemplars:
    """Tests for canvigator_llm._parse_exemplars."""

    def test_parses_clean_json(self):
        """All four exemplar fields are extracted from a clean JSON object."""
        from canvigator_llm import _parse_exemplars
        resp = (
            '{"exemplar_pass": "It halves the array each step.",'
            ' "exemplar_pass_note": "Captures the core idea.",'
            ' "exemplar_fail": "It looks at every element.",'
            ' "exemplar_fail_note": "Describes linear search instead."}'
        )
        out = _parse_exemplars(resp)
        assert out['exemplar_pass'] == 'It halves the array each step.'
        assert out['exemplar_pass_note'] == 'Captures the core idea.'
        assert out['exemplar_fail'] == 'It looks at every element.'
        assert out['exemplar_fail_note'] == 'Describes linear search instead.'

    def test_handles_fences(self):
        """Markdown fences are stripped."""
        from canvigator_llm import _parse_exemplars
        resp = '```json\n{"exemplar_pass": "X", "exemplar_pass_note": "", "exemplar_fail": "", "exemplar_fail_note": ""}\n```'
        out = _parse_exemplars(resp)
        assert out['exemplar_pass'] == 'X'

    def test_malformed_returns_empty(self):
        """Malformed JSON returns the empty exemplar dict."""
        from canvigator_llm import _parse_exemplars
        out = _parse_exemplars('not json')
        assert out == {
            'exemplar_pass': '', 'exemplar_pass_note': '',
            'exemplar_fail': '', 'exemplar_fail_note': '',
        }


# ---------------------------------------------------------------------------
# canvigator_quiz: locked-example sampler (Tier 3C)
# ---------------------------------------------------------------------------

class TestCollectLockedExamples:
    """Tests for CanvigatorQuiz._collectLockedExamples."""

    def _stub(self):
        """Return a CanvigatorQuiz stand-in carrying just _collectLockedExamples."""
        from canvigator_quiz import CanvigatorQuiz

        class _Stub:
            LOCKED_EXAMPLES_PER_BUCKET = CanvigatorQuiz.LOCKED_EXAMPLES_PER_BUCKET
            _collectLockedExamples = CanvigatorQuiz._collectLockedExamples

        return _Stub()

    def _df(self, rows):
        """Build an assessments DataFrame from row dicts."""
        from canvigator_quiz import CanvigatorQuiz
        return pd.DataFrame(rows, columns=CanvigatorQuiz.ASSESSMENTS_COLUMNS)

    def _row(self, sid, qid, result, transcript, sent=1, mode='explain', feedback='fb'):
        """Convenience row builder."""
        return {
            'student_id': sid, 'student_name': f's{sid}', 'question_id': qid,
            'question_mode': mode, 'conversation_id': 100 + sid,
            'result': result, 'confidence': 'high', 'feedback': feedback,
            'transcript': transcript, 'criteria_evaluations': '',
            'assessed_at': '', 'sent_assessment': sent, 'sent_at': '',
        }

    def test_empty_df_returns_empty(self):
        """An empty DataFrame yields no examples."""
        from canvigator_quiz import CanvigatorQuiz
        out = self._stub()._collectLockedExamples(
            pd.DataFrame(columns=CanvigatorQuiz.ASSESSMENTS_COLUMNS), 42,
        )
        assert out == []

    def test_only_includes_sent_assessments(self):
        """sent_assessment=0 rows are skipped."""
        df = self._df([
            self._row(1, 42, 'pass', 'good response', sent=1),
            self._row(2, 42, 'pass', 'also good', sent=0),
        ])
        out = self._stub()._collectLockedExamples(df, 42)
        responses = [e['response'] for e in out]
        assert 'good response' in responses
        assert 'also good' not in responses

    def test_only_includes_matching_question_id(self):
        """Rows for a different question_id are filtered out."""
        df = self._df([
            self._row(1, 42, 'pass', 'matches'),
            self._row(2, 99, 'pass', 'wrong question'),
        ])
        out = self._stub()._collectLockedExamples(df, 42)
        responses = [e['response'] for e in out]
        assert responses == ['matches']

    def test_skips_rows_with_empty_transcript(self):
        """Rows whose transcript is empty (e.g. draw mode) are skipped."""
        df = self._df([
            self._row(1, 42, 'pass', '', mode='draw'),
            self._row(2, 42, 'pass', 'has text'),
        ])
        out = self._stub()._collectLockedExamples(df, 42)
        responses = [e['response'] for e in out]
        assert responses == ['has text']

    def test_skips_draw_mode_even_with_transcript(self):
        """Draw mode is filtered before sampling, regardless of transcript."""
        df = self._df([
            self._row(1, 42, 'pass', 'something', mode='draw'),
            self._row(2, 42, 'pass', 'explain text', mode='explain'),
        ])
        out = self._stub()._collectLockedExamples(df, 42)
        responses = [e['response'] for e in out]
        assert responses == ['explain text']

    def test_returns_both_passes_and_fails(self):
        """Both pass and fail buckets are sampled."""
        df = self._df([
            self._row(1, 42, 'pass', 'pass-resp'),
            self._row(2, 42, 'fail', 'fail-resp'),
        ])
        out = self._stub()._collectLockedExamples(df, 42)
        results = sorted(e['result'] for e in out)
        assert results == ['fail', 'pass']

    def test_caps_per_bucket(self):
        """No more than LOCKED_EXAMPLES_PER_BUCKET examples per result label."""
        from canvigator_quiz import CanvigatorQuiz
        cap = CanvigatorQuiz.LOCKED_EXAMPLES_PER_BUCKET
        rows = [self._row(i, 42, 'pass', f'resp{i}') for i in range(cap + 4)]
        df = self._df(rows)
        out = self._stub()._collectLockedExamples(df, 42)
        passes = [e for e in out if e['result'] == 'pass']
        assert len(passes) == cap


class TestGetQuizQuestionsPosition:
    """Tests that getQuizQuestions enumerates `position` as 1..N regardless of Canvas's stale `position` field."""

    def _stub_quiz(self, canvas_questions, tmp_path):
        """Build a CanvigatorQuiz instance bypassing __init__ for direct method tests."""
        from canvigator_quiz import CanvigatorQuiz

        class _Config:
            def __init__(self, data_path):
                self.data_path = data_path
                self.quiz_prefix = 'quiz'

        class _CanvasQuiz:
            id = 999
            assignment_id = 12345

        quiz = CanvigatorQuiz.__new__(CanvigatorQuiz)
        quiz.canvas_quiz = _CanvasQuiz()
        quiz.config = _Config(tmp_path)
        quiz.quiz_questions = canvas_questions
        return quiz

    def _question_stub(self, qid, position, name, qtype='multiple_choice_question', text='', pp=1.0):
        """Build a minimal stand-in for a canvasapi QuizQuestion object."""
        class _Q:
            pass
        q = _Q()
        q.id = qid
        q.position = position
        q.question_name = name
        q.question_type = qtype
        q.question_text = text
        q.points_possible = pp
        q.answers = []
        return q

    def test_position_is_one_based_enumeration(self, tmp_path):
        """`position` reflects iteration order, not Canvas's stale per-question position field."""
        # Canvas reports stale positions: out-of-order values, gaps from removed questions
        canvas_questions = [
            self._question_stub(101, position=7, name='Q one'),     # stale 7
            self._question_stub(102, position=2, name='Q two'),     # stale 2
            self._question_stub(103, position=42, name='Q three'),  # stale 42 (gap)
        ]
        quiz = self._stub_quiz(canvas_questions, tmp_path)
        quiz.getQuizQuestions(tag=False)

        out_files = list(tmp_path.glob('quiz999_questions_*.csv'))
        assert len(out_files) == 1
        df = pd.read_csv(out_files[0])

        # Position is 1..N in iteration order, ignoring Canvas's reported values
        assert list(df['position']) == [1, 2, 3]
        assert list(df['question_id']) == [101, 102, 103]
        assert list(df['question_name']) == ['Q one', 'Q two', 'Q three']


# ---------------------------------------------------------------------------
# Multi-quiz reminder tests (--all path for send-quiz-reminder)
# ---------------------------------------------------------------------------

class TestClassifyStudentForQuiz:
    """Tests for CanvigatorQuiz._classifyStudentForQuiz."""

    def _quiz(self):
        """Return a CanvigatorQuiz instance bypassing __init__ for direct method tests."""
        from canvigator_quiz import CanvigatorQuiz
        return CanvigatorQuiz.__new__(CanvigatorQuiz)

    def test_no_attempt(self):
        """Student missing from quiz_scores → 'no attempt' with no bullets."""
        result = self._quiz()._classifyStudentForQuiz(
            student_id=99, quiz_scores={}, points_possible=10.0,
            subs_by_q_df=None, events_df=None, question_info={},
        )
        assert result == ('no attempt', None)

    def test_imperfect_score_with_bullets(self, monkeypatch):
        """Student with score < points_possible → 'score x/y' with bullet section."""
        quiz = self._quiz()
        monkeypatch.setattr(quiz, '_buildMissedBulletsForStudent',
                            lambda sid, df, qi: '\n• Q1: keywords (5/10 pts)')
        result = quiz._classifyStudentForQuiz(
            student_id=42, quiz_scores={42: 7}, points_possible=10,
            subs_by_q_df=None, events_df=None, question_info={},
        )
        assert result[0] == 'score 7/10'
        assert 'Q1: keywords' in result[1]

    def test_perfect_with_blur(self, monkeypatch):
        """Student with perfect score and blur events → 'page blur' with bullets."""
        quiz = self._quiz()
        monkeypatch.setattr(quiz, '_buildBlurBulletsForStudent',
                            lambda sid, df, qi: '\n• Q2: stuff')
        result = quiz._classifyStudentForQuiz(
            student_id=42, quiz_scores={42: 10}, points_possible=10,
            subs_by_q_df=None, events_df=None, question_info={},
        )
        assert result[0] == 'page blur'
        assert 'Q2: stuff' in result[1]

    def test_perfect_no_blur_returns_perfect_clean(self, monkeypatch):
        """Perfect score with no blur events → 'perfect clean' (encourage retake)."""
        quiz = self._quiz()
        monkeypatch.setattr(quiz, '_buildBlurBulletsForStudent', lambda sid, df, qi: None)
        result = quiz._classifyStudentForQuiz(
            student_id=42, quiz_scores={42: 10}, points_possible=10,
            subs_by_q_df=None, events_df=None, question_info={},
        )
        assert result == ('perfect clean', None)


class TestComposeMultiQuizReminder:
    """Tests for canvigator_course._composeMultiQuizReminder."""

    def test_orders_sections_in_input_order(self):
        """Sections are emitted in the order provided in state_list."""
        from canvigator_course import _composeMultiQuizReminder
        state_list = [
            {'quiz_name': 'Quiz A', 'due_at': '2026-05-01T12:00:00Z',
             'points_possible': 10, 'reason': 'no attempt', 'bullets': None},
            {'quiz_name': 'Quiz B', 'due_at': '2026-05-05T12:00:00Z',
             'points_possible': 10, 'reason': 'score 7/10',
             'bullets': '\n• Q1: foo (5/10 pts)'},
            {'quiz_name': 'Quiz C', 'due_at': '2026-05-10T12:00:00Z',
             'points_possible': 10, 'reason': 'page blur', 'bullets': '\n• Q2: bar'},
        ]
        body = _composeMultiQuizReminder('Alex', state_list)

        # Greeting and structure
        assert body.startswith('Hello Alex,')

        # Order check: A appears before B which appears before C
        i_a = body.index('Quiz A')
        i_b = body.index('Quiz B')
        i_c = body.index('Quiz C')
        assert i_a < i_b < i_c

        # Per-section formatting
        assert 'Quiz A (due 2026-05-01) — not yet attempted' in body
        assert 'Quiz B (due 2026-05-05) — score 7/10' in body
        assert '• Q1: foo (5/10 pts)' in body
        assert 'Quiz C (due 2026-05-10) — perfect score' in body
        assert '• Q2: bar' in body

        # NOTE disclaimer present
        assert 'auto-generated message' in body

    def test_handles_missing_due_at(self):
        """A quiz with no due_at falls back to '?' in the section header."""
        from canvigator_course import _composeMultiQuizReminder
        body = _composeMultiQuizReminder('Sam', [
            {'quiz_name': 'Q', 'due_at': None,
             'points_possible': 5, 'reason': 'no attempt', 'bullets': None},
        ])
        assert 'Q (due ?)' in body

    def test_skips_bullets_when_none(self):
        """Section with bullets=None renders just the header, no nested bullet block."""
        from canvigator_course import _composeMultiQuizReminder
        body = _composeMultiQuizReminder('Sam', [
            {'quiz_name': 'Q1', 'due_at': '2026-05-01T12:00:00Z',
             'points_possible': 5, 'reason': 'no attempt', 'bullets': None},
        ])
        assert 'Q1 (due 2026-05-01) — not yet attempted' in body
        # Only the section header bullet appears — no nested bullets below it.
        assert body.count('•') == 1

    def test_perfect_clean_section(self):
        """A 'perfect clean' state renders a retake-encouraging section header."""
        from canvigator_course import _composeMultiQuizReminder
        body = _composeMultiQuizReminder('Sam', [
            {'quiz_name': 'Q5', 'due_at': '2026-05-15T12:00:00Z',
             'points_possible': 10, 'reason': 'perfect clean', 'bullets': None},
        ])
        assert 'Q5 (due 2026-05-15) — nice work, perfect score with no window changes' in body
        assert 'consider retaking' in body

    def test_single_quiz_keeps_top_level_bullets(self):
        """With only one quiz, bullets stay at top level (preamble preserved, no indent)."""
        from canvigator_course import _composeMultiQuizReminder
        bullets_block = (
            "\n\nThe questions that you missed on this most recent attempt covered "
            "the concepts/topics:\n• Q1: foo (5/10 pts)\n• Q3: bar (2/10 pts)"
        )
        body = _composeMultiQuizReminder('Sam', [
            {'quiz_name': 'Quiz Solo', 'due_at': '2026-05-01T12:00:00Z',
             'points_possible': 10, 'reason': 'score 7/10', 'bullets': bullets_block},
        ])
        # Preamble is preserved
        assert 'covered the concepts/topics' in body
        # Bullets are NOT indented (no '  •' anywhere)
        assert '\n  •' not in body
        # Top-level bullets present
        assert '\n• Q1: foo (5/10 pts)' in body

    def test_multi_quiz_indents_bullets_as_sub_bullets(self):
        """With 2+ quizzes, per-question bullets become 2-space-indented sub-bullets and the preamble is dropped."""
        from canvigator_course import _composeMultiQuizReminder
        missed_block = (
            "\n\nThe questions that you missed on this most recent attempt covered "
            "the concepts/topics:\n• Q1: foo (5/10 pts)\n• Q3: bar (2/10 pts)"
        )
        blur_block = (
            "\n\nThe questions that you changed window focus on covered the concepts/topics:"
            "\n• Q2: baz"
        )
        body = _composeMultiQuizReminder('Sam', [
            {'quiz_name': 'Quiz A', 'due_at': '2026-05-01T12:00:00Z',
             'points_possible': 10, 'reason': 'score 7/10', 'bullets': missed_block},
            {'quiz_name': 'Quiz B', 'due_at': '2026-05-05T12:00:00Z',
             'points_possible': 10, 'reason': 'page blur', 'bullets': blur_block},
        ])
        # Quiz names render as top-level bullets
        assert '\n• Quiz A (due 2026-05-01) — score 7/10' in body
        assert '\n• Quiz B (due 2026-05-05) — perfect score' in body
        # Per-question bullets are 2-space-indented sub-bullets
        assert '\n  • Q1: foo (5/10 pts)' in body
        assert '\n  • Q3: bar (2/10 pts)' in body
        assert '\n  • Q2: baz' in body
        # Preamble dropped in nested mode
        assert 'covered the concepts/topics' not in body


class TestSendAllQuizRemindersFiltering:
    """Tests for sendAllQuizReminders quiz filtering and missing-CSV skip."""

    def _make_course_stub(self, quizzes, students):
        """Build a CanvigatorCourse instance bypassing __init__ for direct method tests."""
        from canvigator_course import CanvigatorCourse

        class _CanvasCourse:
            def __init__(self, quizzes):
                self._quizzes = quizzes
                self.course_code = 'CSI-3300-001-12345'

            def get_quizzes(self):
                return self._quizzes

        course = CanvigatorCourse.__new__(CanvigatorCourse)
        course.canvas = None
        course.canvas_course = _CanvasCourse(quizzes)
        course.config = None
        course.students = students
        course.verbose = False
        return course

    def test_filters_to_eligible_quizzes_and_skips_when_empty(self, capsys, monkeypatch):
        """When no quiz passes is_quiz_open_for_reminder, the method returns early."""
        from datetime import timezone as _tz
        # Past-due quiz only
        quizzes = [_StubQuiz(published=True, due_at='2026-01-01T12:00:00Z')]
        course = self._make_course_stub(quizzes, students=[{'id': 1, 'name': 'Alice A'}])

        # Freeze "now" so the past quiz remains past
        from canvigator_utils import is_quiz_open_for_reminder as orig
        ref_now = datetime(2026, 4, 24, 12, 0, 0, tzinfo=_tz.utc)
        monkeypatch.setattr('canvigator_course.cu.is_quiz_open_for_reminder',
                            lambda q: orig(q, now=ref_now))

        course.sendAllQuizReminders(dry_run=True)
        captured = capsys.readouterr().out
        assert 'No published quizzes with a future due date' in captured

    def test_skips_quizzes_missing_tagged_csv(self, capsys, monkeypatch, caplog):
        """A quiz whose _loadQuestionInfo raises FileNotFoundError is skipped with a warning."""
        import logging as _logging
        from datetime import timezone as _tz
        # One eligible quiz; the only quiz lacks the tagged CSV
        quizzes = [_StubQuiz(published=True, due_at='2026-12-31T12:00:00Z')]
        # give it required attrs the constructor will need
        quizzes[0].id = 999
        quizzes[0].title = 'Quiz Z'
        quizzes[0].points_possible = 10
        course = self._make_course_stub(quizzes, students=[{'id': 1, 'name': 'Alice A'}])

        from canvigator_utils import is_quiz_open_for_reminder as orig
        ref_now = datetime(2026, 4, 24, 12, 0, 0, tzinfo=_tz.utc)
        monkeypatch.setattr('canvigator_course.cu.is_quiz_open_for_reminder',
                            lambda q: orig(q, now=ref_now))

        # Stub the CanvigatorQuiz constructor to return an object whose
        # _loadQuestionInfo raises FileNotFoundError.
        class _FakeQuiz:
            def __init__(self, *a, **kw):
                pass

            def _loadQuestionInfo(self):
                raise FileNotFoundError('No *_questions_w_tags_*.csv found for quiz')
        monkeypatch.setattr('canvigator_course.cq.CanvigatorQuiz', _FakeQuiz)

        with caplog.at_level(_logging.WARNING, logger='canvigator_course'):
            course.sendAllQuizReminders(dry_run=True)
        captured = capsys.readouterr().out
        assert "Skipping 'Quiz Z'" in captured
        assert any("Skipping 'Quiz Z'" in r.message for r in caplog.records)
        # The only quiz was not checked, so the run must not claim everyone is caught up
        assert 'All students are caught up' not in captured
        assert "No reminders to send from the 0 of 1 quiz(zes) that could be checked. Not checked: 'Quiz Z'" in captured

    def _eligible_quizzes(self, monkeypatch, titles):
        """Return future-due stub quizzes with the given titles, with 'now' frozen before their due date."""
        from datetime import timezone as _tz
        from canvigator_utils import is_quiz_open_for_reminder as orig
        ref_now = datetime(2026, 4, 24, 12, 0, 0, tzinfo=_tz.utc)
        monkeypatch.setattr('canvigator_course.cu.is_quiz_open_for_reminder', lambda q: orig(q, now=ref_now))
        quizzes = []
        for n, title in enumerate(titles, start=1):
            q = _StubQuiz(published=True, due_at='2026-12-31T12:00:00Z')
            q.id, q.title, q.points_possible = n, title, 10
            quizzes.append(q)
        return quizzes

    def test_all_reports_unavailable_does_not_claim_caught_up(self, capsys, monkeypatch):
        """When every quiz report times out, the run says the quizzes were not checked, not that all are caught up."""
        quizzes = self._eligible_quizzes(monkeypatch, ['Quiz A', 'Quiz B'])
        course = self._make_course_stub(quizzes, students=[{'id': 1, 'name': 'Alice A'}])
        with patch('canvigator_course.cq.CanvigatorQuiz', side_effect=[TimeoutError('not ready'), TimeoutError('not ready')]):
            course.sendAllQuizReminders(dry_run=True)
        captured = capsys.readouterr().out
        assert 'All students are caught up' not in captured
        assert "No reminders to send from the 0 of 2 quiz(zes) that could be checked. Not checked: 'Quiz A', 'Quiz B'" in captured

    def test_skipped_quiz_is_named_at_the_send_step(self, monkeypatch):
        """With one report unavailable, the send-step header counts only the checked quiz and names the skipped one."""
        quizzes = self._eligible_quizzes(monkeypatch, ['Quiz A', 'Quiz B'])
        course = self._make_course_stub(quizzes, students=[{'id': 1, 'name': 'Alice A'}])
        course.config = MagicMock()
        loaded = MagicMock()
        loaded._tryLoadRecentSubmissions.return_value = True
        loaded._classifyStudentForQuiz.return_value = ('not attempted', ['Q1'])
        with patch('canvigator_course.cq.CanvigatorQuiz', side_effect=[TimeoutError('not ready'), loaded]), \
             patch('canvigator_course.cq._sendOrPreviewMessages') as preview, \
             patch('canvigator_course._saveCourseReminderManifest'), \
             patch('canvigator_course._composeMultiQuizReminder', return_value='msg'):
            course.sendAllQuizReminders(dry_run=True)
        messages, _, header = preview.call_args.args
        assert len(messages) == 1
        assert 'covering 1 quiz(zes)' in header
        assert "do not cover 1 quiz(zes) that could not be checked: 'Quiz A'" in header

    def test_no_skips_keeps_the_caught_up_message_and_plain_header(self, capsys, monkeypatch):
        """With every quiz checked, the caught-up message and the header are unchanged."""
        quizzes = self._eligible_quizzes(monkeypatch, ['Quiz A'])
        course = self._make_course_stub(quizzes, students=[{'id': 1, 'name': 'Alice A'}])
        course.config = MagicMock()
        loaded = MagicMock()
        loaded._tryLoadRecentSubmissions.return_value = True
        loaded._classifyStudentForQuiz.return_value = None
        with patch('canvigator_course.cq.CanvigatorQuiz', return_value=loaded):
            course.sendAllQuizReminders(dry_run=True)
        assert 'All students are caught up' in capsys.readouterr().out

        loaded._classifyStudentForQuiz.return_value = ('not attempted', ['Q1'])
        with patch('canvigator_course.cq.CanvigatorQuiz', return_value=loaded), \
             patch('canvigator_course.cq._sendOrPreviewMessages') as preview, \
             patch('canvigator_course._saveCourseReminderManifest'), \
             patch('canvigator_course._composeMultiQuizReminder', return_value='msg'):
            course.sendAllQuizReminders(dry_run=True)
        header = preview.call_args.args[2]
        assert 'covering 1 quiz(zes)' in header and 'WARNING' not in header

    def _dry_run_two_quizzes(self, monkeypatch, tmp_path, first_quiz):
        """Dry-run two eligible quizzes into ``tmp_path``; the first loads as ``first_quiz``, the second has a reminder."""
        quizzes = self._eligible_quizzes(monkeypatch, ['Quiz A', 'Quiz B'])
        course = self._make_course_stub(quizzes, students=[{'id': 1, 'name': 'Alice A'}])
        course.config = SimpleNamespace(data_path=tmp_path)
        loaded = MagicMock()
        loaded._tryLoadRecentSubmissions.return_value = True
        loaded._classifyStudentForQuiz.return_value = ('not attempted', ['Q1'])
        with patch('canvigator_course.cq.CanvigatorQuiz', side_effect=[first_quiz, loaded]), \
             patch('canvigator_course.cq._sendOrPreviewMessages'), \
             patch('canvigator_course._composeMultiQuizReminder', return_value='msg'):
            course.sendAllQuizReminders(dry_run=True)
        return course

    def test_dry_run_with_unavailable_report_does_not_authorize_send_all(self, capsys, monkeypatch, tmp_path):
        """A dry run that skipped a quiz for an unavailable report writes no manifest, so --send-all refuses."""
        course = self._dry_run_two_quizzes(monkeypatch, tmp_path, TimeoutError('not ready'))
        assert list(tmp_path.glob('course_reminder_sent_dryrun_*.csv')) == []
        captured = capsys.readouterr().out
        assert "No dry-run manifest written" in captured and "'Quiz A'" in captured
        with pytest.raises(RuntimeError, match='--send-all requires a fresh --dry-run'):
            course.sendAllQuizReminders(send_all=True)

    def test_dry_run_with_untagged_quiz_still_writes_manifest(self, monkeypatch, tmp_path):
        """A quiz skipped for a missing tagged-questions CSV does not withhold the dry-run manifest."""
        untagged = MagicMock()
        untagged._loadQuestionInfo.side_effect = FileNotFoundError('No *_questions_w_tags_*.csv found for quiz')
        self._dry_run_two_quizzes(monkeypatch, tmp_path, untagged)
        assert len(list(tmp_path.glob('course_reminder_sent_dryrun_*.csv'))) == 1

    def test_clean_dry_run_writes_manifest(self, monkeypatch, tmp_path):
        """With every quiz checked, the dry run writes the manifest that authorizes --send-all."""
        loaded = MagicMock()
        loaded._tryLoadRecentSubmissions.return_value = True
        loaded._classifyStudentForQuiz.return_value = None
        self._dry_run_two_quizzes(monkeypatch, tmp_path, loaded)
        assert len(list(tmp_path.glob('course_reminder_sent_dryrun_*.csv'))) == 1


# ---------------------------------------------------------------------------
# canvigator_assignment tests
# ---------------------------------------------------------------------------

class TestCanvigatorAssignment:
    """Tests for canvigator_assignment helpers and class methods."""

    def _make_assignment_obj(self, points_possible=1):
        """Build a minimal stand-in for a Canvas Assignment object."""
        return SimpleNamespace(id=999, points_possible=points_possible)

    def _make_instance(self, points_possible=1):
        """Build a CanvigatorAssignment with mocked dependencies."""
        from canvigator_assignment import CanvigatorAssignment
        return CanvigatorAssignment(
            canvas=MagicMock(),
            course=MagicMock(),
            canvas_assignment=self._make_assignment_obj(points_possible),
            config=MagicMock(),
        )

    def test_is_media_recording_assignment_filter(self):
        """Filter passes only assignments whose submission_types is exactly ['media_recording']."""
        from canvigator_assignment import _isMediaRecordingAssignment
        assert _isMediaRecordingAssignment(SimpleNamespace(submission_types=['media_recording'])) is True
        assert _isMediaRecordingAssignment(SimpleNamespace(submission_types=['online_text_entry'])) is False
        # Mixed types must NOT match — we want recording-only assignments.
        assert _isMediaRecordingAssignment(SimpleNamespace(submission_types=['media_recording', 'online_upload'])) is False
        assert _isMediaRecordingAssignment(SimpleNamespace(submission_types=None)) is False
        assert _isMediaRecordingAssignment(SimpleNamespace(submission_types=[])) is False

    def test_extract_audio_url_from_media_comment(self):
        """media_comment with an audio media_type yields a .m4a extension."""
        ca = self._make_instance()
        sub = SimpleNamespace(media_comment={'url': 'https://canvas/audio.m4a', 'media_type': 'audio'})
        url, ext = ca._extractAudioUrl(sub)
        assert url == 'https://canvas/audio.m4a'
        assert ext == '.m4a'

    def test_extract_audio_url_video_media_comment_uses_mp4(self):
        """A video media_comment yields an .mp4 extension instead of .m4a."""
        ca = self._make_instance()
        sub = SimpleNamespace(media_comment={'url': 'https://canvas/v.mp4', 'media_type': 'video'})
        url, ext = ca._extractAudioUrl(sub)
        assert url == 'https://canvas/v.mp4'
        assert ext == '.mp4'

    def test_extract_audio_url_from_attachment_fallback(self):
        """When no media_comment is present, audio attachments are picked up by mime type."""
        ca = self._make_instance()
        sub = SimpleNamespace(
            media_comment=None,
            attachments=[{
                'url': 'https://canvas/file.webm',
                'filename': 'recording.webm',
                'content-type': 'audio/webm',
            }],
        )
        url, ext = ca._extractAudioUrl(sub)
        assert url == 'https://canvas/file.webm'
        assert ext == '.webm'

    def test_extract_audio_url_returns_none_when_empty(self):
        """A submission with neither media_comment nor attachments returns (None, None)."""
        ca = self._make_instance()
        sub = SimpleNamespace(media_comment=None, attachments=[])
        assert ca._extractAudioUrl(sub) == (None, None)

    def test_extract_audio_url_skips_non_audio_attachments(self):
        """Non-audio attachments (e.g. PDFs) are ignored."""
        ca = self._make_instance()
        sub = SimpleNamespace(
            media_comment=None,
            attachments=[
                {'url': 'https://canvas/notes.pdf', 'filename': 'notes.pdf', 'content-type': 'application/pdf'},
            ],
        )
        assert ca._extractAudioUrl(sub) == (None, None)

    def test_build_recording_row_shape(self):
        """_buildRecordingRow returns a dict with all expected columns populated; grade defaults to empty."""
        ca = self._make_instance()
        sub = SimpleNamespace(user_id=42, id=7, submitted_at='2026-05-01T12:00:00Z')
        row = ca._buildRecordingRow(sub, 'Alice', 'data/course/media_recordings/assignment999/42_7.wav', 'hello')
        assert row['student_id'] == 42
        assert row['student_name'] == 'Alice'
        assert row['submission_id'] == 7
        assert row['submitted_at'] == '2026-05-01T12:00:00Z'
        assert row['audio_path'] == 'data/course/media_recordings/assignment999/42_7.wav'
        assert row['transcript'] == 'hello'
        assert 'transcribed_at' in row and row['transcribed_at']
        # Default grade=None yields empty grade and graded_at columns.
        assert row['grade'] == ''
        assert row['graded_at'] == ''

    def test_build_recording_row_records_grade_and_graded_at(self):
        """When a grade is passed, _buildRecordingRow records the value and a graded_at timestamp."""
        ca = self._make_instance()
        sub = SimpleNamespace(user_id=42, id=7, submitted_at='2026-05-01T12:00:00Z')
        row = ca._buildRecordingRow(sub, 'Alice', 'audio.wav', 'hello', grade=0.5)
        assert row['grade'] == 0.5
        assert row['graded_at']  # non-empty ISO timestamp

    def test_post_grade_dry_run_does_not_call_edit(self):
        """In dry-run mode, _postGrade skips Submission.edit and returns False."""
        ca = self._make_instance(points_possible=3)
        sub = MagicMock()
        sub.user_id = 42
        result = ca._postGrade(sub, 3, dry_run=True)
        assert result is False
        sub.edit.assert_not_called()

    def test_post_grade_real_call_uses_points_possible(self):
        """A real grade post calls Submission.edit with posted_grade=points_possible."""
        ca = self._make_instance(points_possible=5)
        sub = MagicMock()
        sub.user_id = 42
        result = ca._postGrade(sub, 5, dry_run=False)
        assert result is True
        sub.edit.assert_called_once_with(submission={'posted_grade': 5})

    def test_post_grade_logs_warning_on_failure(self, caplog):
        """When Submission.edit raises, _postGrade logs a warning and returns False."""
        import logging as _logging
        ca = self._make_instance(points_possible=2)
        sub = MagicMock()
        sub.user_id = 42
        sub.edit.side_effect = RuntimeError("Canvas down")
        with caplog.at_level(_logging.WARNING, logger='canvigator_assignment'):
            result = ca._postGrade(sub, 2, dry_run=False)
        assert result is False
        assert any('Grade post failed' in r.message for r in caplog.records)

    def test_fetch_audio_invokes_ffmpeg_with_url_and_whitelist(self):
        """_fetchAudio passes the URL directly to ffmpeg with an https-capable protocol whitelist."""
        from canvigator_assignment import _fetchAudio
        audio = Path('/tmp/data/course/media_recordings/assignment999/42_7.wav')
        with patch('canvigator_assignment.subprocess.run') as mock_run:
            mock_run.return_value = SimpleNamespace(returncode=0)
            result = _fetchAudio('https://canvas/manifest.mpd', audio)
        assert result is True
        cmd = mock_run.call_args[0][0]
        assert cmd[0] == 'ffmpeg'
        assert '-protocol_whitelist' in cmd
        whitelist = cmd[cmd.index('-protocol_whitelist') + 1]
        # https must be allowed so ffmpeg can follow DASH/HLS fragment URLs.
        assert 'https' in whitelist
        # Input URL is passed directly, not a local file.
        assert 'https://canvas/manifest.mpd' in cmd
        # Output is audio-only PCM WAV at 16 kHz mono — the format Gemma's
        # audio path accepts. Anything else (e.g. AAC m4a) gets rejected as
        # "image: unknown format" by Ollama's media-type detector.
        assert '-vn' in cmd
        assert 'pcm_s16le' in cmd
        assert cmd[cmd.index('-ar') + 1] == '16000'
        assert cmd[cmd.index('-ac') + 1] == '1'
        assert str(audio) in cmd

    def test_fetch_audio_handles_missing_ffmpeg(self, caplog):
        """When ffmpeg is not on PATH, _fetchAudio returns False and logs a warning."""
        import logging as _logging
        from canvigator_assignment import _fetchAudio
        audio = Path('/tmp/missing/v.m4a')
        with patch('canvigator_assignment.subprocess.run', side_effect=FileNotFoundError()):
            with caplog.at_level(_logging.WARNING, logger='canvigator_assignment'):
                result = _fetchAudio('https://x/y', audio)
        assert result is False
        assert any('ffmpeg not found' in r.message for r in caplog.records)

    def test_fetch_audio_handles_ffmpeg_failure(self, caplog):
        """When ffmpeg exits non-zero, _fetchAudio returns False and logs a warning."""
        import logging as _logging
        from canvigator_assignment import _fetchAudio
        audio = Path('/tmp/v.m4a')
        err = subprocess.CalledProcessError(1, 'ffmpeg', stderr=b'bad input')
        with patch('canvigator_assignment.subprocess.run', side_effect=err):
            with caplog.at_level(_logging.WARNING, logger='canvigator_assignment'):
                result = _fetchAudio('https://x/y', audio)
        assert result is False
        assert any('ffmpeg failed' in r.message for r in caplog.records)

    def test_prompt_for_grade_returns_full_credit_on_empty(self, monkeypatch):
        """Empty input on the prompt awards points_possible (full credit)."""
        from canvigator_assignment import _promptForGrade
        monkeypatch.setattr('builtins.input', lambda _prompt='': '')
        result = _promptForGrade('Alice', 'transcript text', 'audio.wav', points_possible=1)
        assert result == 1.0

    def test_prompt_for_grade_returns_none_on_skip(self, monkeypatch):
        """'s', 'skip' (case-insensitive) record no grade for the student."""
        from canvigator_assignment import _promptForGrade
        for raw in ('s', 'S', 'skip', 'SKIP'):
            monkeypatch.setattr('builtins.input', lambda _prompt='', _raw=raw: _raw)
            assert _promptForGrade('Alice', 'transcript', 'audio.wav', points_possible=1) is None

    def test_prompt_for_grade_returns_numeric_value(self, monkeypatch):
        """A numeric value is returned as a float, even when smaller or larger than points_possible."""
        from canvigator_assignment import _promptForGrade
        monkeypatch.setattr('builtins.input', lambda _prompt='': '0.5')
        assert _promptForGrade('Alice', 't', 'a.wav', points_possible=1) == 0.5
        monkeypatch.setattr('builtins.input', lambda _prompt='': '2')
        assert _promptForGrade('Alice', 't', 'a.wav', points_possible=1) == 2.0

    def test_prompt_for_grade_reprompts_on_invalid(self, monkeypatch):
        """Negative and non-numeric input re-prompt; the eventual valid input is returned."""
        from canvigator_assignment import _promptForGrade
        inputs = iter(['-1', 'oops', '1'])
        monkeypatch.setattr('builtins.input', lambda _prompt='': next(inputs))
        assert _promptForGrade('Alice', 't', 'a.wav', points_possible=1) == 1.0

    def test_collect_unique_tags_lowercases_and_dedupes(self):
        """_collectUniqueTags collapses duplicates across rows, lowercases, and sorts."""
        from canvigator_assignment import _collectUniqueTags
        series = pd.Series([
            'graphs, recursion, hash tables',
            'Hash Tables, big-o',
            'graphs',
            None,
            '   ',
        ])
        assert _collectUniqueTags(series) == ['big-o', 'graphs', 'hash tables', 'recursion']

    def test_render_analysis_report_orders_tags_by_count(self):
        """Tag-grounded analysis section ranks tags by descending student count."""
        from canvigator_assignment import _renderAnalysisReport
        transcripts = [('Alice', 'a'), ('Bob', 'b'), ('Carol', 'c')]
        tag_to_indices = {
            'graphs': [1, 2],
            'recursion': [1, 2, 3],
            'big-o': [],
        }
        report = _renderAnalysisReport(
            'Quiz 1 Check-in', transcripts, ['big-o', 'graphs', 'recursion'],
            tag_to_indices, '- **Confusion**: ...', 5, 2,
        )
        # 'recursion' appears before 'graphs' (3 > 2 students); 'big-o' is reported as unmentioned.
        assert report.index('| recursion |') < report.index('| graphs |')
        assert 'Tags not referenced by anyone' in report
        assert 'big-o' in report.split('Tags not referenced by anyone')[1]
        # Roster section lists each student with their 1-based index.
        assert '\n1. Alice' in report
        assert '\n3. Carol' in report
        # Coverage line surfaces the total/empty counts.
        assert '3 transcripts analyzed' in report
        assert '2 empty' in report


class TestRecordingAnalysisLLM:
    """Tests for the recording-analysis prompt builders and parsers in canvigator_llm."""

    def test_classify_response_filters_to_valid_tags(self):
        """_parse_classify_response only keeps tags that appear in the valid list."""
        from canvigator_llm import _parse_classify_response
        valid = ['graphs', 'recursion', 'hash tables']
        assert _parse_classify_response('graphs, recursion', valid) == ['graphs', 'recursion']
        # Invented tag is dropped; valid tags are preserved.
        assert _parse_classify_response('graphs, dynamic programming', valid) == ['graphs']
        # Case-insensitive match canonicalizes back to the valid form.
        assert _parse_classify_response('Graphs, RECURSION', valid) == ['graphs', 'recursion']

    def test_classify_response_handles_none(self):
        """A 'none' response yields an empty list."""
        from canvigator_llm import _parse_classify_response
        assert _parse_classify_response('none', ['graphs']) == []
        assert _parse_classify_response('  None.  ', ['graphs']) == []
        assert _parse_classify_response('', ['graphs']) == []

    def test_classify_response_dedupes(self):
        """Duplicate tags in the response are emitted once."""
        from canvigator_llm import _parse_classify_response
        assert _parse_classify_response('graphs, graphs, GRAPHS', ['graphs']) == ['graphs']

    def test_build_classify_prompt_includes_tags_and_transcript(self):
        """The classify prompt embeds both the tag list and the transcript verbatim."""
        from canvigator_llm import _build_classify_recording_prompt
        prompt = _build_classify_recording_prompt('I struggled with graphs', ['graphs', 'recursion'])
        assert 'graphs, recursion' in prompt
        assert 'I struggled with graphs' in prompt

    def test_build_themes_prompt_numbers_students(self):
        """The themes prompt labels each transcript with a 1-based 'Student N:' index."""
        from canvigator_llm import _build_themes_prompt
        prompt = _build_themes_prompt(['first', 'second'], ['graphs'])
        assert 'Student 1: first' in prompt
        assert 'Student 2: second' in prompt


# ---------------------------------------------------------------------------
# canvigator_llm quiz-question generation helpers
# ---------------------------------------------------------------------------

class TestQuizQuestionHelpers:
    """Tests for _build_quiz_question_prompt and _parse_quiz_question."""

    def test_build_quiz_question_prompt_includes_seed(self):
        """The instructor's seed appears verbatim in the user prompt."""
        from canvigator_llm import _build_quiz_question_prompt
        seed = "a question on Big-O for binary search"
        prompt = _build_quiz_question_prompt(seed)
        assert seed in prompt
        assert "JSON" in prompt

    def test_build_quiz_question_prompt_handles_empty(self):
        """Empty/None seed still returns a string (the wrapper text)."""
        from canvigator_llm import _build_quiz_question_prompt
        assert isinstance(_build_quiz_question_prompt(""), str)
        assert isinstance(_build_quiz_question_prompt(None), str)

    def test_parse_quiz_question_accepts_multiple_choice(self):
        """A well-formed multiple_choice_question payload round-trips and points_possible is stripped."""
        import json as _json
        from canvigator_llm import _parse_quiz_question
        payload = _json.dumps({
            "question_type": "multiple_choice_question",
            "question_name": "Binary search complexity",
            "question_text": "What is the time complexity of binary search?",
            "points_possible": 5,
            "answers": [
                {"answer_text": "O(log n)", "answer_weight": 100},
                {"answer_text": "O(n)", "answer_weight": 0},
                {"answer_text": "O(n log n)", "answer_weight": 0},
                {"answer_text": "O(1)", "answer_weight": 0},
            ],
        })
        result = _parse_quiz_question(payload)
        assert result is not None
        assert result["question_type"] == "multiple_choice_question"
        assert result["question_name"] == "Binary search complexity"
        assert "points_possible" not in result
        assert len(result["answers"]) == 4

    def test_parse_quiz_question_handles_markdown_fence(self):
        """JSON wrapped in ```json fences is tolerated."""
        from canvigator_llm import _parse_quiz_question
        wrapped = (
            "```json\n"
            '{"question_type": "true_false_question", "question_name": "T/F",'
            ' "question_text": "Quicksort is stable.",'
            ' "answers": [{"answer_text": "True", "answer_weight": 0},'
            ' {"answer_text": "False", "answer_weight": 100}]}'
            "\n```"
        )
        result = _parse_quiz_question(wrapped)
        assert result is not None
        assert result["question_type"] == "true_false_question"
        assert len(result["answers"]) == 2

    def test_parse_quiz_question_rejects_unknown_type(self):
        """Unknown question_type returns None."""
        import json as _json
        from canvigator_llm import _parse_quiz_question
        payload = _json.dumps({
            "question_type": "essay_question",
            "question_name": "Discuss",
            "question_text": "Discuss recursion.",
            "answers": [],
        })
        assert _parse_quiz_question(payload) is None

    def test_parse_quiz_question_rejects_missing_text(self):
        """Missing or empty question_text returns None."""
        import json as _json
        from canvigator_llm import _parse_quiz_question
        payload = _json.dumps({
            "question_type": "multiple_choice_question",
            "question_name": "X",
            "answers": [],
        })
        assert _parse_quiz_question(payload) is None

    def test_parse_quiz_question_allows_empty_answers_for_calculated(self):
        """A calculated_question with formulas/variables and an empty answers list is accepted."""
        import json as _json
        from canvigator_llm import _parse_quiz_question
        payload = _json.dumps({
            "question_type": "calculated_question",
            "question_name": "Doubling",
            "question_text": "What is [x] doubled?",
            "answers": [],
            "variables": [{"name": "x", "min": 1, "max": 10, "scale": 0}],
            "formulas": [{"formula": "x*2"}],
            "formula_decimal_places": 0,
        })
        result = _parse_quiz_question(payload)
        assert result is not None
        assert result["question_type"] == "calculated_question"
        assert result["formulas"] == [{"formula": "x*2"}]

    def test_parse_quiz_question_defaults_missing_name(self):
        """A payload without question_name gets a fallback name."""
        import json as _json
        from canvigator_llm import _parse_quiz_question
        payload = _json.dumps({
            "question_type": "multiple_choice_question",
            "question_text": "Pick one.",
            "answers": [{"answer_text": "A", "answer_weight": 100}],
        })
        result = _parse_quiz_question(payload)
        assert result is not None
        assert result["question_name"] == "Generated question"

    def test_parse_quiz_question_handles_malformed_json(self):
        """Invalid JSON returns None rather than raising."""
        from canvigator_llm import _parse_quiz_question
        assert _parse_quiz_question("not json at all") is None
        assert _parse_quiz_question("") is None
        assert _parse_quiz_question(None) is None

    def test_summarize_draft_renders_multiple_choice(self):
        """A multiple-choice draft summary marks the correct answer with '*' and lists distractors with '-'."""
        from canvigator_llm import _summarize_draft_for_prompt
        draft = {
            "question_type": "multiple_choice_question",
            "question_text": "What is 2+2?",
            "answers": [
                {"answer_text": "3", "answer_weight": 0},
                {"answer_text": "4", "answer_weight": 100},
                {"answer_text": "5", "answer_weight": 0},
            ],
        }
        summary = _summarize_draft_for_prompt(draft)
        assert "What is 2+2?" in summary
        assert "* 4" in summary
        assert "- 3" in summary
        assert "- 5" in summary

    def test_summarize_draft_renders_matching(self):
        """A matching-question draft summary lists 'left -> right' pairs."""
        from canvigator_llm import _summarize_draft_for_prompt
        draft = {
            "question_type": "matching_question",
            "question_text": "Match terms.",
            "answers": [
                {"answer_match_left": "Tree", "answer_match_right": "Hierarchical"},
                {"answer_match_left": "Graph", "answer_match_right": "Network"},
            ],
        }
        summary = _summarize_draft_for_prompt(draft)
        assert "Tree -> Hierarchical" in summary
        assert "Graph -> Network" in summary

    def test_summarize_draft_handles_non_dict(self):
        """Non-dict input returns an empty string rather than raising."""
        from canvigator_llm import _summarize_draft_for_prompt
        assert _summarize_draft_for_prompt(None) == ""
        assert _summarize_draft_for_prompt("not a dict") == ""

    def test_build_quiz_question_prompt_no_prior_drafts(self):
        """Without prior_drafts the prompt has no rejected-drafts section."""
        from canvigator_llm import _build_quiz_question_prompt
        prompt = _build_quiz_question_prompt("a Big-O question", prior_drafts=None)
        assert "REJECTED" not in prompt
        assert "SUBSTANTIVELY DIFFERENT" not in prompt
        assert "a Big-O question" in prompt

    def test_build_quiz_question_prompt_with_prior_drafts(self):
        """With prior_drafts the prompt instructs the model to diverge and includes draft summaries."""
        from canvigator_llm import _build_quiz_question_prompt
        prior = [{
            "question_type": "multiple_choice_question",
            "question_text": "What is the time complexity of binary search?",
            "answers": [
                {"answer_text": "O(log n)", "answer_weight": 100},
                {"answer_text": "O(n)", "answer_weight": 0},
            ],
        }]
        prompt = _build_quiz_question_prompt("a Big-O question", prior_drafts=prior)
        assert "REJECTED" in prompt
        assert "SUBSTANTIVELY DIFFERENT" in prompt
        assert "What is the time complexity of binary search?" in prompt
        assert "Rejected draft 1" in prompt


# ---------------------------------------------------------------------------
# canvigator_digest tests
# ---------------------------------------------------------------------------


class TestFindCsvsInWindow:
    """Tests for canvigator_utils.find_csvs_in_window."""

    def _write(self, tmp_path, name):
        (tmp_path / name).write_text('x')

    def test_returns_only_files_at_or_after_cutoff(self, tmp_path):
        """Files dated >= since_date are returned; older are filtered out."""
        from canvigator_utils import find_csvs_in_window
        from datetime import date
        self._write(tmp_path, 'foo_20260420.csv')
        self._write(tmp_path, 'foo_20260424.csv')
        self._write(tmp_path, 'foo_20260501.csv')
        result = find_csvs_in_window(tmp_path, 'foo', date(2026, 4, 24))
        names = [p.name for p in result]
        assert names == ['foo_20260424.csv', 'foo_20260501.csv']

    def test_pattern_substring_filter(self, tmp_path):
        """Only files whose name contains the pattern substring are returned."""
        from canvigator_utils import find_csvs_in_window
        from datetime import date
        self._write(tmp_path, 'recordings_20260501.csv')
        self._write(tmp_path, 'gradebook_20260501.csv')
        result = find_csvs_in_window(tmp_path, 'recordings', date(2026, 1, 1))
        assert [p.name for p in result] == ['recordings_20260501.csv']

    def test_exclude_substr_skips_matches(self, tmp_path):
        """Files containing exclude_substr are dropped even if they match the pattern."""
        from canvigator_utils import find_csvs_in_window
        from datetime import date
        self._write(tmp_path, 'foo_20260501.csv')
        self._write(tmp_path, 'foo_dryrun_20260501.csv')
        result = find_csvs_in_window(tmp_path, 'foo', date(2026, 1, 1), exclude_substr='dryrun')
        assert [p.name for p in result] == ['foo_20260501.csv']

    def test_missing_directory_returns_empty(self, tmp_path):
        """A non-existent data_path returns an empty list rather than raising."""
        from canvigator_utils import find_csvs_in_window
        from datetime import date
        result = find_csvs_in_window(tmp_path / 'does_not_exist', 'foo', date(2026, 1, 1))
        assert result == []

    def test_results_sorted_ascending_by_date(self, tmp_path):
        """Output is sorted ascending so callers can reason chronologically."""
        from canvigator_utils import find_csvs_in_window
        from datetime import date
        self._write(tmp_path, 'foo_20260501.csv')
        self._write(tmp_path, 'foo_20260424.csv')
        self._write(tmp_path, 'foo_20260427.csv')
        result = find_csvs_in_window(tmp_path, 'foo', date(2026, 4, 1))
        assert [p.name for p in result] == ['foo_20260424.csv', 'foo_20260427.csv', 'foo_20260501.csv']


class TestFindRecentSubmissionCsvs:
    """Tests for canvigator_quiz._findRecentSubmissionCsvs."""

    SUFFIXES = ('all_submissions', 'all_subs_by_question', 'all_subs_and_events')

    def _write_csv(self, tmp_path, name, age_seconds=0):
        """Write a CSV in ``tmp_path``; backdate its mtime by ``age_seconds`` if positive."""
        import os
        import time
        path = tmp_path / name
        path.write_text('id\n1\n')
        if age_seconds > 0:
            ts = time.time() - age_seconds
            os.utime(path, (ts, ts))

    def _write_all_three(self, tmp_path, prefix='quiz', quiz_id=123, date_str='20260510', age_seconds=0):
        """Write all three submission CSVs for ``prefix{quiz_id}`` with the given mtime offset."""
        for suffix in self.SUFFIXES:
            self._write_csv(tmp_path, f"{prefix}{quiz_id}_{suffix}_{date_str}.csv", age_seconds=age_seconds)

    def test_all_three_fresh_returns_paths(self, tmp_path):
        """When all three CSVs exist with current mtimes, the helper returns a 3-tuple of Paths."""
        from canvigator_quiz import _findRecentSubmissionCsvs
        self._write_all_three(tmp_path)
        result = _findRecentSubmissionCsvs(tmp_path, 'quiz', 123, max_age_minutes=10)
        assert result is not None
        assert len(result) == 3
        for p, suffix in zip(result, self.SUFFIXES):
            assert suffix in p.name

    def test_missing_one_returns_none(self, tmp_path):
        """If any of the three CSVs is absent, the helper returns None."""
        from canvigator_quiz import _findRecentSubmissionCsvs
        self._write_csv(tmp_path, 'quiz123_all_submissions_20260510.csv')
        self._write_csv(tmp_path, 'quiz123_all_subs_by_question_20260510.csv')
        # all_subs_and_events deliberately missing
        assert _findRecentSubmissionCsvs(tmp_path, 'quiz', 123, max_age_minutes=10) is None

    def test_one_stale_returns_none(self, tmp_path):
        """A single file outside the freshness window invalidates the cache."""
        from canvigator_quiz import _findRecentSubmissionCsvs
        self._write_csv(tmp_path, 'quiz123_all_submissions_20260510.csv')
        self._write_csv(tmp_path, 'quiz123_all_subs_by_question_20260510.csv')
        # 15 minutes is past the 10-minute window
        self._write_csv(tmp_path, 'quiz123_all_subs_and_events_20260510.csv', age_seconds=15 * 60)
        assert _findRecentSubmissionCsvs(tmp_path, 'quiz', 123, max_age_minutes=10) is None

    def test_all_stale_returns_none(self, tmp_path):
        """All-stale CSVs return None."""
        from canvigator_quiz import _findRecentSubmissionCsvs
        self._write_all_three(tmp_path, age_seconds=20 * 60)
        assert _findRecentSubmissionCsvs(tmp_path, 'quiz', 123, max_age_minutes=10) is None

    def test_respects_quiz_prefix(self, tmp_path):
        """A non-default quiz_prefix is honored when looking up files."""
        from canvigator_quiz import _findRecentSubmissionCsvs
        self._write_all_three(tmp_path, prefix='midterm')
        # Default prefix should miss
        assert _findRecentSubmissionCsvs(tmp_path, 'quiz', 123, max_age_minutes=10) is None
        # Matching prefix should hit
        result = _findRecentSubmissionCsvs(tmp_path, 'midterm', 123, max_age_minutes=10)
        assert result is not None

    def test_picks_latest_dated_per_pattern(self, tmp_path):
        """When multiple dated copies exist, the helper inherits ``find_latest_csv``'s newest-wins semantics."""
        from canvigator_quiz import _findRecentSubmissionCsvs
        # Older copies are stale; newer copies are fresh — newest dated should win and pass freshness.
        self._write_all_three(tmp_path, date_str='20260401', age_seconds=60 * 60)
        self._write_all_three(tmp_path, date_str='20260510')
        result = _findRecentSubmissionCsvs(tmp_path, 'quiz', 123, max_age_minutes=10)
        assert result is not None
        for p in result:
            assert '20260510' in p.name


class TestLoadQuizMisses:
    """Tests for canvigator_digest._loadQuizMisses."""

    def _write_subs(self, tmp_path, prefix, date_str, rows):
        df = pd.DataFrame(rows)
        df.to_csv(tmp_path / f"{prefix}all_subs_by_question_{date_str}.csv", index=False)

    def _write_tags(self, tmp_path, prefix, date_str, rows):
        df = pd.DataFrame(rows)
        df.to_csv(tmp_path / f"{prefix}questions_w_tags_{date_str}.csv", index=False)

    def test_per_tag_miss_count_basic(self, tmp_path):
        """A miss row credits each of its question's keywords once."""
        from canvigator_digest import _loadQuizMisses
        from datetime import date
        self._write_subs(tmp_path, 'quiz1_111_', '20260501', [
            {'id': 7, 'question_id': 1, 'points': 0, 'points_possible': 1},
            {'id': 7, 'question_id': 2, 'points': 1, 'points_possible': 1},
            {'id': 8, 'question_id': 1, 'points': 0, 'points_possible': 1},
        ])
        self._write_tags(tmp_path, 'quiz1_111_', '20260501', [
            {'question_id': 1, 'keywords': 'recursion, base case'},
            {'question_id': 2, 'keywords': 'sorting'},
        ])
        result = _loadQuizMisses(tmp_path, date(2026, 4, 1))
        assert len(result) == 1
        entry = result[0]
        assert entry['quiz_id'] == '111'
        assert entry['quiz_name'] == 'quiz1'
        assert entry['n_missed_per_tag'] == {'recursion': 2, 'base case': 2}

    def test_partial_credit_counts_as_miss(self, tmp_path):
        """`points < points_possible` is the miss rule — partial credit counts."""
        from canvigator_digest import _loadQuizMisses
        from datetime import date
        self._write_subs(tmp_path, 'quiz1_111_', '20260501', [
            {'id': 7, 'question_id': 1, 'points': 0.5, 'points_possible': 1},
        ])
        self._write_tags(tmp_path, 'quiz1_111_', '20260501', [
            {'question_id': 1, 'keywords': 'recursion'},
        ])
        result = _loadQuizMisses(tmp_path, date(2026, 4, 1))
        assert result[0]['n_missed_per_tag']['recursion'] == 1

    def test_quiz_without_tags_csv_is_skipped(self, tmp_path):
        """A quiz with subs in window but no questions_w_tags CSV is skipped with a warning."""
        from canvigator_digest import _loadQuizMisses
        from datetime import date
        self._write_subs(tmp_path, 'quiz1_111_', '20260501', [
            {'id': 7, 'question_id': 1, 'points': 0, 'points_possible': 1},
        ])
        result = _loadQuizMisses(tmp_path, date(2026, 4, 1))
        assert result == []

    def test_subs_outside_window_excluded(self, tmp_path):
        """Subs files dated before since_date are not loaded."""
        from canvigator_digest import _loadQuizMisses
        from datetime import date
        self._write_subs(tmp_path, 'quiz1_111_', '20260301', [
            {'id': 7, 'question_id': 1, 'points': 0, 'points_possible': 1},
        ])
        self._write_tags(tmp_path, 'quiz1_111_', '20260301', [
            {'question_id': 1, 'keywords': 'recursion'},
        ])
        result = _loadQuizMisses(tmp_path, date(2026, 4, 1))
        assert result == []


class TestLoadFollowupAssessments:
    """Tests for canvigator_digest._loadFollowupAssessments."""

    def _write_assessments(self, tmp_path, prefix, rows):
        df = pd.DataFrame(rows)
        df.to_csv(tmp_path / f"{prefix}followup_assessments.csv", index=False)

    def test_filters_to_window_and_struggling_rows(self, tmp_path):
        """Only fail or borderline rows whose assessed_at >= since_date are kept."""
        from canvigator_digest import _loadFollowupAssessments
        from datetime import date
        self._write_assessments(tmp_path, 'quiz1_111_', [
            {'student_id': 1, 'question_id': 5, 'question_mode': 'explain',
             'result': 'fail', 'confidence': 'high',
             'transcript': 'I missed it', 'criteria_evaluations': '',
             'feedback': 'wrong on X', 'assessed_at': '2026-05-01T12:00:00+00:00'},
            {'student_id': 2, 'question_id': 5, 'question_mode': 'explain',
             'result': 'pass', 'confidence': 'high',
             'transcript': 'good answer', 'criteria_evaluations': '',
             'feedback': 'great', 'assessed_at': '2026-05-01T12:00:00+00:00'},
            {'student_id': 3, 'question_id': 5, 'question_mode': 'explain',
             'result': 'pass', 'confidence': 'borderline',
             'transcript': 'shaky', 'criteria_evaluations': '',
             'feedback': 'almost', 'assessed_at': '2026-05-01T12:00:00+00:00'},
            {'student_id': 4, 'question_id': 5, 'question_mode': 'explain',
             'result': 'fail', 'confidence': 'high',
             'transcript': 'old miss', 'criteria_evaluations': '',
             'feedback': 'wrong', 'assessed_at': '2026-03-01T12:00:00+00:00'},
        ])
        result = _loadFollowupAssessments(tmp_path, date(2026, 4, 1))
        assert len(result) == 1
        entry = result[0]
        assert entry['quiz_id'] == '111'
        assert entry['quiz_name'] == 'quiz1'
        # Pass+high is dropped; fail+high and pass+borderline are kept.
        kept_ids = {row['student_id'] for row in entry['rows_by_question'][5]}
        assert kept_ids == {1, 3}

    def test_drops_nat_rows_and_records_count(self, tmp_path):
        """Rows whose assessed_at is unparseable are dropped and counted via n_dropped_nat."""
        from canvigator_digest import _loadFollowupAssessments
        from datetime import date
        self._write_assessments(tmp_path, 'quiz1_111_', [
            {'student_id': 1, 'question_id': 5, 'question_mode': 'explain',
             'result': 'fail', 'confidence': 'high', 'transcript': '',
             'criteria_evaluations': '', 'feedback': '', 'assessed_at': 'not-a-date'},
            {'student_id': 2, 'question_id': 5, 'question_mode': 'explain',
             'result': 'fail', 'confidence': 'high', 'transcript': '',
             'criteria_evaluations': '', 'feedback': '', 'assessed_at': '2026-05-01T12:00:00+00:00'},
        ])
        result = _loadFollowupAssessments(tmp_path, date(2026, 4, 1))
        assert len(result) == 1
        assert result[0]['n_dropped_nat'] == 1


class TestBuildFollowupThemePrompt:
    """Tests for canvigator_digest._buildFollowupThemePrompt."""

    def test_explain_mode_includes_transcript(self):
        """Explain-mode prompts include the transcript and the grader feedback."""
        from canvigator_digest import _buildFollowupThemePrompt
        rows = [
            {'result': 'fail', 'confidence': 'high',
             'transcript': 'I confused base case with recursive case',
             'feedback': 'missed key idea', 'criteria_evaluations': ''},
        ]
        prompt = _buildFollowupThemePrompt('quiz1', 5, rows, 'explain')
        assert 'Mode: explain' in prompt
        assert 'I confused base case' in prompt
        assert 'missed key idea' in prompt

    def test_draw_mode_omits_transcript_includes_feedback(self):
        """Draw-mode prompts skip transcript (always empty for draw) but keep feedback."""
        from canvigator_digest import _buildFollowupThemePrompt
        rows = [
            {'result': 'fail', 'confidence': 'high',
             'transcript': '', 'feedback': 'BST drawn without root',
             'criteria_evaluations': ''},
        ]
        prompt = _buildFollowupThemePrompt('quiz1', 5, rows, 'draw')
        assert 'Mode: draw' in prompt
        assert 'BST drawn without root' in prompt

    def test_caps_rows_at_max(self):
        """Row count is capped at _MAX_FOLLOWUP_ROWS_PER_PROMPT to bound context size."""
        from canvigator_digest import _buildFollowupThemePrompt, _MAX_FOLLOWUP_ROWS_PER_PROMPT
        rows = [
            {'result': 'fail', 'confidence': 'high',
             'transcript': f'transcript {i}', 'feedback': '', 'criteria_evaluations': ''}
            for i in range(50)
        ]
        prompt = _buildFollowupThemePrompt('quiz1', 5, rows, 'explain')
        assert f"Number of struggling responses: {_MAX_FOLLOWUP_ROWS_PER_PROMPT}" in prompt
        # Student 13+ should not appear (we keep only the first 12).
        assert "Student 13" not in prompt

    def test_criteria_evaluations_rendered_as_bullets(self):
        """JSON criteria_evaluations are summarized as compact bullets in the prompt."""
        from canvigator_digest import _buildFollowupThemePrompt
        import json as _json
        crit_blob = _json.dumps({
            'pass_criteria_evaluations': [
                {'criterion': 'mentions base case', 'status': 'missing'},
                {'criterion': 'explains stack frames', 'status': 'partial'},
            ],
            'fatal_errors_evaluations': [
                {'error': 'asserts recursion is just a loop', 'status': 'present'},
            ],
        })
        rows = [{'result': 'fail', 'confidence': 'high', 'transcript': '',
                 'feedback': '', 'criteria_evaluations': crit_blob}]
        prompt = _buildFollowupThemePrompt('quiz1', 5, rows, 'explain')
        assert 'mentions base case' in prompt
        assert 'asserts recursion is just a loop' in prompt
        assert '[FATAL]' in prompt


class TestSummarizeFollowupThemesNanMode:
    """_summarizeFollowupThemes must tolerate NaN/empty question_mode without crashing."""

    def test_nan_mode_falls_back_to_explain(self, monkeypatch):
        """A row with NaN question_mode must not crash on `.lower()` — fall back to 'explain'."""
        import canvigator_digest as cd
        import math

        captured_modes = []

        def _fake_chat(client, **kwargs):
            user_msg = kwargs['messages'][-1]['content']
            for line in user_msg.splitlines():
                if line.startswith('Mode: '):
                    captured_modes.append(line.split('Mode: ', 1)[1])
            return {'message': {'content': '- theme bullet'}}

        monkeypatch.setattr(cd, '_chat_with_retry', _fake_chat)

        quiz_blocks = [{
            'quiz_id': '5', 'quiz_name': 'quiz1',
            'rows_by_question': {7: [{
                'result': 'fail', 'confidence': 'high',
                'transcript': 't', 'feedback': 'f',
                'criteria_evaluations': '',
                'question_mode': math.nan,
            }]},
            'n_dropped_nat': 0,
        }]
        out = cd._summarizeFollowupThemes(quiz_blocks, client=None, model='m')
        assert captured_modes == ['explain']
        assert ('5', 7) in out  # produced an entry, didn't crash

    def test_empty_string_mode_falls_back_to_explain(self, monkeypatch):
        """An empty-string question_mode also falls back to 'explain' (no `.lower()` on ''→'')."""
        import canvigator_digest as cd

        captured_modes = []

        def _fake_chat(client, **kwargs):
            user_msg = kwargs['messages'][-1]['content']
            for line in user_msg.splitlines():
                if line.startswith('Mode: '):
                    captured_modes.append(line.split('Mode: ', 1)[1])
            return {'message': {'content': ''}}

        monkeypatch.setattr(cd, '_chat_with_retry', _fake_chat)

        quiz_blocks = [{
            'quiz_id': '5', 'quiz_name': 'quiz1',
            'rows_by_question': {7: [{
                'result': 'fail', 'confidence': 'high',
                'transcript': 't', 'feedback': 'f',
                'criteria_evaluations': '',
                'question_mode': '',
            }]},
            'n_dropped_nat': 0,
        }]
        cd._summarizeFollowupThemes(quiz_blocks, client=None, model='m')
        assert captured_modes == ['explain']

    def test_real_mode_is_preserved(self, monkeypatch):
        """A real 'draw' value passes through (lowercased) and isn't overridden by the fallback."""
        import canvigator_digest as cd

        captured_modes = []

        def _fake_chat(client, **kwargs):
            user_msg = kwargs['messages'][-1]['content']
            for line in user_msg.splitlines():
                if line.startswith('Mode: '):
                    captured_modes.append(line.split('Mode: ', 1)[1])
            return {'message': {'content': ''}}

        monkeypatch.setattr(cd, '_chat_with_retry', _fake_chat)

        quiz_blocks = [{
            'quiz_id': '5', 'quiz_name': 'quiz1',
            'rows_by_question': {7: [{
                'result': 'fail', 'confidence': 'high',
                'transcript': '', 'feedback': 'f',
                'criteria_evaluations': '',
                'question_mode': 'DRAW',
            }]},
            'n_dropped_nat': 0,
        }]
        cd._summarizeFollowupThemes(quiz_blocks, client=None, model='m')
        assert captured_modes == ['draw']


class TestBuildDigestPriorities:
    """Tests for canvigator_digest._buildDigestPriorities."""

    def test_ranks_by_descending_miss_count(self):
        """Higher miss counts come first; tied tags break alphabetically."""
        from canvigator_digest import _buildDigestPriorities
        quiz_misses = [{
            'quiz_id': '111', 'quiz_name': 'quiz1', 'total_attempts': 10,
            'n_missed_per_tag': {'recursion': 5, 'sorting': 2, 'arrays': 5},
        }]
        result = _buildDigestPriorities(quiz_misses, {}, [], top_n=10)
        tags = [p['tag'] for p in result]
        assert tags[:3] == ['arrays', 'recursion', 'sorting']

    def test_three_sources_attributed(self):
        """A tag that appears via quiz misses + recordings credits both sources."""
        from canvigator_digest import _buildDigestPriorities
        quiz_misses = [{
            'quiz_id': '111', 'quiz_name': 'quiz1', 'total_attempts': 10,
            'n_missed_per_tag': {'recursion': 3},
        }]
        recording_results = [{
            'assignment_id': '999',
            'transcripts_with_names': [],
            'tags': ['recursion'],
            'tag_to_indices': {'recursion': [1, 2]},
            'themes_md': '',
        }]
        result = _buildDigestPriorities(quiz_misses, {}, recording_results, top_n=10)
        recursion_entry = next(p for p in result if p['tag'] == 'recursion')
        assert set(recursion_entry['sources']) == {'quiz', 'recording'}
        # 3 quiz misses + 2 recording mentions = 5
        assert recursion_entry['miss_count'] == 5

    def test_followup_themes_become_synthetic_tags(self):
        """Follow-up themes get a synthetic tag attribution since they aren't tag-keyed."""
        from canvigator_digest import _buildDigestPriorities
        followup_themes = {('111', 5): '- **Base case confusion**: students forget terminator'}
        result = _buildDigestPriorities([], followup_themes, [], top_n=10)
        assert len(result) == 1
        entry = result[0]
        assert 'quiz 111' in entry['tag']
        assert entry['sources'] == ['followup']
        assert entry['evidence_snippets'] == ['- **Base case confusion**: students forget terminator']

    def test_top_n_caps_results(self):
        """top_n trims the priorities list to that many entries."""
        from canvigator_digest import _buildDigestPriorities
        quiz_misses = [{
            'quiz_id': '111', 'quiz_name': 'quiz1', 'total_attempts': 10,
            'n_missed_per_tag': {f't{i}': i for i in range(20)},
        }]
        result = _buildDigestPriorities(quiz_misses, {}, [], top_n=3)
        assert len(result) == 3


class TestBuildDiscussionPromptCloud:
    """Privacy guardrail: cloud prompt must not leak transcripts or theme content."""

    def test_cloud_prompt_excludes_evidence_snippets(self):
        """The redacted prompt embeds tag names + counts but no snippet text."""
        from canvigator_digest import _buildDiscussionPromptCloud
        priorities = [{
            'tag': 'recursion',
            'miss_count': 7,
            'sources': ['quiz', 'followup'],
            'evidence_snippets': [
                'STUDENT_TRANSCRIPT: I confused base case with recursive call',
                'CRITERIA: missing(mentions base case)',
            ],
        }]
        prompt = _buildDiscussionPromptCloud(priorities)
        assert 'recursion' in prompt
        assert '7' in prompt
        # Privacy: no snippet text leaks through the redacted prompt.
        assert 'STUDENT_TRANSCRIPT' not in prompt
        assert 'CRITERIA' not in prompt
        assert 'base case' not in prompt

    def test_cloud_prompt_includes_theme_count_only(self):
        """The cloud prompt mentions how many evidence snippets exist, not their content."""
        from canvigator_digest import _buildDiscussionPromptCloud
        priorities = [{
            'tag': 'sorting',
            'miss_count': 4,
            'sources': ['quiz'],
            'evidence_snippets': ['snip A', 'snip B'],
        }]
        prompt = _buildDiscussionPromptCloud(priorities)
        assert '2 related theme cluster(s)' in prompt
        assert 'snip A' not in prompt
        assert 'snip B' not in prompt

    def test_local_prompt_includes_evidence(self):
        """By contrast, the local prompt does include the evidence snippets verbatim."""
        from canvigator_digest import _buildDiscussionPromptLocal
        priorities = [{
            'tag': 'recursion',
            'miss_count': 7,
            'sources': ['quiz'],
            'evidence_snippets': ['STUDENT_TRANSCRIPT: I confused base case'],
        }]
        prompt = _buildDiscussionPromptLocal(priorities)
        assert 'STUDENT_TRANSCRIPT' in prompt
        assert 'base case' in prompt


class TestSuggestDiscussionQuestions:
    """Tests for canvigator_digest._suggestDiscussionQuestions."""

    def test_empty_priorities_skips_llm_call(self):
        """An empty priorities list returns the no-gaps string and never builds a client."""
        from canvigator_digest import _suggestDiscussionQuestions
        with patch('canvigator_digest._make_client') as mk:
            result = _suggestDiscussionQuestions([], cloud_questions=False)
        mk.assert_not_called()
        assert 'no significant gaps' in result

    def test_local_path_uses_local_client(self):
        """cloud_questions=False routes through _make_client(cloud=False)."""
        from canvigator_digest import _suggestDiscussionQuestions
        priorities = [{'tag': 'recursion', 'miss_count': 3, 'sources': ['quiz'], 'evidence_snippets': []}]
        fake_client = MagicMock()
        with patch('canvigator_digest._make_client', return_value=fake_client) as mk, \
             patch('canvigator_digest._chat_with_retry',
                   return_value={'message': {'content': '- discuss recursion'}}):
            result = _suggestDiscussionQuestions(priorities, cloud_questions=False)
        mk.assert_called_once_with(cloud=False)
        assert '- discuss recursion' in result

    def test_cloud_path_uses_cloud_client(self):
        """cloud_questions=True routes through _make_client(cloud=True)."""
        from canvigator_digest import _suggestDiscussionQuestions
        priorities = [{'tag': 'recursion', 'miss_count': 3, 'sources': ['quiz'], 'evidence_snippets': ['secret']}]
        fake_client = MagicMock()
        captured = {}

        def _capture(client, **kwargs):
            captured['messages'] = kwargs.get('messages')
            return {'message': {'content': '- discuss recursion'}}

        with patch('canvigator_digest._make_client', return_value=fake_client) as mk, \
             patch('canvigator_digest._chat_with_retry', side_effect=_capture):
            _suggestDiscussionQuestions(priorities, cloud_questions=True)
        mk.assert_called_once_with(cloud=True)
        # Privacy guardrail: the secret evidence snippet must not appear in the user message.
        user_msg = captured['messages'][1]['content']
        assert 'secret' not in user_msg


class TestRenderDigest:
    """Tests for canvigator_digest._renderDigest."""

    def test_five_sections_present_in_order(self):
        """The rendered Markdown contains all five sections in the documented order."""
        from canvigator_digest import _renderDigest
        from datetime import date
        out = _renderDigest(
            course_label='CSI-3300',
            since_date=date(2026, 4, 24),
            today=date(2026, 5, 1),
            quiz_misses=[],
            followup_themes={},
            followup_blocks=[],
            recording_results=[],
            discussion_md='- example question',
            days=7,
        )
        # All four data-source sections plus the discussion section are present.
        for header in ['## Quiz performance', '## Follow-up reply themes',
                       '## Media-recording themes', '## Suggested in-class discussion questions']:
            assert header in out
        # And they appear in order.
        idx_quiz = out.index('## Quiz performance')
        idx_followup = out.index('## Follow-up reply themes')
        idx_recording = out.index('## Media-recording themes')
        idx_discussion = out.index('## Suggested in-class discussion questions')
        assert idx_quiz < idx_followup < idx_recording < idx_discussion

    def test_header_surfaces_window_dates(self):
        """The header line includes the window range and day count."""
        from canvigator_digest import _renderDigest
        from datetime import date
        out = _renderDigest(
            course_label='CSI-3300',
            since_date=date(2026, 4, 24),
            today=date(2026, 5, 1),
            quiz_misses=[],
            followup_themes={},
            followup_blocks=[],
            recording_results=[],
            discussion_md='',
            days=7,
        )
        assert '2026-04-24' in out
        assert '2026-05-01' in out
        assert '7 day' in out

    def test_quiz_performance_table_renders_with_data(self):
        """When quiz misses exist, the section renders a Markdown table sorted by descending miss count."""
        from canvigator_digest import _renderDigest
        from datetime import date
        from collections import Counter
        quiz_misses = [{
            'quiz_id': '111', 'quiz_name': 'quiz1', 'total_attempts': 10,
            'n_missed_per_tag': Counter({'recursion': 5, 'sorting': 1}),
        }]
        out = _renderDigest(
            'CSI-3300', date(2026, 4, 24), date(2026, 5, 1),
            quiz_misses, {}, [], [], 'discussion', 7,
        )
        assert '| Tag | Total misses | Contributing quizzes |' in out
        # recursion (5) listed before sorting (1)
        idx_r = out.index('| recursion |')
        idx_s = out.index('| sorting |')
        assert idx_r < idx_s


class TestPrepClassDigestEmptyWindow:
    """Tests for the orchestrator's empty-window guardrail."""

    def test_empty_window_writes_no_file(self, tmp_path, capsys):
        """With no CSVs in the data directory, the orchestrator returns None and writes nothing."""
        from canvigator_digest import prepClassDigest
        course = SimpleNamespace(
            config=SimpleNamespace(data_path=tmp_path),
            canvas_course=SimpleNamespace(course_code='CSI-3300', name='Test'),
        )
        result = prepClassDigest(course, days=7, cloud_questions=False)
        assert result is None
        # No output file created.
        assert list(tmp_path.glob('class_digest_*.md')) == []
        # User-facing message confirms the no-op.
        captured = capsys.readouterr()
        assert 'nothing to digest' in captured.out


# ---------------------------------------------------------------------------
# canvigator_help tests (per-task --help)
# ---------------------------------------------------------------------------

class TestPerTaskHelp:
    """Integrity + rendering + CLI-dispatch tests for the per-task help system."""

    def _all_task_names(self):
        """Pull the list of tasks from canvigator.py without executing it."""
        # canvigator.py is a top-level script; importing it would attempt to
        # parse sys.argv. We instead read task_groups via runpy in a guarded
        # mode that stops before the parse loop.
        import ast
        src = Path(__file__).parent.joinpath('canvigator.py').read_text()
        tree = ast.parse(src)
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == 'task_groups':
                        # task_groups = [(header, [(name, desc), ...]), ...]
                        for group_tuple in node.value.elts:
                            items_list = group_tuple.elts[1]
                            for entry in items_list.elts:
                                names.append(entry.elts[0].value)
        return names

    def test_every_task_has_help_entry(self):
        """Every task name in canvigator.py has a TASK_HELP entry."""
        from canvigator_help import TASK_HELP
        task_names = self._all_task_names()
        assert task_names, "expected to find tasks in canvigator.py"
        missing = sorted(set(task_names) - set(TASK_HELP))
        assert not missing, f"missing TASK_HELP entries: {missing}"
        extra = sorted(set(TASK_HELP) - set(task_names))
        assert not extra, f"TASK_HELP has stale entries: {extra}"

    def test_required_fields_non_empty(self):
        """Every entry has non-empty description, inputs, outputs, examples."""
        from canvigator_help import TASK_HELP
        for name, entry in TASK_HELP.items():
            assert entry.get('description', '').strip(), f"{name}: empty description"
            assert entry.get('inputs'), f"{name}: empty inputs"
            assert entry.get('outputs'), f"{name}: empty outputs"
            assert entry.get('examples'), f"{name}: empty examples"
            # These keys must exist (may be empty lists) so the renderer can
            # iterate without KeyError.
            for key in ('prerequisites', 'flags', 'run_before', 'run_after'):
                assert key in entry, f"{name}: missing key '{key}'"
                assert isinstance(entry[key], list), f"{name}: '{key}' must be a list"

    def test_flag_references_resolve(self):
        """Every flag listed in any entry is defined in FLAG_DESCRIPTIONS."""
        from canvigator_help import TASK_HELP, FLAG_DESCRIPTIONS
        for name, entry in TASK_HELP.items():
            for flag in entry.get('flags', []):
                assert flag in FLAG_DESCRIPTIONS, (
                    f"{name}: references unknown flag '{flag}'"
                )

    def test_run_before_after_targets_exist(self):
        """run_before / run_after entries are themselves valid task names."""
        from canvigator_help import TASK_HELP
        all_tasks = set(TASK_HELP)
        for name, entry in TASK_HELP.items():
            for ref in entry.get('run_before', []) + entry.get('run_after', []):
                assert ref in all_tasks, (
                    f"{name}: run_before/run_after references unknown task '{ref}'"
                )

    def test_print_task_help_render(self, capsys):
        """The rendered output contains the description, prereq, flags, and example."""
        from canvigator_help import print_task_help
        print_task_help('send-quiz-reminder')
        out = capsys.readouterr().out
        assert 'send-quiz-reminder' in out
        assert 'Send Canvas reminder messages' in out
        assert 'Prerequisites:' in out
        assert 'get-quiz-questions' in out  # cited as a prerequisite
        assert '--all' in out
        assert '--dry-run' in out
        assert 'Examples:' in out
        assert 'python canvigator.py' in out
        assert 'Workflow:' in out
        assert 'Run before this:' in out
        # Universal --crn flag should be auto-appended to the Flags section.
        assert '--crn' in out

    def test_print_task_help_unknown_task(self, capsys):
        """Unknown task names render a friendly message instead of crashing."""
        from canvigator_help import print_task_help
        print_task_help('not-a-real-task')
        out = capsys.readouterr().out
        assert 'not-a-real-task' in out

    def _run_cli(self, *args):
        """Invoke canvigator.py as a subprocess; return (rc, stdout, stderr).

        Sets CANVAS_URL/CANVAS_TOKEN to empty so the subprocess can prove the
        --help path exits before constructing the Canvas client.
        """
        env = {'PATH': '/usr/bin:/bin', 'PYTHONPATH': ''}
        # Inherit some basics so Python can find its stdlib in the test runner.
        import os
        for k in ('PATH', 'HOME', 'PYTHONPATH', 'PYTHONHOME'):
            if k in os.environ:
                env[k] = os.environ[k]
        # Explicitly NOT setting CANVAS_URL / CANVAS_TOKEN — the help path
        # must short-circuit before the env-var check.
        env['CANVAS_URL'] = ''
        env['CANVAS_TOKEN'] = ''
        import sys
        cwd = Path(__file__).parent
        result = subprocess.run(
            [sys.executable, 'canvigator.py', *args],
            capture_output=True, text=True, cwd=cwd, env=env, timeout=15,
        )
        return result.returncode, result.stdout, result.stderr

    def test_cli_dispatch_global_help(self):
        """`canvigator.py --help` exits 0 and prints the task list."""
        rc, stdout, stderr = self._run_cli('--help')
        assert rc == 0, f"stderr={stderr!r}"
        assert 'Usage: canvigator.py' in stdout
        # The new footer line should be present.
        assert "<task> --help" in stdout
        # A representative task name should appear.
        assert 'send-quiz-reminder' in stdout

    def test_global_help_lists_follow_up_delivery_methods_as_sibling_groups(self):
        """The shared follow-up tasks come first, then message and assignment delivery as equal groups."""
        _, stdout, _ = self._run_cli('--help')
        shared = stdout.index('Quiz Follow-up Questions: first steps (shared by both delivery methods)')
        message = stdout.index('Quiz Follow-up Questions: deliver as a Canvas message')
        assignment = stdout.index('Quiz Follow-up Questions: deliver as a Canvas assignment')
        assert shared < stdout.index('  generate-follow-up-questions') < message
        assert message < stdout.index('  send-follow-up-question') < assignment
        assert assignment < stdout.index('  create-follow-up-assignment')

    def test_cli_dispatch_task_help(self):
        """`canvigator.py <task> --help` exits 0 and prints task-specific help."""
        rc, stdout, stderr = self._run_cli('create-pairs', '--help')
        assert rc == 0, f"stderr={stderr!r}"
        assert 'create-pairs' in stdout
        assert 'Prerequisites:' in stdout
        assert 'present_*.csv' in stdout

    def test_cli_dispatch_task_help_short_form(self):
        """`canvigator.py <task> -h` works the same as --help."""
        rc, stdout, stderr = self._run_cli('send-quiz-reminder', '-h')
        assert rc == 0, f"stderr={stderr!r}"
        assert 'send-quiz-reminder' in stdout
        assert 'Workflow:' in stdout

    def test_cli_invalid_task_with_help(self):
        """`canvigator.py bogus --help` still rejects the unknown task."""
        rc, stdout, _ = self._run_cli('bogus-task', '--help')
        assert rc == 1
        assert 'Invalid task' in stdout


# ---------------------------------------------------------------------------
# --send-all flag tests
# ---------------------------------------------------------------------------

class TestHasRecentDryRunManifest:
    """Tests for the 10-minute mtime gate that anchors --send-all."""

    def test_missing_file_returns_false(self, tmp_path):
        """No matching manifest in data_path → False."""
        from canvigator_quiz import _hasRecentDryRunManifest
        assert _hasRecentDryRunManifest(tmp_path, 'quiz1_5_reminder_sent') is False

    def test_recent_file_returns_true(self, tmp_path):
        """Fresh manifest mtime (just touched) → True."""
        from canvigator_quiz import _hasRecentDryRunManifest
        (tmp_path / 'quiz1_5_reminder_sent_dryrun_20260514.csv').write_text('a\n')
        assert _hasRecentDryRunManifest(tmp_path, 'quiz1_5_reminder_sent') is True

    def test_stale_file_returns_false(self, tmp_path):
        """Manifest mtime older than max_age_minutes → False."""
        import os
        import time
        from canvigator_quiz import _hasRecentDryRunManifest
        f = tmp_path / 'quiz1_5_reminder_sent_dryrun_20260514.csv'
        f.write_text('a\n')
        stale = time.time() - 11 * 60
        os.utime(f, (stale, stale))
        assert _hasRecentDryRunManifest(tmp_path, 'quiz1_5_reminder_sent') is False

    def test_pattern_isolates_dryrun_only(self, tmp_path):
        """A non-dryrun manifest with the same prefix does NOT satisfy the check."""
        from canvigator_quiz import _hasRecentDryRunManifest
        (tmp_path / 'quiz1_5_reminder_sent_20260514.csv').write_text('a\n')
        assert _hasRecentDryRunManifest(tmp_path, 'quiz1_5_reminder_sent') is False


class TestInteractiveSendWithSendAll:
    """Module-level _interactiveSend should bypass input() when send_all=True."""

    def test_send_all_skips_input(self, monkeypatch):
        """input() must not be called when send_all=True; canvas.create_conversation fires per message."""
        from canvigator_quiz import _interactiveSend

        def _raise_input(prompt):  # noqa: ARG001
            raise AssertionError("input() should not be called when send_all=True")
        monkeypatch.setattr('builtins.input', _raise_input)

        fake_convo = SimpleNamespace(id=999)
        canvas = MagicMock()
        canvas.create_conversation.return_value = [fake_convo]

        messages = [(1, 'Alice', 'msg1', 'reason1'), (2, 'Bob', 'msg2', 'reason2')]
        sent = _interactiveSend(canvas, messages, 'subj', 'hdr', send_all=True)
        assert len(sent) == 2
        assert canvas.create_conversation.call_count == 2

    def test_default_still_prompts(self, monkeypatch):
        """Without send_all, input() drives the loop and 'y' sends, anything else skips."""
        from canvigator_quiz import _interactiveSend

        responses = iter(['y', ''])
        monkeypatch.setattr('builtins.input', lambda prompt: next(responses))

        fake_convo = SimpleNamespace(id=42)
        canvas = MagicMock()
        canvas.create_conversation.return_value = [fake_convo]

        messages = [(1, 'Alice', 'msg1', 'r'), (2, 'Bob', 'msg2', 'r')]
        sent = _interactiveSend(canvas, messages, 'subj', 'hdr')
        assert len(sent) == 1
        assert sent[0][1] == 'Alice'


class TestSendOneAssessmentWithSendAll:
    """_sendOneAssessment should bypass input() and post when send_all=True."""

    def test_send_all_skips_input(self, monkeypatch):
        """With send_all=True, the per-row [y/N] is bypassed and add_message is called."""
        from canvigator_quiz import CanvigatorQuiz

        def _raise_input(prompt):  # noqa: ARG001
            raise AssertionError("input() should not be called when send_all=True")
        monkeypatch.setattr('builtins.input', _raise_input)

        convo = MagicMock()
        canvas = MagicMock()
        canvas.get_conversation.return_value = convo

        df = pd.DataFrame([{
            'student_id': 1, 'student_name': 'Alice', 'question_id': 99,
            'feedback': 'Nice work', 'result': 'pass',
            'sent_assessment': 0, 'sent_at': '',
        }])
        row = df.iloc[0]

        quiz = CanvigatorQuiz.__new__(CanvigatorQuiz)
        quiz.canvas = canvas

        ok = CanvigatorQuiz._sendOneAssessment(quiz, df, 0, 555, row, dry_run=False, send_all=True)
        assert ok is True
        convo.add_message.assert_called_once()
        assert df.at[0, 'sent_assessment'] == 1


class TestSendAllFlagConflict:
    """The CLI must reject --dry-run + --send-all together."""

    def _run_cli(self, *args):
        """Invoke canvigator.py as a subprocess; return (rc, stdout, stderr)."""
        import os
        import sys
        env = {}
        for k in ('PATH', 'HOME', 'PYTHONPATH', 'PYTHONHOME'):
            if k in os.environ:
                env[k] = os.environ[k]
        env['CANVAS_URL'] = ''
        env['CANVAS_TOKEN'] = ''
        cwd = Path(__file__).parent
        result = subprocess.run(
            [sys.executable, 'canvigator.py', *args],
            capture_output=True, text=True, cwd=cwd, env=env, timeout=15,
        )
        return result.returncode, result.stdout, result.stderr

    def test_dry_run_and_send_all_rejected(self):
        """`--dry-run --send-all` must exit non-zero and explain why."""
        rc, stdout, _ = self._run_cli('--dry-run', '--send-all', 'send-follow-up-assessments')
        assert rc != 0
        assert 'mutually exclusive' in stdout

    def test_short_forms_also_rejected(self):
        """`-d -s` (short forms) must also be rejected."""
        rc, stdout, _ = self._run_cli('-d', '-s', 'send-follow-up-assessments')
        assert rc != 0
        assert 'mutually exclusive' in stdout


class TestFirstNameForFilename:
    """`_firstNameForFilename` produces a filename-safe first-name token."""

    def test_takes_first_token_of_multi_word_name(self):
        """A full name is split on whitespace; only the first token is returned."""
        from canvigator_quiz import _firstNameForFilename
        assert _firstNameForFilename("Jane Doe Smith") == "Jane"

    def test_single_word_name_passes_through(self):
        """A single-token name is returned as-is (no trailing chars)."""
        from canvigator_quiz import _firstNameForFilename
        assert _firstNameForFilename("Madonna") == "Madonna"

    def test_empty_or_whitespace_falls_back_to_student(self):
        """Missing/empty/whitespace-only names fall back to 'student' so filenames stay valid."""
        from canvigator_quiz import _firstNameForFilename
        for raw in ("", "   ", None, float('nan')):
            assert _firstNameForFilename(raw) == "student"

    def test_path_separators_are_sanitized(self):
        """Any forward/back slashes are replaced so the token never escapes the replies dir."""
        from canvigator_quiz import _firstNameForFilename
        assert _firstNameForFilename("Jane/Doe Smith") == "Jane_Doe"
        assert _firstNameForFilename(r"Jane\Doe Smith") == "Jane_Doe"


class TestResizeImageInPlace:
    """`_resizeImageInPlace` caps the long edge so draw-mode passes don't feed multi-MB images to gemma."""

    @staticmethod
    def _make_image(path, size, fmt='PNG', color='red'):
        """Write a solid-color image of ``size`` at ``path`` in ``fmt``."""
        from PIL import Image
        Image.new('RGB', size, color=color).save(str(path), format=fmt)

    def test_shrinks_image_larger_than_max_edge(self, tmp_path):
        """A 3000×2000 image is shrunk so the long edge is at most 1024 px; aspect ratio is preserved."""
        from PIL import Image
        from canvigator_quiz import _resizeImageInPlace
        img_path = tmp_path / "big.jpg"
        self._make_image(img_path, (3000, 2000), fmt='JPEG')
        assert _resizeImageInPlace(img_path, max_edge=1024) is True
        with Image.open(str(img_path)) as out:
            assert max(out.size) == 1024
            # 3000/2000 = 1.5 → expect ~1024×683
            assert abs(out.size[0] / out.size[1] - 1.5) < 0.01

    def test_leaves_small_image_untouched(self, tmp_path):
        """An image already under max_edge is not re-saved (byte-for-byte identical)."""
        from canvigator_quiz import _resizeImageInPlace
        img_path = tmp_path / "small.png"
        self._make_image(img_path, (200, 150), fmt='PNG')
        original_bytes = img_path.read_bytes()
        assert _resizeImageInPlace(img_path, max_edge=1024) is True
        assert img_path.read_bytes() == original_bytes

    def test_preserves_format(self, tmp_path):
        """The on-disk format after resize matches the original (PNG stays PNG, JPEG stays JPEG)."""
        from PIL import Image
        from canvigator_quiz import _resizeImageInPlace
        for fmt, ext in (('PNG', '.png'), ('JPEG', '.jpg')):
            img_path = tmp_path / f"big{ext}"
            self._make_image(img_path, (2000, 2000), fmt=fmt)
            assert _resizeImageInPlace(img_path, max_edge=512) is True
            with Image.open(str(img_path)) as out:
                assert out.format == fmt

    def test_returns_false_when_file_is_not_an_image(self, tmp_path, caplog):
        """A non-image file logs a warning and returns False without crashing."""
        import logging as _logging
        from canvigator_quiz import _resizeImageInPlace
        bogus = tmp_path / "not_an_image.png"
        bogus.write_bytes(b"not an image")
        with caplog.at_level(_logging.WARNING, logger='canvigator_quiz'):
            assert _resizeImageInPlace(bogus) is False
        assert any('Failed to resize' in r.message for r in caplog.records)


class TestRasterizePdfToPng:
    """`_rasterizePdfToPng` converts student PDF submissions to PNG for draw-mode assessment."""

    @staticmethod
    def _make_pdf(path, n_pages=1):
        """Write a minimal n-page PDF at ``path`` using pymupdf."""
        import pymupdf
        doc = pymupdf.open()
        for _ in range(n_pages):
            doc.new_page()
        doc.save(str(path))
        doc.close()

    def test_rasterizes_single_page_pdf_to_png(self, tmp_path):
        """A 1-page PDF is converted to a valid PNG at the requested path."""
        from canvigator_quiz import _rasterizePdfToPng
        pdf = tmp_path / "submission.pdf"
        png = tmp_path / "submission.png"
        self._make_pdf(pdf, n_pages=1)
        assert _rasterizePdfToPng(pdf, png) is True
        assert png.exists() and png.stat().st_size > 0
        # PNG files start with the 8-byte signature \x89PNG\r\n\x1a\n.
        assert png.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'

    def test_multi_page_pdf_warns_and_rasterizes_first_page(self, tmp_path, caplog):
        """Multi-page PDFs log a warning but still produce a page-1 PNG."""
        import logging as _logging
        from canvigator_quiz import _rasterizePdfToPng
        pdf = tmp_path / "multi.pdf"
        png = tmp_path / "multi.png"
        self._make_pdf(pdf, n_pages=3)
        with caplog.at_level(_logging.WARNING, logger='canvigator_quiz'):
            result = _rasterizePdfToPng(pdf, png)
        assert result is True
        assert png.exists()
        assert any('3 pages' in r.message for r in caplog.records)

    def test_returns_false_when_file_is_not_pdf(self, tmp_path, caplog):
        """A non-PDF file returns False and logs a warning instead of crashing."""
        import logging as _logging
        from canvigator_quiz import _rasterizePdfToPng
        not_pdf = tmp_path / "not_a_pdf.pdf"
        not_pdf.write_bytes(b"this is not a pdf")
        png = tmp_path / "out.png"
        with caplog.at_level(_logging.WARNING, logger='canvigator_quiz'):
            result = _rasterizePdfToPng(not_pdf, png)
        assert result is False
        assert not png.exists()


class TestIsValidMediaFile:
    """`_isValidMediaFile` is the preflight that skips Gemma when the student's media is missing."""

    def test_empty_path_returns_false(self):
        """An empty string path means the CSV column was unset for this reply."""
        from canvigator_llm import _isValidMediaFile
        assert _isValidMediaFile('') is False
        assert _isValidMediaFile(None) is False

    def test_nonexistent_path_returns_false(self, tmp_path):
        """A path pointing at no file on disk fails preflight (no Gemma call)."""
        from canvigator_llm import _isValidMediaFile
        assert _isValidMediaFile(str(tmp_path / "does_not_exist.wav")) is False

    def test_zero_byte_file_returns_false(self, tmp_path):
        """An empty file (e.g. ffmpeg produced nothing) fails preflight."""
        from canvigator_llm import _isValidMediaFile
        empty = tmp_path / "empty.wav"
        empty.touch()
        assert _isValidMediaFile(str(empty)) is False

    def test_file_below_threshold_returns_false(self, tmp_path):
        """A 500-byte file (below the 1 KB default) is treated as a header-only stub."""
        from canvigator_llm import _isValidMediaFile
        tiny = tmp_path / "tiny.wav"
        tiny.write_bytes(b'\x00' * 500)
        assert _isValidMediaFile(str(tiny)) is False

    def test_file_above_threshold_returns_true(self, tmp_path):
        """A 2 KB file passes the default threshold — enough to carry meaningful audio/image."""
        from canvigator_llm import _isValidMediaFile
        ok = tmp_path / "ok.wav"
        ok.write_bytes(b'\x00' * 2048)
        assert _isValidMediaFile(str(ok)) is True


class TestPickLocalGemmaModel:
    """`pickLocalGemmaModel` filters local Ollama models to gemma4-only and prompts the instructor."""

    @staticmethod
    def _mock_list_response(model_names):
        """Build a SimpleNamespace mirroring the real ollama ListResponse shape."""
        return SimpleNamespace(models=[SimpleNamespace(model=n) for n in model_names])

    def test_filters_to_gemma4_only(self, monkeypatch):
        """When the local ollama has mixed families, only gemma4:* names reach the picker."""
        import canvigator_llm
        mock_client = MagicMock()
        mock_client.list.return_value = self._mock_list_response([
            'gemma4:31b', 'qwen3:4b', 'gemma4:e4b', 'llama3.2:1b',
        ])
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: mock_client)
        captured = {}

        def fake_select(items, item_type="item"):
            captured['items'] = list(items)
            return items[0]

        monkeypatch.setattr(canvigator_llm, 'selectFromList', fake_select)
        result = canvigator_llm.pickLocalGemmaModel()
        # Only gemma4 names should have been offered, sorted alphabetically.
        assert captured['items'] == ['gemma4:31b', 'gemma4:e4b']
        assert result == 'gemma4:31b'

    def test_raises_when_no_gemma4_installed(self, monkeypatch):
        """Empty gemma4 list raises a RuntimeError with a fix-it message."""
        import canvigator_llm
        mock_client = MagicMock()
        mock_client.list.return_value = self._mock_list_response(['qwen3:4b', 'llama3.2:1b'])
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: mock_client)
        with pytest.raises(RuntimeError, match='No local gemma4'):
            canvigator_llm.pickLocalGemmaModel()

    def test_returns_single_gemma_through_picker(self, monkeypatch):
        """Even with a single gemma4 model the picker is still invoked (consistent UX)."""
        import canvigator_llm
        mock_client = MagicMock()
        mock_client.list.return_value = self._mock_list_response(['gemma4:e4b'])
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: mock_client)
        monkeypatch.setattr(canvigator_llm, 'selectFromList', lambda items, item_type="item": items[0])
        assert canvigator_llm.pickLocalGemmaModel() == 'gemma4:e4b'


class TestTranscribeAudio:
    """`transcribe_audio` produces a transcript and optionally writes a sibling .txt for debugging."""

    @staticmethod
    def _mock_chat(transcript):
        """Return a callable mimicking _chat_with_retry returning ``transcript``."""
        return lambda client, **kwargs: {'message': {'content': transcript}}

    @pytest.mark.parametrize('raw, expected', [
        ('so the answer is 42 transcribe this audio recording.', 'so the answer is 42'),
        ('so the answer is 42. Transcribe this audio recording', 'so the answer is 42.'),
        ('Transcribe this audio recording. Um, okay so carrying', 'Um, okay so carrying'),
        ('Transcribe this audio recording: so the base case', 'so the base case'),
        ('transcribe this audio recording.', ''),
        ('I asked it to transcribe this audio recording for me and it did', 'I asked it to transcribe this audio recording for me and it did'),
        ('Transcribe this audio recordings are useful', 'Transcribe this audio recordings are useful'),
    ])
    def test_prompt_echo_is_removed(self, raw, expected, tmp_path, monkeypatch):
        """The model sometimes repeats its instruction at the start or end of a chunk; that echo is dropped, speech is kept."""
        import canvigator_llm
        audio = tmp_path / "chunk.wav"
        audio.write_bytes(b"x" * 100)
        monkeypatch.setattr(canvigator_llm, '_chat_with_retry', self._mock_chat(raw))
        assert canvigator_llm._transcribe_one_pass(str(audio), MagicMock(), 'fake') == expected

    def test_writes_sibling_txt_when_flag_set(self, tmp_path, monkeypatch):
        """save_transcript=True writes a sibling .txt with the transcript content next to the audio."""
        import canvigator_llm
        audio = tmp_path / "reply.wav"
        audio.write_bytes(b"x" * 100)
        monkeypatch.setattr(canvigator_llm, '_chat_with_retry', self._mock_chat('hello world'))
        result = canvigator_llm.transcribe_audio(str(audio), MagicMock(), 'fake', save_transcript=True)
        assert result == 'hello world'
        txt = tmp_path / "reply.txt"
        assert txt.exists()
        assert txt.read_text() == 'hello world'

    def test_does_not_write_txt_when_flag_unset(self, tmp_path, monkeypatch):
        """save_transcript=False leaves the replies dir untouched — no .txt produced."""
        import canvigator_llm
        audio = tmp_path / "reply.wav"
        audio.write_bytes(b"x" * 100)
        monkeypatch.setattr(canvigator_llm, '_chat_with_retry', self._mock_chat('hello'))
        canvigator_llm.transcribe_audio(str(audio), MagicMock(), 'fake', save_transcript=False)
        assert not (tmp_path / "reply.txt").exists()

    def test_writes_empty_txt_for_empty_transcript(self, tmp_path, monkeypatch):
        """An empty transcript still produces a zero-byte .txt — informative debug signal."""
        import canvigator_llm
        audio = tmp_path / "reply.wav"
        audio.write_bytes(b"x" * 100)
        monkeypatch.setattr(canvigator_llm, '_chat_with_retry', self._mock_chat(''))
        canvigator_llm.transcribe_audio(str(audio), MagicMock(), 'fake', save_transcript=True)
        txt = tmp_path / "reply.txt"
        assert txt.exists()
        assert txt.stat().st_size == 0

    def test_write_failure_logs_warning_and_still_returns_transcript(self, caplog, monkeypatch):
        """If the .txt write fails (parent dir missing), the transcript is still returned."""
        import logging as _logging
        import canvigator_llm
        bad_path = "/nonexistent/path/reply.wav"
        monkeypatch.setattr(canvigator_llm, '_chat_with_retry', self._mock_chat('still returns'))
        with caplog.at_level(_logging.WARNING, logger='canvigator_llm'):
            result = canvigator_llm.transcribe_audio(bad_path, MagicMock(), 'fake', save_transcript=True)
        assert result == 'still returns'
        assert any('Failed to write transcript' in r.message for r in caplog.records)

    def test_long_audio_is_chunked(self, tmp_path, monkeypatch):
        """Audio longer than the encoder window is chunked; each chunk transcribed and joined."""
        import canvigator_llm
        audio = tmp_path / "long.wav"
        audio.write_bytes(b"x" * 100)
        monkeypatch.setattr(canvigator_llm, '_probe_audio_duration_secs', lambda p: 75.0)

        def fake_ffmpeg(cmd, **kw):
            Path(cmd[-1]).write_bytes(b"chunk")
            return MagicMock(returncode=0, stdout=b'', stderr=b'')
        monkeypatch.setattr(canvigator_llm.subprocess, 'run', fake_ffmpeg)

        call_count = [0]

        def fake_chat(client, **kwargs):
            call_count[0] += 1
            return {'message': {'content': f'seg{call_count[0]}'}}
        monkeypatch.setattr(canvigator_llm, '_chat_with_retry', fake_chat)

        result = canvigator_llm.transcribe_audio(str(audio), MagicMock(), 'fake')
        # ceil(75 / 30) = 3 chunks
        assert call_count[0] == 3
        assert result == 'seg1 seg2 seg3'

    def test_short_audio_single_pass(self, tmp_path, monkeypatch):
        """Audio at or under the encoder window is transcribed in one call."""
        import canvigator_llm
        audio = tmp_path / "short.wav"
        audio.write_bytes(b"x" * 100)
        monkeypatch.setattr(canvigator_llm, '_probe_audio_duration_secs', lambda p: 20.0)
        call_count = [0]

        def fake_chat(client, **kwargs):
            call_count[0] += 1
            return {'message': {'content': 'just one'}}
        monkeypatch.setattr(canvigator_llm, '_chat_with_retry', fake_chat)

        result = canvigator_llm.transcribe_audio(str(audio), MagicMock(), 'fake')
        assert call_count[0] == 1
        assert result == 'just one'

    def test_probe_failure_falls_back_to_single_pass(self, tmp_path, monkeypatch):
        """If ffprobe returns 0.0, transcribe in one pass (matches prior behavior)."""
        import canvigator_llm
        audio = tmp_path / "x.wav"
        audio.write_bytes(b"x" * 100)
        monkeypatch.setattr(canvigator_llm, '_probe_audio_duration_secs', lambda p: 0.0)
        monkeypatch.setattr(canvigator_llm, '_chat_with_retry',
                            lambda client, **kw: {'message': {'content': 'fallback'}})
        result = canvigator_llm.transcribe_audio(str(audio), MagicMock(), 'fake')
        assert result == 'fallback'


class TestExtractQuestionIds:
    """_extract_question_ids returns every quiz_question_id in a question_answered event."""

    def _evt(self, data):
        return SimpleNamespace(event_data=data)

    def test_single(self):
        """One id in the event gives a one-element list."""
        from canvigator_quiz import _extract_question_ids
        assert _extract_question_ids(self._evt([{'quiz_question_id': '101', 'answer': 'x'}])) == [101]

    def test_multiple_keeps_order_and_dedupes(self):
        """Several ids keep event order and drop repeats."""
        from canvigator_quiz import _extract_question_ids
        d = [{'quiz_question_id': '102'}, {'quiz_question_id': 101}, {'quiz_question_id': '102'}]
        assert _extract_question_ids(self._evt(d)) == [102, 101]

    def test_missing_or_bad(self):
        """Missing, empty or non-numeric event data gives an empty list."""
        from canvigator_quiz import _extract_question_ids
        assert _extract_question_ids(self._evt(None)) == []
        assert _extract_question_ids(self._evt([])) == []
        assert _extract_question_ids(self._evt([{'answer': 'x'}, 'junk', {'quiz_question_id': 'abc'}])) == []
        assert _extract_question_ids(SimpleNamespace()) == []

    def test_blank_ids(self):
        """Blank answers are found type by type (matching, essay, generic)."""
        from canvigator_quiz import _extract_blank_question_ids
        d = [{'quiz_question_id': '1', 'answer': None}, {'quiz_question_id': '2', 'answer': 'x'},
             {'quiz_question_id': '3', 'answer': {'a': '', 'b': None}}, {'quiz_question_id': '4', 'answer': ''},
             {'quiz_question_id': '5', 'answer': [{'answer_id': '9', 'match_id': None}]},
             {'quiz_question_id': '6', 'answer': [{'answer_id': '9', 'match_id': '3'}]},
             {'quiz_question_id': '7', 'answer': '<p></p>'}, {'quiz_question_id': '8', 'answer': '<p>hi</p>'}]
        types = {5: 'matching_question', 6: 'matching_question', 7: 'essay_question', 8: 'essay_question'}
        assert _extract_blank_question_ids(self._evt(d), types) == [1, 3, 4, 5, 7]

    def test_first_id_wrapper_unchanged(self):
        """The single-id wrapper still returns the first id, or None."""
        from canvigator_quiz import _extract_question_id
        assert _extract_question_id(self._evt([{'quiz_question_id': '7'}, {'quiz_question_id': '8'}])) == 7
        assert _extract_question_id(self._evt([])) is None


class TestEventRow:
    """One row of the *_all_subs_and_events_* CSV: every question id and the blank ones, never answer values."""

    def test_question_answered_row(self):
        """A question_answered row carries every id and the blank ones."""
        from canvigator_quiz import _event_row
        evt = SimpleNamespace(event_type='question_answered', created_at='2026-11-08T13:00:00Z',
                              event_data=[{'quiz_question_id': '11', 'answer': None},
                                          {'quiz_question_id': '12', 'answer': '4'}])
        row = _event_row(42, 2, evt, {11: 'multiple_choice_question', 12: 'numerical_question'})
        assert row == {'id': 42, 'attempt': 2, 'event': 'question_answered', 'timestamp': '2026-11-08T13:00:00Z',
                       'question_id': 11, 'question_ids': '11;12', 'blank_question_ids': '11'}

    def test_other_event_row_has_empty_id_columns(self):
        """Non-answer events have empty id columns."""
        from canvigator_quiz import _event_row
        evt = SimpleNamespace(event_type='page_blurred', created_at='t', event_data=None)
        row = _event_row(42, 1, evt, {})
        assert (row['question_id'], row['question_ids'], row['blank_question_ids']) == (None, '', '')

    def test_no_answer_values_in_row(self):
        """Answer values never appear in an exported row."""
        from canvigator_quiz import _event_row
        evt = SimpleNamespace(event_type='question_answered', created_at='t',
                              event_data=[{'quiz_question_id': '12', 'answer': 'SECRET-ANSWER'}])
        assert 'SECRET-ANSWER' not in repr(_event_row(1, 1, evt, {12: 'essay_question'}))

    def test_events_csv_writes_integer_ids(self, tmp_path):
        """Integer ids mixed with None must not become floats ('11526075.0') in the CSV."""
        from canvigator_quiz import _events_frame
        rows = [{'id': 1, 'attempt': 1, 'event': 'session_started', 'timestamp': 't', 'question_id': None,
                 'question_ids': '', 'blank_question_ids': ''},
                {'id': 1, 'attempt': 1, 'event': 'question_answered', 'timestamp': 't', 'question_id': 11526075,
                 'question_ids': '11526075;11526076', 'blank_question_ids': '11526076'}]
        path = tmp_path / 'events.csv'
        _events_frame(rows).to_csv(path, index=False)
        text = path.read_text()
        assert '11526075.0' not in text and ',11526075,' in text


# ---------------------------------------------------------------------------
# Follow-up loop, study-data capture, and export fixes (Spring 2027 study prep)
# ---------------------------------------------------------------------------

def _bare_quiz(data_path, quiz_id=999):
    """Return a CanvigatorQuiz built without __init__, with file I/O pointed at ``data_path``."""
    from canvigator_quiz import CanvigatorQuiz
    quiz = CanvigatorQuiz.__new__(CanvigatorQuiz)
    quiz.canvas_quiz = SimpleNamespace(id=quiz_id, title='Quiz 3', points_possible=5)
    quiz.config = SimpleNamespace(data_path=data_path, quiz_prefix='quiz3_')
    quiz.quiz_name = 'quiz3'
    quiz.canvas = MagicMock()
    return quiz


def _write_followup_manifest(path, rows):
    """Write a follow-up send manifest with the required columns."""
    cols = ['student_id', 'student_name', 'question_id', 'question_mode',
            'conversation_id', 'conversation_subject', 'sent_at']
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


class TestPickLatestReplyIndex:
    """`_pickLatestReplyIndex` picks the newest reply that carries the media the question asks for."""

    def test_trailing_text_reply_does_not_hide_the_recording(self):
        """A newer text-only 'thanks!' loses to the newest reply with audio."""
        from canvigator_quiz import _pickLatestReplyIndex
        rows = [
            {'audio_path': '', 'attachment_path': ''},
            {'audio_path': 'r/a_902.wav', 'attachment_path': ''},
            {'audio_path': 'r/a_901.wav', 'attachment_path': ''},
        ]
        assert _pickLatestReplyIndex(rows, 'explain') == 1

    def test_draw_mode_looks_for_an_attachment(self):
        """Draw questions are answered with an image attachment, not audio."""
        from canvigator_quiz import _pickLatestReplyIndex
        rows = [
            {'audio_path': 'r/a.wav', 'attachment_path': ''},
            {'audio_path': '', 'attachment_path': 'r/d.png'},
        ]
        assert _pickLatestReplyIndex(rows, 'draw') == 1

    def test_falls_back_to_newest_reply(self):
        """With no media anywhere, the newest reply is still the one assessed."""
        from canvigator_quiz import _pickLatestReplyIndex
        rows = [{'audio_path': '', 'attachment_path': ''}, {'audio_path': '', 'attachment_path': ''}]
        assert _pickLatestReplyIndex(rows, 'explain') == 0

    def test_no_replies(self):
        """No replies -> None."""
        from canvigator_quiz import _pickLatestReplyIndex
        assert _pickLatestReplyIndex([], 'explain') is None


class TestWriteManifestCsv:
    """Real-send manifests append to today's file; dry-run manifests are replaced."""

    def test_real_send_appends(self, tmp_path):
        """A second real send on the same day keeps the first send's rows."""
        from canvigator_quiz import _writeManifestCsv
        path = tmp_path / "quiz3_999_reminder_sent_20270201.csv"
        _writeManifestCsv(pd.DataFrame([{'student_id': 1}]), path, dry_run=False)
        _writeManifestCsv(pd.DataFrame([{'student_id': 2}]), path, dry_run=False)
        assert list(pd.read_csv(path)['student_id']) == [1, 2]

    def test_dry_run_overwrites(self, tmp_path):
        """Dry-run previews are replaced, not accumulated."""
        from canvigator_quiz import _writeManifestCsv
        path = tmp_path / "quiz3_999_reminder_sent_dryrun_20270201.csv"
        _writeManifestCsv(pd.DataFrame([{'student_id': 1}]), path, dry_run=True)
        _writeManifestCsv(pd.DataFrame([{'student_id': 2}]), path, dry_run=True)
        assert list(pd.read_csv(path)['student_id']) == [2]


class TestFollowUpManifestUnion:
    """Replies are fetched for every real send, and re-sends skip students already reached."""

    def test_reads_every_real_manifest_and_dedupes(self, tmp_path):
        """Manifests from different days are combined; dry-runs are ignored; duplicates collapse."""
        quiz = _bare_quiz(tmp_path)
        _write_followup_manifest(tmp_path / "quiz3_999_followup_sent_20270201.csv", [
            (1, 'Ann Lee', 100, 'explain', 501, 's', '2027-02-01T10:00:00+00:00'),
        ])
        _write_followup_manifest(tmp_path / "quiz3_999_followup_sent_20270203.csv", [
            (2, 'Bo Diaz', 100, 'explain', 502, 's', '2027-02-03T10:00:00+00:00'),
            (1, 'Ann Lee', 100, 'explain', 501, 's', '2027-02-01T10:00:00+00:00'),
        ])
        _write_followup_manifest(tmp_path / "quiz3_999_followup_sent_dryrun_20270204.csv", [
            (3, 'Cy Park', 100, 'explain', None, 's', '2027-02-04T10:00:00+00:00'),
        ])
        manifest = quiz._loadFollowUpManifest()
        assert sorted(manifest['conversation_id'].astype(int)) == [501, 502]

    def test_missing_manifest_raises(self, tmp_path):
        """No real-send manifest -> FileNotFoundError with a next-step hint."""
        with pytest.raises(FileNotFoundError, match='send-follow-up-question'):
            _bare_quiz(tmp_path)._loadFollowUpManifest()

    def test_students_already_sent_this_question_are_dropped(self, tmp_path, capsys):
        """Only a prior send of the *same* question counts."""
        quiz = _bare_quiz(tmp_path)
        _write_followup_manifest(tmp_path / "quiz3_999_followup_sent_20270201.csv", [
            (1, 'Ann Lee', 100, 'explain', 501, 's', '2027-02-01T10:00:00+00:00'),
            (2, 'Bo Diaz', 200, 'draw', 502, 's', '2027-02-01T10:00:00+00:00'),
        ])
        kept = quiz._dropStudentsAlreadySent({1: 'missed', 2: 'correct', 3: 'missed'}, 100)
        assert kept == {2: 'correct', 3: 'missed'}
        assert 'Skipping 1 student' in capsys.readouterr().out

    def test_no_prior_send_keeps_everyone(self, tmp_path):
        """The first send of a quiz has no manifest to check against."""
        quiz = _bare_quiz(tmp_path)
        assert quiz._dropStudentsAlreadySent({1: 'missed'}, 100) == {1: 'missed'}


class TestSaveFollowUpManifestColumns:
    """The follow-up manifest records each student's status and the question text actually sent."""

    def test_status_and_question_text_recorded_and_appended(self, tmp_path):
        """Two same-day real sends land in one file with per-student status."""
        quiz = _bare_quiz(tmp_path)
        quiz._saveFollowUpManifest(
            [(1, 'Ann Lee', 'body', 'missed Q2', 501)], 100, 'explain', 'subj', dry_run=False,
            status_by_student={1: 'missed'}, open_ended_question='Explain X.',
        )
        quiz._saveFollowUpManifest(
            [(2, 'Bo Diaz', 'body', 'correct Q2', 502)], 100, 'explain', 'subj', dry_run=False,
            status_by_student={2: 'correct'}, open_ended_question='Explain X.',
        )
        files = list(tmp_path.glob("quiz3_999_followup_sent_*.csv"))
        assert len(files) == 1
        df = pd.read_csv(files[0])
        assert list(df['status']) == ['missed', 'correct']
        assert set(df['open_ended_question']) == {'Explain X.'}
        assert list(df['conversation_id']) == [501, 502]


class TestFetchRepliesForSend:
    """Each reply gets its own media file, and 'latest' points at the newest reply with audio."""

    def test_older_recording_no_longer_overwrites_newer(self, tmp_path, monkeypatch):
        """Regression: two recordings used to share one filename, so the oldest audio was graded."""
        import canvigator_quiz
        from datetime import timezone
        data_path = tmp_path / 'data' / 'cs1000_12345'
        replies_dir = data_path / 'replies'
        replies_dir.mkdir(parents=True)
        quiz = _bare_quiz(data_path)

        def fake_fetch(url, path):
            path.write_bytes(url.encode())  # file content records which reply it came from
            return True
        monkeypatch.setattr(canvigator_quiz, '_fetchAudio', fake_fetch)

        messages = [  # newest first, as Canvas returns them
            {'id': 903, 'author_id': 42, 'body': 'thanks!', 'created_at': '2027-02-02T12:00:00Z'},
            {'id': 902, 'author_id': 42, 'body': '', 'created_at': '2027-02-02T11:00:00Z',
             'media_comment': {'url': 'https://media/second'}},
            {'id': 901, 'author_id': 42, 'body': '', 'created_at': '2027-02-02T10:00:00Z',
             'media_comment': {'url': 'https://media/first'}},
            {'id': 900, 'author_id': 7, 'body': 'the question', 'created_at': '2027-02-01T10:00:01Z'},
        ]
        quiz.canvas.get_conversation.return_value = SimpleNamespace(messages=messages)
        mrow = pd.Series({
            'student_id': 42, 'student_name': 'Ann Lee', 'question_id': 100,
            'question_mode': 'explain', 'conversation_id': 501,
            'sent_at': '2027-02-01T10:00:00+00:00',
        })
        now = datetime(2027, 2, 3, tzinfo=timezone.utc)
        rows = quiz._fetchRepliesForSend(mrow, 7, now, 5, 'quiz3_999_', replies_dir)

        assert [r['message_id'] for r in rows] == [903, 902, 901]
        assert [r['latest'] for r in rows] == [False, True, False]
        assert rows[1]['audio_path'] != rows[2]['audio_path']
        assert (data_path.parent / rows[1]['audio_path']).read_bytes() == b'https://media/second'


class TestSelectRepliesToAssess:
    """Re-runs re-grade only new replies (or errored ones); sent feedback is never re-graded in place."""

    @staticmethod
    def _select(existing_row, reply_message_id):
        """Run the selector for one student/question with an optional existing assessment row."""
        from canvigator_quiz import CanvigatorQuiz
        reply = {'student_id': 1, 'question_id': 100, 'message_id': reply_message_id}
        index = {}
        if existing_row is not None:
            row = {'student_id': 1, 'question_id': 100, 'message_id': 900, 'result': 'pass', 'sent_assessment': 0}
            row.update(existing_row)
            index[(1, 100)] = row
        quiz = CanvigatorQuiz.__new__(CanvigatorQuiz)
        return quiz._selectRepliesToAssess([reply], index)

    def test_new_student_is_assessed(self):
        """No existing row -> assess."""
        assert len(self._select(None, 900)) == 1

    def test_same_reply_already_graded_keeps_instructor_edits(self):
        """Same message_id, usable result -> skip (an edited, unsent feedback survives)."""
        assert self._select({}, 900) == []

    def test_same_reply_with_error_is_regraded(self):
        """An errored assessment is retried on the next run."""
        assert len(self._select({'result': 'error'}, 900)) == 1

    def test_newer_reply_is_regraded(self):
        """A newer reply replaces the unsent assessment of the older one."""
        assert len(self._select({}, 901)) == 1

    def test_legacy_unsent_row_is_regraded_once(self):
        """Rows from before message_id was recorded can't be compared, so they are re-graded."""
        assert len(self._select({'message_id': float('nan')}, 900)) == 1

    def test_sent_feedback_for_same_reply_is_skipped(self):
        """Sent feedback for this reply -> skip."""
        assert self._select({'sent_assessment': 1}, 900) == []

    def test_sent_legacy_row_is_skipped(self):
        """Sent rows without message_id keep the old never-re-grade behavior."""
        assert self._select({'sent_assessment': 1, 'message_id': ''}, 901) == []

    def test_retry_after_sent_feedback_is_assessed(self):
        """A retry after sent 'please give it another try' feedback gets its own assessment."""
        assert len(self._select({'sent_assessment': 1}, 901)) == 1


class TestMergeKeepsSentHistory:
    """`_mergeAssessments` keeps sent rows verbatim and appends the newer reply's assessment."""

    def test_sent_row_kept_and_retry_appended(self):
        """A retry after sent feedback adds a row; the index then points at the newest one."""
        from canvigator_quiz import CanvigatorQuiz
        cols = CanvigatorQuiz.ASSESSMENTS_COLUMNS
        sent = {c: '' for c in cols}
        sent.update({'student_id': 1, 'question_id': 100, 'message_id': '900', 'result': 'fail', 'sent_assessment': 1})
        existing = pd.DataFrame([sent], columns=cols)
        new = [{'student_id': 1, 'question_id': 100, 'message_id': '901', 'result': 'pass', 'sent_assessment': 0}]
        quiz = CanvigatorQuiz.__new__(CanvigatorQuiz)
        merged = quiz._mergeAssessments(existing, new)
        assert list(merged['message_id'].astype(str)) == ['900', '901']
        assert list(merged['sent_assessment']) == [1, 0]
        assert quiz._indexAssessments(merged)[(1, 100)]['message_id'] == '901'


class TestSendOneAssessmentFullMessage:
    """The [y/N] gate shows the entire message it approves."""

    def test_long_feedback_is_not_truncated(self, capsys):
        """Feedback past 300 characters is printed in full."""
        from canvigator_quiz import CanvigatorQuiz
        feedback = 'word ' * 120 + 'END'
        df = pd.DataFrame([{
            'student_id': 1, 'student_name': 'Ann Lee', 'question_id': 99,
            'feedback': feedback, 'result': 'fail', 'sent_assessment': 0, 'sent_at': '',
        }])
        quiz = CanvigatorQuiz.__new__(CanvigatorQuiz)
        quiz.canvas = MagicMock()
        CanvigatorQuiz._sendOneAssessment(quiz, df, 0, 555, df.iloc[0], dry_run=True)
        out = capsys.readouterr().out
        assert 'END' in out
        assert '...' not in out


class TestChooseFollowUpQuestion:
    """With several selected follow-ups the instructor picks one; with one, no prompt."""

    def test_single_selection_needs_no_prompt(self, monkeypatch):
        """One selected question is returned without calling input()."""
        from canvigator_quiz import CanvigatorQuiz

        def _no_input(prompt):  # noqa: ARG001
            raise AssertionError("input() should not be called")
        monkeypatch.setattr('builtins.input', _no_input)
        quiz = CanvigatorQuiz.__new__(CanvigatorQuiz)
        rows = {100: {'question_mode': 'explain'}}
        info = {100: {'position': 2, 'keywords': 'relu'}}
        assert quiz._chooseFollowUpQuestion(rows, info) == 100

    def test_multiple_selections_listed_in_quiz_order(self, monkeypatch):
        """Choices are numbered by question position, not CSV/dict order."""
        from canvigator_quiz import CanvigatorQuiz
        monkeypatch.setattr('builtins.input', lambda prompt: '2')
        quiz = CanvigatorQuiz.__new__(CanvigatorQuiz)
        rows = {300: {'question_mode': 'draw'}, 100: {'question_mode': float('nan')}}
        info = {100: {'position': 1, 'keywords': 'a'}, 300: {'position': 4, 'keywords': 'b'}}
        assert quiz._chooseFollowUpQuestion(rows, info) == 300


class TestPrintAssessmentSummary:
    """The run summary counts every result value and names rows that need a manual look."""

    def test_counts_and_names(self, capsys):
        """no_media and error rows are listed by student."""
        from canvigator_quiz import _printAssessmentSummary
        results = [
            {'result': 'pass', 'student_name': 'Ann Lee'},
            {'result': 'no_media', 'student_name': 'Bo Diaz'},
            {'result': 'error', 'student_name': 'Cy Park'},
        ]
        _printAssessmentSummary(results, 7)
        out = capsys.readouterr().out
        assert '1 pass, 0 fail, 1 no media, 1 error' in out
        assert 'Bo Diaz' in out and 'Cy Park' in out
        assert 'Total in assessments file: 7' in out


class TestAssessRunErrors:
    """A failed or unparseable grading run is an 'error', never a silent pass or a sendable fail."""

    @staticmethod
    def _client(content=None, exc=None):
        """Build a mock Ollama client whose chat() returns ``content`` or raises ``exc``."""
        client = MagicMock()
        if exc is not None:
            client.chat.side_effect = exc
        else:
            client.chat.return_value = {'message': {'content': content}}
        return client

    def test_exception_is_error_with_no_feedback(self):
        """Previously: 'fail' with 'Assessment error: ...' as the student-facing feedback."""
        from canvigator_llm import _assess_explain_once
        result, feedback, _ = _assess_explain_once('p', self._client(exc=ValueError('boom')), 'm', 3)
        assert (result, feedback) == ('error', '')

    def test_unparseable_reply_is_error_not_pass(self):
        """Previously: empty per-criterion lists aggregated to a vacuous 'pass'."""
        from canvigator_llm import _assess_explain_once
        result, _, _ = _assess_explain_once('p', self._client(content='Sorry, I cannot help.'), 'm', 3)
        assert result == 'error'

    def test_draw_unparseable_reply_is_error(self):
        """Same guard on the draw path."""
        from canvigator_llm import _assess_draw_once
        result, _, _ = _assess_draw_once('p', '/tmp/x.png', self._client(content='not json'), 'm', 2)
        assert result == 'error'

    def test_valid_reply_is_still_graded(self):
        """A well-formed reply is aggregated as before."""
        import json
        from canvigator_llm import _assess_explain_once
        content = json.dumps({
            'pass_criteria_evaluations': [{'criterion': 'names vanishing gradients', 'status': 'met'}],
            'fatal_errors_evaluations': [],
            'feedback': 'Good.',
        })
        result, feedback, _ = _assess_explain_once('p', self._client(content=content), 'm', 1)
        assert (result, feedback) == ('pass', 'Good.')

    def test_rubricless_reply_keeps_old_behavior(self):
        """With no pass criteria in the rubric, an empty evaluation is not treated as an error."""
        from canvigator_llm import _assess_explain_once
        result, _, _ = _assess_explain_once('p', self._client(content='{}'), 'm', 0)
        assert result == 'pass'

    def test_assess_explain_all_garbage_returns_error(self):
        """Three unparseable runs -> 'error' with empty feedback (never sent)."""
        from canvigator_llm import assess_explain, _empty_rubric
        rubric = _empty_rubric('explain')
        rubric['pass_criteria'] = ['names vanishing gradients', 'contrasts ReLU with sigmoid']
        result, confidence, feedback, _ = assess_explain(
            'transcript', 'relu', 'Explain why ReLU...', 'orig', self._client(content='garbage'), 'm',
            rubric=rubric,
        )
        assert (result, feedback) == ('error', '')


class TestAssessRepliesSkipRows:
    """Rows that can't be graded carry a distinct result instead of a 'fail'."""

    def test_no_media_and_empty_transcript(self, tmp_path, monkeypatch):
        """Missing audio -> 'no_media'; empty transcript -> 'error' with empty feedback."""
        import canvigator_llm
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: MagicMock())
        monkeypatch.setattr(canvigator_llm, 'transcribe_audio', lambda *a, **k: '')
        audio = tmp_path / 'a.wav'
        audio.write_bytes(b'x' * 2048)
        replies = [
            {'student_id': 1, 'student_name': 'Ann', 'question_id': 100, 'question_mode': 'explain', 'audio_path': ''},
            {'student_id': 2, 'student_name': 'Bo', 'question_id': 100, 'question_mode': 'explain', 'audio_path': str(audio)},
        ]
        oe_row = {'keywords': 'k', 'open_ended_question': 'Explain', 'original_question_text': 'o',
                  'question_mode': 'explain'}
        results = canvigator_llm.assess_replies(replies, oe_row)
        assert [r['result'] for r in results] == ['no_media', 'error']
        assert results[0]['feedback'] == 'No valid audio submission to assess.'
        assert results[1]['feedback'] == ''


class TestLocalOnlyGuard:
    """The student-data client refuses non-local hosts and Ollama cloud models."""

    @staticmethod
    def _local_models(monkeypatch):
        """Pin the module's default models to local ones."""
        import canvigator_llm
        monkeypatch.setattr(canvigator_llm, 'DEFAULT_MODEL', 'gemma4:31b')
        monkeypatch.setattr(canvigator_llm, 'DEFAULT_AUDIO_MODEL', 'gemma4:e4b')

    @pytest.mark.parametrize('host', [
        '', 'localhost', '127.0.0.1:11434', 'http://localhost:11434', 'http://[::1]:11434', '0.0.0.0',
    ])
    def test_loopback_hosts_allowed(self, monkeypatch, host):
        """Unset or loopback OLLAMA_HOST passes."""
        import canvigator_llm
        self._local_models(monkeypatch)
        monkeypatch.setenv('OLLAMA_HOST', host)
        canvigator_llm._assert_local_only()

    @pytest.mark.parametrize('host', ['gpu-box.local:11434', 'http://10.0.0.5:11434', 'https://ollama.com'])
    def test_remote_hosts_refused(self, monkeypatch, host):
        """Any other host would send student work off this machine."""
        import canvigator_llm
        self._local_models(monkeypatch)
        monkeypatch.setenv('OLLAMA_HOST', host)
        with pytest.raises(RuntimeError, match='not this machine'):
            canvigator_llm._assert_local_only()

    @pytest.mark.parametrize('attr,name', [
        ('DEFAULT_MODEL', 'gpt-oss:120b-cloud'), ('DEFAULT_AUDIO_MODEL', 'glm-4.6:cloud'),
    ])
    def test_cloud_models_refused(self, monkeypatch, attr, name):
        """Cloud-tagged models are forwarded to ollama.com by the local daemon."""
        import canvigator_llm
        self._local_models(monkeypatch)
        monkeypatch.delenv('OLLAMA_HOST', raising=False)
        monkeypatch.setattr(canvigator_llm, attr, name)
        with pytest.raises(RuntimeError, match='cloud model'):
            canvigator_llm._assert_local_only()

    def test_make_client_local_runs_the_guard(self, monkeypatch):
        """`_make_client(cloud=False)` is the choke point every student-data path uses."""
        import canvigator_llm
        self._local_models(monkeypatch)
        monkeypatch.setenv('OLLAMA_HOST', 'gpu-box.local')
        with pytest.raises(RuntimeError):
            canvigator_llm._make_client(cloud=False)

    def test_picker_hides_cloud_models(self, monkeypatch):
        """--choose-model never offers a gemma4 cloud variant."""
        import canvigator_llm
        mock_client = MagicMock()
        mock_client.list.return_value = SimpleNamespace(
            models=[SimpleNamespace(model=n) for n in ('gemma4:31b', 'gemma4:31b-cloud')]
        )
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: mock_client)
        captured = {}

        def fake_select(items, item_type="item"):
            captured['items'] = list(items)
            return items[0]
        monkeypatch.setattr(canvigator_llm, 'selectFromList', fake_select)
        canvigator_llm.pickLocalGemmaModel()
        assert captured['items'] == ['gemma4:31b']


class TestFetchAudioTimeout:
    """A stalled media download is abandoned instead of hanging the run."""

    def test_timeout_returns_false(self, tmp_path, monkeypatch):
        """An ffmpeg TimeoutExpired returns False (caller logs and skips)."""
        import canvigator_assignment

        def fake_run(*args, **kwargs):
            raise subprocess.TimeoutExpired(cmd='ffmpeg', timeout=kwargs.get('timeout'))
        monkeypatch.setattr(canvigator_assignment.subprocess, 'run', fake_run)
        assert canvigator_assignment._fetchAudio('https://x', tmp_path / 'a.wav') is False


class TestAnonymizeInterventionLogs:
    """export-anon-data now covers the student_id/student_name files and conversation lists."""

    def test_student_id_files_lose_names_ids_and_paths(self, tmp_path):
        """Replies-style CSV: student_id -> anon_id; names and media paths dropped; free text kept."""
        from canvigator_course import _anonymizeCsvFile
        csv_file = tmp_path / 'quiz3_999_followup_replies_20270201.csv'
        anon_dir = tmp_path / 'anon'
        anon_dir.mkdir()
        pd.DataFrame({
            'student_id': [100, 200], 'student_name': ['Ann Lee', 'Bo Diaz'],
            'question_id': [7, 7], 'reply_text': ['hi', 'yo'],
            'audio_path': ['data/x/replies/quiz3_999_100_Ann_7_901.wav', ''],
            'attachment_path': ['', ''], 'has_audio': [True, False],
        }).to_csv(csv_file, index=False)

        assert _anonymizeCsvFile(csv_file, anon_dir, {100: 111, 200: 222}) is True
        out = pd.read_csv(anon_dir / csv_file.name)
        assert list(out.columns)[0] == 'anon_id'
        assert list(out['anon_id']) == [111, 222]
        for col in ('student_id', 'student_name', 'audio_path', 'attachment_path'):
            assert col not in out.columns
        assert list(out['reply_text']) == ['hi', 'yo']
        text = (anon_dir / csv_file.name).read_text()
        assert 'Ann' not in text and 'Bo Diaz' not in text

    def test_conversation_student_id_lists(self, tmp_path):
        """conversations_*.csv: student_ids -> anon_ids, student_names dropped."""
        from canvigator_course import _anonymizeCsvFile
        csv_file = tmp_path / 'conversations_20270201.csv'
        anon_dir = tmp_path / 'anon'
        anon_dir.mkdir()
        pd.DataFrame({
            'conversation_id': [501], 'student_ids': ['100,200'],
            'student_names': ['Ann Lee; Bo Diaz'], 'last_message': ['see you'],
        }).to_csv(csv_file, index=False)
        _anonymizeCsvFile(csv_file, anon_dir, {100: 111, 200: 222})
        out = pd.read_csv(anon_dir / csv_file.name, dtype=str)
        assert list(out['anon_ids']) == ['111,222']
        assert 'student_ids' not in out.columns and 'student_names' not in out.columns

    def test_consent_filter_drops_non_consenters(self, tmp_path):
        """With drop_unmapped, only consenting students remain in every kind of file."""
        from canvigator_course import _anonymizeCsvFile
        anon_dir = tmp_path / 'anon'
        anon_dir.mkdir()
        consenting = {100: 111}

        rows_csv = tmp_path / 'course_activity_20270201.csv'
        pd.DataFrame({'name': ['Ann Lee', 'Bo Diaz'], 'id': [100, 200], 'page_views': [5, 9]}).to_csv(rows_csv, index=False)
        _anonymizeCsvFile(rows_csv, anon_dir, consenting, drop_unmapped=True)
        assert list(pd.read_csv(anon_dir / rows_csv.name)['anon_id']) == [111]

        pairs_csv = tmp_path / 'pairs.csv'
        pd.DataFrame({
            'person1': ['Ann Lee', 'Bo Diaz'], 'id1': [100, 200],
            'person2': ['Bo Diaz', 'Cy Park'], 'id2': [200, 300],
        }).to_csv(pairs_csv, index=False)
        _anonymizeCsvFile(pairs_csv, anon_dir, consenting, drop_unmapped=True)
        pairs = pd.read_csv(anon_dir / pairs_csv.name)
        assert len(pairs) == 1  # the pair with no consenting member is gone
        assert pairs.loc[0, 'anon_id1'] == 111 and pd.isna(pairs.loc[0, 'anon_id2'])

        convo_csv = tmp_path / 'conversations_20270201.csv'
        pd.DataFrame({'conversation_id': [501, 502], 'student_ids': ['100,200', '200']}).to_csv(convo_csv, index=False)
        _anonymizeCsvFile(convo_csv, anon_dir, consenting, drop_unmapped=True)
        convos = pd.read_csv(anon_dir / convo_csv.name, dtype=str)
        assert list(convos['anon_ids']) == ['111']

    def test_collects_ids_from_intervention_logs(self, tmp_path):
        """_collectStudentIds sees student_id files and conversation id lists."""
        from canvigator_course import _collectStudentIds
        f1 = tmp_path / 'quiz3_999_followup_sent_20270201.csv'
        f2 = tmp_path / 'conversations_20270201.csv'
        pd.DataFrame({'student_id': [100], 'student_name': ['Ann Lee']}).to_csv(f1, index=False)
        pd.DataFrame({'student_ids': ['100,300']}).to_csv(f2, index=False)
        result = _collectStudentIds([f1, f2])
        assert set(result) == {100, 300}
        assert result[100]['name'] == 'Ann Lee'


class TestLoadConsentIds:
    """The --consent CSV lists students by Canvas id or by SIS id (via the roster)."""

    def test_canvas_ids(self, tmp_path):
        """An 'id' column is used directly."""
        from canvigator_course import _loadConsentIds
        consent = tmp_path / 'consent.csv'
        pd.DataFrame({'id': [100, 200]}).to_csv(consent, index=False)
        assert _loadConsentIds(consent, tmp_path) == {100, 200}

    def test_sis_ids_via_roster(self, tmp_path, capsys):
        """sis_id values (leading zeros kept) are matched through the latest roster; unmatched ones warn."""
        from canvigator_course import _loadConsentIds
        pd.DataFrame({
            'name': ['Ann Lee', 'Bo Diaz'], 'id': [100, 200], 'sis_id': ['000901', '000902'],
            'enrollment_type': ['StudentEnrollment'] * 2, 'state': ['active'] * 2,
        }).to_csv(tmp_path / 'roster_20270115.csv', index=False)
        consent = tmp_path / 'consent.csv'
        pd.DataFrame({'SIS_ID': ['000902', '000999']}).to_csv(consent, index=False)
        assert _loadConsentIds(consent, tmp_path) == {200}
        assert '1 sis_id value(s)' in capsys.readouterr().out

    def test_sis_ids_without_roster_raise(self, tmp_path):
        """No roster -> a clear instruction to run get-roster."""
        from canvigator_course import _loadConsentIds
        consent = tmp_path / 'consent.csv'
        pd.DataFrame({'sis_id': ['000902']}).to_csv(consent, index=False)
        with pytest.raises(FileNotFoundError, match='get-roster'):
            _loadConsentIds(consent, tmp_path)

    def test_unknown_columns_raise(self, tmp_path):
        """Neither id nor sis_id -> ValueError naming the expected columns."""
        from canvigator_course import _loadConsentIds
        consent = tmp_path / 'consent.csv'
        pd.DataFrame({'email': ['a@x.edu']}).to_csv(consent, index=False)
        with pytest.raises(ValueError, match="'id'"):
            _loadConsentIds(consent, tmp_path)


class TestExportAnonymizedDataConsent:
    """End to end: consent-filtered export of a course directory."""

    def test_only_consenting_students_are_exported(self, tmp_path, monkeypatch, capsys):
        """Non-consenters, names, SIS ids, the consent file, and stale output never reach the zip."""
        import zipfile
        from canvigator_course import exportAnonymizedData
        monkeypatch.setenv('CANVIGATOR_ANON_KEY', 'test-key')
        data = tmp_path / 'cs1000_12345'
        data.mkdir()
        pd.DataFrame({
            'name': ['Ann Lee', 'Bo Diaz'], 'id': [100, 200], 'sis_id': ['900901', '900902'],
            'enrollment_type': ['StudentEnrollment'] * 2, 'state': ['active'] * 2,
        }).to_csv(data / 'roster_20270115.csv', index=False)
        pd.DataFrame({
            'student_id': [100, 200], 'student_name': ['Ann Lee', 'Bo Diaz'],
            'reason': ['no attempt', 'score 3/5'],
        }).to_csv(data / 'quiz3_999_reminder_sent_20270201.csv', index=False)
        consent = data / 'consent_20270520.csv'  # deliberately saved inside the data directory
        pd.DataFrame({'sis_id': ['900902']}).to_csv(consent, index=False)
        (data / 'anonymized').mkdir()
        (data / 'anonymized' / 'stale.csv').write_text('name,id\nAnn Lee,100\n')

        exportAnonymizedData(data, consent_csv=consent)

        anon = data / 'anonymized'
        assert sorted(p.name for p in anon.glob('*.csv')) == [
            'quiz3_999_reminder_sent_20270201.csv', 'roster_20270115.csv',
        ]
        for p in anon.glob('*.csv'):
            df = pd.read_csv(p)
            assert len(df) == 1
            assert not {'id', 'student_id', 'name', 'student_name', 'sis_id'} & set(df.columns)
            text = p.read_text()
            assert 'Ann' not in text and 'Bo Diaz' not in text and '900902' not in text
        mapping = pd.read_csv(next(data.glob('anon_mapping_*.csv')))
        assert list(mapping['id']) == [200]
        with zipfile.ZipFile(next(data.glob('anonymized_*.zip'))) as zf:
            assert not any('stale' in n or 'consent' in n for n in zf.namelist())
        assert 'CANVIGATOR_ANON_KEY is not set' not in capsys.readouterr().out


class TestConsentFlagCli:
    """--consent is accepted only by export-anon-data."""

    def test_consent_with_other_task_rejected(self):
        """Using --consent elsewhere is an error, not silently ignored."""
        import os
        import sys
        env = {k: os.environ[k] for k in ('PATH', 'HOME', 'PYTHONPATH', 'PYTHONHOME') if k in os.environ}
        env['CANVAS_URL'] = ''
        env['CANVAS_TOKEN'] = ''
        result = subprocess.run(
            [sys.executable, 'canvigator.py', '--consent', 'consent.csv', 'get-roster'],
            capture_output=True, text=True, cwd=Path(__file__).parent, env=env, timeout=15,
        )
        assert result.returncode != 0
        assert 'applies only to export-anon-data' in result.stdout

    def test_help_renders_flag_without_short_alias(self):
        """A flag with no short form renders without a 'None,' prefix."""
        from canvigator_help import _flag_label
        assert _flag_label('--consent') == '    --consent <CSV>'


class TestWaitForQuizReport:
    """The student_analysis report wait: poll gently, give up after a deadline, stop on a failed job, retry stalls."""

    @staticmethod
    def _progress(state, completion=0, message=None):
        return SimpleNamespace(workflow_state=state, completion=completion, message=message)

    @staticmethod
    def _clock(step):
        t = {'now': 0.0}

        def clock():
            t['now'] += step
            return t['now']
        return clock

    def test_polls_every_two_seconds_until_completed(self):
        """Polls at REPORT_POLL_SECONDS until the job completes."""
        from canvigator_quiz import _wait_for_progress, REPORT_POLL_SECONDS
        states = iter([self._progress('queued'), self._progress('running', 50), self._progress('completed', 100)])
        sleeps = []
        done = _wait_for_progress(lambda pid: next(states), '7', sleep=sleeps.append, clock=self._clock(0.1))
        assert done.workflow_state == 'completed'
        assert REPORT_POLL_SECONDS >= 1 and sleeps == [REPORT_POLL_SECONDS, REPORT_POLL_SECONDS]

    def test_failed_job_raises_instead_of_looping(self):
        """A failed report job raises instead of looping forever."""
        from canvigator_quiz import _wait_for_progress
        with pytest.raises(RuntimeError, match='could not generate'):
            _wait_for_progress(lambda pid: self._progress('failed', message='boom'), '7',
                               sleep=lambda s: None, clock=self._clock(0.1))

    def test_gives_up_after_the_deadline(self):
        """The wait raises TimeoutError once the deadline passes."""
        from canvigator_quiz import _wait_for_progress
        calls = []
        with pytest.raises(TimeoutError, match='not ready'):
            _wait_for_progress(lambda pid: calls.append(pid) or self._progress('queued'), '7',
                               deadline_s=10, sleep=lambda s: None, clock=self._clock(2.0))
        assert 3 <= len(calls) <= 6

    def test_a_stalled_request_is_retried(self):
        """A progress request that timed out is retried."""
        import requests
        from canvigator_quiz import _wait_for_progress
        replies = iter([requests.exceptions.ReadTimeout('stalled'), self._progress('completed', 100)])

        def get_progress(pid):
            r = next(replies)
            if isinstance(r, Exception):
                raise r
            return r
        assert _wait_for_progress(get_progress, '7', sleep=lambda s: None,
                                  clock=self._clock(0.1)).workflow_state == 'completed'


class TestRequestTimeout:
    """canvasapi sets no timeout on its requests; the report wait gets one, and the session is restored afterwards."""

    def test_timeout_adapter_fills_in_missing_timeout(self):
        """The adapter adds its timeout when the caller gave none."""
        from canvigator_quiz import _TimeoutHTTPAdapter
        adapter = _TimeoutHTTPAdapter(30)
        with patch('requests.adapters.HTTPAdapter.send', return_value='ok') as send:
            assert adapter.send(MagicMock()) == 'ok'
        assert send.call_args.kwargs['timeout'] == 30

    def test_context_mounts_and_restores(self):
        """The timeout adapter is mounted inside the block and removed after it."""
        import requests
        from canvigator_quiz import _request_timeout, _TimeoutHTTPAdapter
        session = requests.Session()
        canvas = SimpleNamespace(_Canvas__requester=SimpleNamespace(_session=session))
        before = session.get_adapter('https://canvas.example')
        with _request_timeout(canvas, 30):
            inside = session.get_adapter('https://canvas.example')
            assert isinstance(inside, _TimeoutHTTPAdapter) and inside.timeout == 30
        assert session.get_adapter('https://canvas.example') is before

    def test_context_is_a_no_op_without_a_session(self):
        """Without a canvasapi session the context does nothing."""
        from canvigator_quiz import _request_timeout
        with _request_timeout(SimpleNamespace(), 30):
            pass


class TestAllQuizzesSkipStuckReport:
    """With --all, one quiz whose report times out or fails is skipped instead of ending the whole run."""

    def _course(self, quizzes):
        import canvigator_course as cc
        course = cc.CanvigatorCourse.__new__(cc.CanvigatorCourse)
        course.canvas = MagicMock()
        course.canvas_course = MagicMock()
        course.canvas_course.get_quizzes.return_value = quizzes
        course.config = MagicMock()
        course.verbose = False
        return course

    def test_timeout_on_one_quiz_skips_it(self, capsys):
        """A TimeoutError from one quiz's report wait skips that quiz; the next quiz is still processed."""
        stuck, ok = SimpleNamespace(title='Stuck'), SimpleNamespace(title='Fine')
        good = MagicMock(published=True, n_students=5)
        course = self._course([stuck, ok])
        with patch('canvigator_course.cq.CanvigatorQuiz', side_effect=[TimeoutError('not ready'), good]):
            course.getAllQuizzesAndSubmissions()
        assert good.getAllSubmissionsAndEvents.called
        assert "Skipping 'Stuck'" in capsys.readouterr().out

    def test_failed_report_on_one_quiz_skips_it(self):
        """A failed report (QuizReportError) skips that quiz too."""
        from canvigator_quiz import QuizReportError
        good = MagicMock(published=True, n_students=5)
        course = self._course([SimpleNamespace(title='Bad'), SimpleNamespace(title='Fine')])
        with patch('canvigator_course.cq.CanvigatorQuiz', side_effect=[QuizReportError('failed'), good]):
            course.getAllQuizzesAndSubmissions()
        assert good.getAllSubmissionsAndEvents.called

    def test_other_errors_still_surface(self):
        """Unrelated errors are not swallowed."""
        course = self._course([SimpleNamespace(title='X')])
        with patch('canvigator_course.cq.CanvigatorQuiz', side_effect=ValueError('bug')):
            with pytest.raises(ValueError):
                course.getAllQuizzesAndSubmissions()


class TestRequestTimeoutCleanup:
    """The temporary timeout adapter is closed when the wait ends."""

    def test_adapter_closed_after_block(self):
        """Its connection pool is released instead of waiting for garbage collection."""
        import requests
        from canvigator_quiz import _request_timeout
        session = requests.Session()
        canvas = SimpleNamespace(_Canvas__requester=SimpleNamespace(_session=session))
        with patch('canvigator_quiz._TimeoutHTTPAdapter.close') as close:
            with _request_timeout(canvas, 30):
                pass
        assert close.called


class TestReportWaitGaps:
    """Gaps found by offline fault injection (fake Canvas server, 2026-11-10)."""

    def test_report_request_and_fetch_are_time_limited(self, tmp_path):
        """create_report and get_quiz_report run inside the request-timeout block, not only the progress wait."""
        from contextlib import contextmanager
        import canvigator_quiz as cq
        active, seen = {'on': False}, {}

        @contextmanager
        def fake_timeout(canvas, seconds):
            active['on'] = True
            yield
            active['on'] = False

        class Stop(Exception):
            pass

        def create_report(kind):
            seen['create'] = active['on']
            return SimpleNamespace(progress_url='https://x/api/v1/progress/7')

        def get_quiz_report(req):
            seen['fetch'] = active['on']
            raise Stop()

        quiz = cq.CanvigatorQuiz.__new__(cq.CanvigatorQuiz)
        quiz.canvas = SimpleNamespace(get_progress=lambda pid: SimpleNamespace(workflow_state='completed', completion=100))
        quiz.canvas_quiz = SimpleNamespace(create_report=create_report, get_quiz_report=get_quiz_report, id=5)
        quiz.verbose, quiz.quiz_name = False, 'q'
        quiz._spin = lambda *a, **k: None
        with patch('canvigator_quiz._request_timeout', fake_timeout):
            with pytest.raises(Stop):
                quiz.getQuizData()
        assert seen == {'create': True, 'fetch': True}

    def test_deadline_is_read_when_the_wait_runs(self):
        """Changing REPORT_DEADLINE_SECONDS takes effect (the default used to be frozen at definition time)."""
        import canvigator_quiz as cq
        t = {'now': 0.0}

        def clock():
            t['now'] += 0.6
            return t['now']
        calls = []
        with patch.object(cq, 'REPORT_DEADLINE_SECONDS', 1):
            with pytest.raises(TimeoutError):
                cq._wait_for_progress(lambda pid: calls.append(pid) or SimpleNamespace(workflow_state='queued', completion=0),
                                      '7', sleep=lambda s: None, clock=clock)
        assert len(calls) <= 3

    def test_all_quizzes_skips_a_network_error(self):
        """With --all, a connection error on one quiz's report skips that quiz instead of ending the run."""
        import requests
        import canvigator_course as cc
        course = cc.CanvigatorCourse.__new__(cc.CanvigatorCourse)
        course.canvas, course.config, course.verbose = MagicMock(), MagicMock(), False
        course.canvas_course = MagicMock()
        course.canvas_course.get_quizzes.return_value = [SimpleNamespace(title='Down'), SimpleNamespace(title='Fine')]
        good = MagicMock(published=True, n_students=5)
        with patch('canvigator_course.cq.CanvigatorQuiz', side_effect=[requests.exceptions.ConnectionError('reset'), good]):
            course.getAllQuizzesAndSubmissions()
        assert good.getAllSubmissionsAndEvents.called


# ---------------------------------------------------------------------------
# canvigator_followup tests (follow-up questions delivered as a Canvas assignment)
# ---------------------------------------------------------------------------

def _followup_quiz(data_path, students=None):
    """Return a bare quiz with tagged-question and open-ended CSVs on disk and a mocked Canvas course."""
    quiz = _bare_quiz(data_path)
    pd.DataFrame([
        {'question_id': 100, 'position': 3, 'keywords': 'recursion', 'question_name': 'Q3', 'points_possible': 1.0},
        {'question_id': 200, 'position': 5, 'keywords': 'heaps', 'question_name': 'Q5', 'points_possible': 1.0},
    ]).to_csv(data_path / 'quiz3_999_questions_w_tags_20260101.csv', index=False)
    pd.DataFrame([
        {'selected_question': 1, 'question_id': 100, 'question_mode': 'explain',
         'open_ended_question': 'Explain <base cases>.', 'keywords': 'recursion', 'original_question_text': 'orig'},
        {'selected_question': 0, 'question_id': 200, 'question_mode': 'draw',
         'open_ended_question': 'Draw a heap.', 'keywords': 'heaps', 'original_question_text': 'orig'},
    ]).to_csv(data_path / 'quiz3_999_open_ended_20260101.csv', index=False)
    quiz.canvas_course = SimpleNamespace(
        canvas_course=MagicMock(),
        students=students if students is not None else [{'id': 1, 'name': 'Ann Lee'}, {'id': 2, 'name': 'Bo Diaz'}],
    )
    return quiz


def _write_assignments_manifest(data_path, rows=None):
    """Write the follow-up assignments manifest (default: one 'explain' assignment, id 77, for question 100)."""
    import canvigator_followup as cf
    rows = rows or [{'assignment_id': 77, 'question_id': 100, 'position': 3, 'question_mode': 'explain',
                     'keywords': 'recursion', 'open_ended_question': 'Explain <base cases>.',
                     'points_possible': 2, 'html_url': 'http://canvas/a/77'}]
    pd.DataFrame(rows, columns=cf.MANIFEST_COLUMNS).to_csv(data_path / 'quiz3_999_followup_assignments.csv', index=False)


def _assignment_assessment_row(**overrides):
    """Return one unreturned assignment-based assessment row (model said pass)."""
    from canvigator_quiz import CanvigatorQuiz
    row = {c: '' for c in CanvigatorQuiz.ASSESSMENTS_COLUMNS}
    row.update({
        'student_id': 1, 'student_name': 'Ann Lee', 'question_id': 100, 'question_mode': 'explain',
        'result': 'pass', 'confidence': 'high', 'feedback': 'SECRETDRAFT good base case.',
        'transcript': 'TRANSCRIPTTEXT', 'sent_assessment': 0,
        'llm_result': 'pass', 'llm_confidence': 'high', 'llm_feedback': 'SECRETDRAFT good base case.',
        'assignment_id': 77, 'attempt': 1, 'submitted_at': '2027-02-01T10:00:00Z',
        'quiz_status': 'missed', 'media_path': '',
    })
    row.update(overrides)
    return row


class TestPromptDueAt:
    """`_promptDueAt` returns a timestamp Canvas accepts (it rejects a date alone)."""

    @pytest.mark.parametrize('typed, expected', [
        ('2026-12-10', '2026-12-10T23:59:00'),
        ('2026-12-10T17:00:00', '2026-12-10T17:00:00'),
        ('2026-12-10T17:00', '2026-12-10T17:00:00'),
        ('', None),
        ('not-a-date', None),
    ])
    def test_normalizes_input(self, typed, expected):
        """A date alone is due at 23:59:00; a datetime is normalized; blank or unparseable is no due date."""
        from canvigator_assignment import _promptDueAt
        with patch('builtins.input', return_value=typed):
            assert _promptDueAt() == expected


class TestFollowUpAssignmentPayload:
    """`_buildAssignmentPayload` restricts the submission type to what the question asks for."""

    def test_explain_accepts_only_a_media_recording(self):
        """An 'explain' question is a media-recording assignment named after the quiz and question."""
        from canvigator_followup import _buildAssignmentPayload
        payload = _buildAssignmentPayload('Quiz 3', 3, 'recursion', 'Explain <base cases>.', 'explain', 1, None, False)
        assert payload['name'] == 'Quiz 3 - Q3 Follow-Up'
        assert payload['submission_types'] == ['media_recording']
        assert 'allowed_extensions' not in payload and 'due_at' not in payload
        assert payload['published'] is False
        assert 'Explain &lt;base cases&gt;.' in payload['description']

    def test_draw_accepts_only_image_or_pdf_uploads(self):
        """A 'draw' question is an upload assignment limited to image/PDF files; the due date is passed through."""
        from canvigator_followup import _buildAssignmentPayload, DRAW_EXTENSIONS
        payload = _buildAssignmentPayload('Quiz 3', 5, 'heaps', 'Draw a heap.', 'draw', 2, '2027-02-01T23:59:00', True)
        assert payload['submission_types'] == ['online_upload']
        assert payload['allowed_extensions'] == DRAW_EXTENSIONS
        assert payload['due_at'] == '2027-02-01T23:59:00'
        assert payload['points_possible'] == 2


class TestCreateFollowUpAssignment:
    """create-follow-up-assignment creates one assignment per question and records it."""

    def _create(self, quiz, dry_run=False, confirm='y'):
        """Run the task with canned answers: 2 points, no due date, do not publish, then ``confirm``."""
        import canvigator_followup as cf
        quiz.canvas_course.canvas_course.create_assignment.return_value = SimpleNamespace(
            id=77, name='Quiz 3 - Q3 Follow-Up', html_url='http://canvas/a/77')
        with patch('builtins.input', side_effect=['2', '', 'n', confirm]):
            cf.createFollowUpAssignment(quiz, dry_run=dry_run)

    def test_creates_assignment_and_manifest_row(self, tmp_path):
        """The selected question becomes an assignment, and the manifest records its id and mode."""
        quiz = _followup_quiz(tmp_path)
        self._create(quiz)
        payload = quiz.canvas_course.canvas_course.create_assignment.call_args[0][0]
        assert payload['submission_types'] == ['media_recording']
        assert payload['points_possible'] == 2
        manifest = pd.read_csv(tmp_path / 'quiz3_999_followup_assignments.csv')
        assert manifest.iloc[0][['assignment_id', 'question_id', 'question_mode']].tolist() == [77, 100, 'explain']

    def test_second_run_for_same_question_creates_nothing(self, tmp_path, capsys):
        """A question that already has an assignment is not given another one."""
        quiz = _followup_quiz(tmp_path)
        self._create(quiz)
        import canvigator_followup as cf
        cf.createFollowUpAssignment(quiz)
        assert quiz.canvas_course.canvas_course.create_assignment.call_count == 1
        assert 'already has a follow-up assignment' in capsys.readouterr().out

    def test_dry_run_previews_without_creating(self, tmp_path, capsys):
        """--dry-run prints the assignment and touches neither Canvas nor the manifest."""
        quiz = _followup_quiz(tmp_path)
        self._create(quiz, dry_run=True)
        assert not quiz.canvas_course.canvas_course.create_assignment.called
        assert not (tmp_path / 'quiz3_999_followup_assignments.csv').exists()
        assert 'Quiz 3 - Q3 Follow-Up' in capsys.readouterr().out

    def test_declining_the_confirmation_creates_nothing(self, tmp_path, capsys):
        """The assignment is shown first, and N at the final prompt leaves Canvas and the manifest untouched."""
        quiz = _followup_quiz(tmp_path)
        self._create(quiz, confirm='')
        assert not quiz.canvas_course.canvas_course.create_assignment.called
        assert not (tmp_path / 'quiz3_999_followup_assignments.csv').exists()
        out = capsys.readouterr().out
        assert 'Quiz 3 - Q3 Follow-Up' in out and 'Not created' in out


class TestOneDeliveryMethodPerQuestion:
    """A follow-up question goes out as a Canvas message or as an assignment, never both."""

    def test_create_refuses_a_question_already_sent_as_a_message(self, tmp_path, capsys):
        """A real send manifest for the question blocks the assignment before any prompt."""
        import canvigator_followup as cf
        quiz = _followup_quiz(tmp_path)
        _write_followup_manifest(tmp_path / 'quiz3_999_followup_sent_20270101.csv',
                                 [{'student_id': 1, 'question_id': 100, 'conversation_id': 555}])
        cf.createFollowUpAssignment(quiz)
        assert not quiz.canvas_course.canvas_course.create_assignment.called
        assert 'already sent as a Canvas message' in capsys.readouterr().out

    def test_send_refuses_a_question_that_has_an_assignment(self, tmp_path, capsys):
        """send-follow-up-question stops before fetching submissions or messaging anyone."""
        quiz = _followup_quiz(tmp_path)
        _write_assignments_manifest(tmp_path)
        quiz._tryLoadRecentSubmissions = MagicMock()
        quiz.getAllSubmissionsAndEvents = MagicMock()
        quiz.sendFollowUpQuestions()
        assert not quiz._tryLoadRecentSubmissions.called and not quiz.getAllSubmissionsAndEvents.called
        assert not quiz.canvas.create_conversation.called
        assert 'already has a follow-up assignment' in capsys.readouterr().out


class TestSelectSubmissionsToAssess:
    """`_selectSubmissionsToAssess` grades each attempt once."""

    def _select(self, existing, attempt=1):
        """Run the selector for student 1 / question 100 of assignment 77 against one existing row (or none)."""
        from canvigator_followup import _selectSubmissionsToAssess
        index = {(1, 100): {'assignment_id': 77, **existing}} if existing else {}
        return _selectSubmissionsToAssess([{'student_id': 1, 'question_id': 100, 'attempt': attempt}], index, 77)

    def test_new_submission_is_assessed(self):
        """A student with no assessment yet is graded."""
        assert len(self._select(None)) == 1

    def test_same_attempt_is_not_regraded(self):
        """An attempt already assessed is kept, whether or not its feedback was returned (CSV reads attempt as float)."""
        assert self._select({'attempt': 1.0, 'sent_assessment': 0, 'result': 'pass'}) == []
        assert self._select({'attempt': 1.0, 'sent_assessment': 1, 'result': 'fail'}) == []

    def test_model_error_is_retried(self):
        """An attempt whose assessment ended in a model error is graded again."""
        assert len(self._select({'attempt': 1.0, 'sent_assessment': 0, 'result': 'error'})) == 1

    def test_newer_attempt_is_assessed(self):
        """A resubmission is graded even after feedback on the earlier attempt was returned."""
        assert len(self._select({'attempt': 1.0, 'sent_assessment': 1, 'result': 'fail'}, attempt=2)) == 1

    def test_row_from_another_assignment_does_not_count(self):
        """After an assignment is replaced, attempt 1 on the new one is graded though an old row has attempt 1."""
        assert len(self._select({'assignment_id': 55.0, 'attempt': 1.0, 'sent_assessment': 1, 'result': 'fail'})) == 1
        assert len(self._select({'assignment_id': 55.0, 'attempt': 1.0, 'sent_assessment': 0, 'result': 'pass'})) == 1

    def test_no_media_is_retried_until_the_instructor_judges_it(self):
        """A failed download is retried on the next run; a row the instructor has judged is never re-graded."""
        assert len(self._select({'attempt': 1.0, 'sent_assessment': 0, 'result': 'no_media',
                                 'instructor_result': float('nan')})) == 1
        assert self._select({'attempt': 1.0, 'sent_assessment': 0, 'result': 'no_media', 'instructor_result': 'fail'}) == []
        assert self._select({'attempt': 1.0, 'sent_assessment': 0, 'result': 'error', 'instructor_result': 'pass'}) == []


class TestQuizStatusByStudent:
    """`_quizStatusByStudent` reports each attempter's result on the original question."""

    def test_missed_and_correct_from_latest_attempt(self, tmp_path):
        """Status comes from the latest quiz attempt (the quiz report is fetched on demand); non-attempters are absent."""
        import canvigator_followup as cf
        quiz = _bare_quiz(tmp_path)
        quiz.quiz_df = None
        quiz.getQuizData = MagicMock(side_effect=lambda: setattr(quiz, 'quiz_df', pd.DataFrame()))
        quiz._ensureFreshSubmissions = lambda: None
        quiz.all_subs_by_question = pd.DataFrame([
            {'id': 1, 'attempt': 1, 'question_id': 100, 'points': 0.0},
            {'id': 1, 'attempt': 2, 'question_id': 100, 'points': 1.0},
            {'id': 2, 'attempt': 1, 'question_id': 100, 'points': 0.0},
        ])
        status = cf._quizStatusByStudent(quiz, 100, {100: {'points_possible': 1.0}})
        assert status == {1: 'correct', 2: 'missed'}
        assert quiz.getQuizData.call_count == 1


class TestAssessFollowUpAssignment:
    """assess-follow-up-assignment grades the latest attempts without showing or sending anything."""

    @pytest.mark.parametrize('published', [False, True])
    def test_no_submissions_on_an_unpublished_assignment_says_so(self, published, tmp_path, capsys):
        """With no submissions, an unpublished assignment is named as the likely reason, with its link."""
        import canvigator_followup as cf
        quiz = _followup_quiz(tmp_path)
        _write_assignments_manifest(tmp_path)
        assignment = MagicMock(published=published, html_url='http://canvas/a/77')
        assignment.name = 'Quiz 3 - Q3 Follow-Up'
        assignment.get_submissions.return_value = []
        quiz.canvas_course.canvas_course.get_assignment.return_value = assignment
        with patch('canvigator_llm.assess_replies') as llm:
            cf.assessFollowUpAssignment(quiz)
        out = capsys.readouterr().out
        assert not llm.called and 'No student submissions to assess.' in out
        if published:
            assert 'unpublished' not in out
        else:
            assert 'unpublished' in out and "students can't see it" in out and 'http://canvas/a/77' in out

    def _run(self, tmp_path, capsys, students=None, user=None, status=None, during_grading=None):
        """Assess one submitted attempt (student 1) and one never-submitted student; return (quiz, out, llm mock).

        ``user`` is the Canvas user on student 1's submission, ``status`` the
        patch for ``_quizStatusByStudent`` (default: no quiz results), and
        ``during_grading`` runs while the model is grading.
        """
        import canvigator_followup as cf
        quiz = _followup_quiz(tmp_path, students=students)
        _write_assignments_manifest(tmp_path)
        assignment = MagicMock()
        assignment.name = 'Quiz 3 - Q3 Follow-Up'
        assignment.get_submissions.return_value = [
            SimpleNamespace(user_id=1, attempt=2, workflow_state='submitted', submitted_at='2027-02-01T10:00:00Z',
                            media_comment={'url': 'http://canvas/media', 'media_type': 'audio'}, user=user),
            SimpleNamespace(user_id=2, attempt=None, workflow_state='unsubmitted', submitted_at=None),
        ]
        quiz.canvas_course.canvas_course.get_assignment.return_value = assignment
        quiz._downloadReplyMedia = MagicMock(return_value=(None, 'course/replies/ann_a2.wav'))
        llm_result = [{'student_id': 1, 'student_name': 'Ann Lee', 'question_id': 100, 'question_mode': 'explain',
                       'result': 'fail', 'confidence': 'high', 'feedback': 'Missing the base case.',
                       'transcript': 'um', 'criteria_evaluations': '', 'assessed_at': '2027-02-02T00:00:00+00:00'}]

        def grade(*args, **kwargs):
            if during_grading:
                during_grading(quiz)
            return llm_result

        with patch('canvigator_llm.assess_replies', side_effect=grade) as llm, \
                patch.object(cf, '_quizStatusByStudent', **(status or {'return_value': {}})):
            cf.assessFollowUpAssignment(quiz)
        return quiz, capsys.readouterr().out, llm

    def test_row_records_attempt_status_media_and_model_verdict(self, tmp_path, capsys):
        """The assessment row carries the assignment fields and freezes the model's verdict."""
        self._run(tmp_path, capsys)
        df = pd.read_csv(tmp_path / 'quiz3_999_followup_assessments.csv')
        assert len(df) == 1
        row = df.iloc[0]
        assert (row['assignment_id'], row['attempt'], row['sent_assessment']) == (77, 2, 0)
        assert row['quiz_status'] == 'no_attempt'
        assert row['media_path'] == 'course/replies/ann_a2.wav'
        assert (row['result'], row['llm_result'], row['llm_feedback']) == ('fail', 'fail', 'Missing the base case.')
        assert pd.isna(row['instructor_result'])

    def test_verdicts_are_hidden_and_media_is_passed_by_absolute_path(self, tmp_path, capsys):
        """The grader is told not to print verdicts, the summary gives none, and the audio path is absolute."""
        quiz, out, llm = self._run(tmp_path, capsys)
        assert llm.call_args.kwargs['show_verdicts'] is False
        assert 'fail' not in out.lower() and 'Missing the base case' not in out
        reply = llm.call_args[0][0][0]
        assert reply['audio_path'] == str(tmp_path.parent / 'course/replies/ann_a2.wav')
        assert quiz._downloadReplyMedia.call_args[0][0] == {'id': 'a2', 'media_comment': {'url': 'http://canvas/media'}}

    def test_rerun_does_not_regrade_the_same_attempt(self, tmp_path, capsys):
        """A second run with no new attempt calls the grader zero more times."""
        import canvigator_followup as cf
        quiz, _, _ = self._run(tmp_path, capsys)
        with patch('canvigator_llm.assess_replies') as llm:
            cf.assessFollowUpAssignment(quiz)
        assert not llm.called
        assert 'Nothing new to assess' in capsys.readouterr().out

    def test_submitter_missing_from_roster_is_named_from_canvas(self, tmp_path, capsys):
        """A submitter not on the roster (e.g. the Test Student) gets their Canvas name, not 'id=…'."""
        quiz, _, llm = self._run(tmp_path, capsys, students=[{'id': 2, 'name': 'Bo Diaz'}],
                                 user={'id': 1, 'name': 'Test Student'})
        assert llm.call_args[0][0][0]['student_name'] == 'Test Student'
        assignment = quiz.canvas_course.canvas_course.get_assignment.return_value
        assert assignment.get_submissions.call_args.kwargs == {'include': ['user']}

    def test_quiz_status_failure_still_saves_the_assessments(self, tmp_path, capsys):
        """When the quiz results can't be fetched, the graded rows are saved with quiz_status 'unknown'."""
        _, out, _ = self._run(tmp_path, capsys, status={'side_effect': RuntimeError('report unavailable')})
        df = pd.read_csv(tmp_path / 'quiz3_999_followup_assessments.csv')
        assert df['quiz_status'].tolist() == ['unknown']
        assert 'report unavailable' in out

    def test_feedback_returned_during_grading_is_not_overwritten(self, tmp_path, capsys):
        """A review that returns feedback while the model is grading keeps its sent flag when assess saves."""
        path = tmp_path / 'quiz3_999_followup_assessments.csv'
        from canvigator_quiz import CanvigatorQuiz
        pd.DataFrame([_assignment_assessment_row(student_id=2, student_name='Bo Diaz')],
                     columns=CanvigatorQuiz.ASSESSMENTS_COLUMNS).to_csv(path, index=False)

        def review_returns_bo(quiz):
            df = pd.read_csv(path)
            df.loc[df['student_id'] == 2, 'sent_assessment'] = 1
            df.to_csv(path, index=False)

        self._run(tmp_path, capsys, during_grading=review_returns_bo)
        df = pd.read_csv(path).set_index('student_id')
        assert df.loc[2, 'sent_assessment'] == 1
        assert df.loc[1, 'result'] == 'fail'


class TestDownloadSubmissionMedia:
    """Submissions from canvasapi carry attachments as File objects, not dicts."""

    def test_draw_attachment_from_canvasapi_is_downloaded(self, tmp_path):
        """A drawing on a real canvasapi Submission is downloaded and its path recorded."""
        import canvigator_followup as cf
        from canvasapi.submission import Submission
        data_path = tmp_path / 'course'
        replies_dir = data_path / 'replies'
        replies_dir.mkdir(parents=True)
        quiz = _bare_quiz(data_path)
        sub = Submission(MagicMock(), {'id': 5, 'user_id': 1, 'attempt': 1, 'attachments': [
            {'id': 9, 'url': 'http://canvas/files/9', 'filename': 'heap.jpg', 'display_name': 'heap.jpg',
             'content-type': 'image/jpeg'}]})
        reply = {'student_id': 1, 'student_name': 'Ann Lee', 'question_id': 200, 'question_mode': 'draw', 'attempt': 1}
        with patch('canvigator_quiz.requests.get', return_value=MagicMock(content=b'jpegbytes')) as get, \
                patch('canvigator_quiz._resizeImageInPlace'):
            cf._downloadSubmissionMedia(quiz, sub, reply, replies_dir)
        assert get.call_args[0][0] == 'http://canvas/files/9'
        assert reply['media_path'] == 'course/replies/quiz3_999_1_Ann_200_a1.jpg'
        assert (replies_dir / 'quiz3_999_1_Ann_200_a1.jpg').read_bytes() == b'jpegbytes'

    def test_audio_attachment_fallback_reads_canvasapi_files(self):
        """With no media_comment, an audio attachment on a real canvasapi Submission is found."""
        from canvasapi.submission import Submission
        from canvigator_assignment import CanvigatorAssignment
        sub = Submission(MagicMock(), {'id': 5, 'attachments': [
            {'id': 9, 'url': 'http://canvas/files/9', 'filename': 'answer.m4a', 'content-type': 'audio/mp4'}]})
        assert CanvigatorAssignment._extractAudioUrl(sub) == ('http://canvas/files/9', '.m4a')


class TestAssessRepliesShowVerdicts:
    """`assess_replies(show_verdicts=False)` keeps pass/fail off the screen."""

    def _assess(self, tmp_path, monkeypatch, capsys, **kwargs):
        """Grade one valid 'explain' reply with the model stubbed to 'pass (high)'; return stdout."""
        import canvigator_llm
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: MagicMock())
        monkeypatch.setattr(canvigator_llm, 'transcribe_audio', lambda *a, **k: 'a transcript')
        monkeypatch.setattr(canvigator_llm, 'assess_explain', lambda *a, **k: ('pass', 'high', 'Good.', {}))
        audio = tmp_path / 'a.wav'
        audio.write_bytes(b'x' * 2048)
        replies = [{'student_id': 1, 'student_name': 'Ann', 'question_id': 100, 'question_mode': 'explain',
                    'audio_path': str(audio)}]
        oe_row = {'keywords': 'k', 'open_ended_question': 'Explain', 'original_question_text': 'o',
                  'question_mode': 'explain'}
        results = canvigator_llm.assess_replies(replies, oe_row, **kwargs)
        assert results[0]['result'] == 'pass'
        return capsys.readouterr().out

    def test_default_prints_the_verdict(self, tmp_path, monkeypatch, capsys):
        """assess-replies still shows each verdict as before."""
        assert 'pass (high)' in self._assess(tmp_path, monkeypatch, capsys)

    def test_hidden_when_asked(self, tmp_path, monkeypatch, capsys):
        """With show_verdicts=False the line says only that the reply was assessed."""
        out = self._assess(tmp_path, monkeypatch, capsys, show_verdicts=False)
        assert 'pass' not in out and 'assessed' in out


class TestReviewReturnFollowUpAssignment:
    """review-return-follow-up-assignment: submission first, own verdict second, the model's assessment last."""

    def _setup(self, tmp_path, row=None, canvas_attempt=1):
        """Write the manifest and one assessment row; return (quiz, the student's mocked Canvas submission)."""
        data_path = tmp_path / 'course'
        data_path.mkdir(parents=True)
        quiz = _followup_quiz(data_path)
        _write_assignments_manifest(data_path)
        row = row or _assignment_assessment_row()
        pd.DataFrame([row], columns=quiz.ASSESSMENTS_COLUMNS).to_csv(quiz._assessmentsPath(), index=False)
        sub = MagicMock(user_id=1, attempt=canvas_attempt, workflow_state='submitted')
        assignment = MagicMock(points_possible=2)
        assignment.get_submissions.return_value = [sub]
        quiz.canvas_course.canvas_course.get_assignment.return_value = assignment
        return quiz, sub

    def _review(self, quiz, answers, capsys, dry_run=False, edited='My own feedback.'):
        """Run the review with canned prompt answers.

        Returns ``(events, saved_row)``: ``events`` is the ordered list of
        ('present',) / ('prompt', text, stdout_printed_since_last_event) tuples.
        """
        import canvigator_followup as cf
        events = []
        answers = iter(answers)

        def fake_input(prompt=''):
            events.append(('prompt', prompt, capsys.readouterr().out))
            answer = next(answers)
            if isinstance(answer, BaseException):   # simulate Ctrl-C / Ctrl-D at this prompt
                raise answer
            return answer

        with patch('builtins.input', side_effect=fake_input), \
                patch.object(cf, '_presentSubmission', side_effect=lambda *a: events.append(('present',))), \
                patch.object(cf, '_editText', return_value=edited):
            cf.reviewReturnFollowUpAssignment(quiz, dry_run=dry_run)
        return events, pd.read_csv(quiz._assessmentsPath()).iloc[0]

    def test_submission_is_presented_before_the_verdict_and_model_output_after(self, tmp_path, capsys):
        """Nothing from the model is printed until the instructor's own verdict has been read."""
        quiz, _ = self._setup(tmp_path)
        events, _ = self._review(quiz, ['p', '', 'y'], capsys)
        assert events[0] == ('present',)
        kind, prompt, printed_before = events[1]
        assert kind == 'prompt' and prompt.strip().startswith('Your verdict')
        for leaked in ('SECRETDRAFT', 'TRANSCRIPTTEXT', "model's verdict", 'high'):
            assert leaked not in printed_before
        printed_after = events[2][2]
        assert 'SECRETDRAFT' in printed_after and 'TRANSCRIPTTEXT' in printed_after and 'pass (high)' in printed_after

    def test_agreement_returns_draft_with_full_credit(self, tmp_path, capsys):
        """Agree + accept + confirm posts the draft as a comment with points_possible, and marks the row returned."""
        quiz, sub = self._setup(tmp_path)
        _, row = self._review(quiz, ['p', '', 'y'], capsys)
        kwargs = sub.edit.call_args.kwargs
        assert kwargs['submission'] == {'posted_grade': 2}
        assert 'SECRETDRAFT good base case.' in kwargs['comment']['text_comment']
        assert (row['instructor_result'], row['result'], row['sent_assessment']) == ('pass', 'pass', 1)
        assert pd.notna(row['reviewed_at']) and pd.notna(row['sent_at'])

    def test_disagreement_keeps_instructor_verdict_and_requires_new_feedback(self, tmp_path, capsys):
        """On disagreement the instructor settles the result, the draft must be rewritten, credit is still full."""
        quiz, sub = self._setup(tmp_path)
        events, row = self._review(quiz, ['f', 'f', '', 'y'], capsys)
        prompts = [e[1] for e in events if e[0] == 'prompt']
        assert 'Final result' in prompts[1] and 'press Enter to write it' in prompts[2]
        assert (row['instructor_result'], row['result'], row['llm_result']) == ('fail', 'fail', 'pass')
        assert row['feedback'] == 'My own feedback.' and row['llm_feedback'] == 'SECRETDRAFT good base case.'
        kwargs = sub.edit.call_args.kwargs
        assert kwargs['submission'] == {'posted_grade': 2}
        assert 'My own feedback.' in kwargs['comment']['text_comment']
        assert 'SECRETDRAFT' not in kwargs['comment']['text_comment']

    def test_no_usable_submission_gets_comment_but_no_grade(self, tmp_path, capsys):
        """A 'no usable submission' verdict returns the comment only — completion credit needs a real submission."""
        quiz, sub = self._setup(tmp_path)
        _, row = self._review(quiz, ['n', '', 'y'], capsys, edited='Your recording was silent; please resubmit.')
        kwargs = sub.edit.call_args.kwargs
        assert 'submission' not in kwargs
        assert 'please resubmit' in kwargs['comment']['text_comment']
        assert (row['result'], row['sent_assessment']) == ('no_media', 1)

    def test_declining_the_return_keeps_the_review(self, tmp_path, capsys):
        """Answering N at the final prompt posts nothing but saves the verdict and feedback."""
        quiz, sub = self._setup(tmp_path)
        _, row = self._review(quiz, ['p', '', 'n'], capsys)
        assert not sub.edit.called
        assert (row['instructor_result'], row['sent_assessment']) == ('pass', 0)

    def test_dry_run_saves_review_but_posts_nothing(self, tmp_path, capsys):
        """--dry-run never asks to return and never calls Canvas, but the blind verdict is saved."""
        quiz, sub = self._setup(tmp_path)
        events, row = self._review(quiz, ['p', ''], capsys, dry_run=True)
        assert not sub.edit.called
        assert (row['instructor_result'], row['sent_assessment']) == ('pass', 0)
        assert not any('Return to' in e[1] for e in events if e[0] == 'prompt')

    def test_skip_and_quit_record_nothing(self, tmp_path, capsys):
        """Skipping or quitting at the verdict prompt reveals nothing and leaves the row untouched."""
        for answer in ('s', 'q'):
            quiz, sub = self._setup(tmp_path / answer)
            events, row = self._review(quiz, [answer], capsys)
            assert pd.isna(row['instructor_result']) and not sub.edit.called
            assert 'SECRETDRAFT' not in capsys.readouterr().out

    def test_resume_uses_saved_verdict_without_asking_again(self, tmp_path, capsys):
        """A row that already has instructor_result goes straight to the reveal (replay offered, not required)."""
        quiz, sub = self._setup(tmp_path, row=_assignment_assessment_row(instructor_result='pass'))
        events, row = self._review(quiz, ['n', '', 'y'], capsys)
        assert ('present',) not in events
        assert not any(e[1].strip().startswith('Your verdict') for e in events if e[0] == 'prompt')
        assert row['sent_assessment'] == 1 and sub.edit.called

    def test_model_error_row_requires_written_feedback(self, tmp_path, capsys):
        """A row the model could not grade has no draft, so the editor opens and the instructor's text is returned."""
        blank = _assignment_assessment_row(result='error', confidence='', feedback='', transcript='',
                                           llm_result='error', llm_confidence='', llm_feedback='')
        quiz, sub = self._setup(tmp_path, row=blank)
        _, row = self._review(quiz, ['p', '', 'y'], capsys)
        assert (row['result'], row['feedback'], row['llm_result']) == ('pass', 'My own feedback.', 'error')
        assert sub.edit.call_args.kwargs['submission'] == {'posted_grade': 2}

    def test_resumed_disagreement_must_be_settled_explicitly(self, tmp_path, capsys):
        """On resume, Enter at the settle prompt asks again instead of reverting to the blind verdict."""
        resumed = _assignment_assessment_row(instructor_result='fail', result='pass', feedback='Edited by me.')
        quiz, sub = self._setup(tmp_path, row=resumed)
        events, row = self._review(quiz, ['n', '', 'p', '', 'y'], capsys)
        settle = [e[1] for e in events if e[0] == 'prompt' and 'Final result' in e[1]]
        assert len(settle) == 2
        assert (row['instructor_result'], row['result'], row['feedback']) == ('fail', 'pass', 'Edited by me.')
        assert 'Nice work!' in sub.edit.call_args.kwargs['comment']['text_comment']

    def test_comment_is_attached_to_the_reviewed_attempt(self, tmp_path, capsys):
        """The comment names the reviewed attempt, so a resubmission mid-review doesn't receive it."""
        quiz, sub = self._setup(tmp_path, row=_assignment_assessment_row(attempt=3), canvas_attempt=3)
        self._review(quiz, ['p', '', 'y'], capsys)
        assert sub.edit.call_args.kwargs['comment']['attempt'] == 3

    def test_resubmitted_attempt_is_not_reviewed(self, tmp_path, capsys):
        """A row for attempt 1 is held back when Canvas shows attempt 2, pending a new assessment."""
        quiz, sub = self._setup(tmp_path, canvas_attempt=2)
        events, _ = self._review(quiz, [], capsys)
        assert events == [] and not sub.edit.called
        assert 'Resubmitted since the last assessment' in capsys.readouterr().out

    def test_new_attempt_after_a_returned_one_is_pointed_out(self, tmp_path, capsys):
        """Attempt 1 was returned and Canvas now shows attempt 2: the review says it still needs assessing."""
        quiz, sub = self._setup(tmp_path, row=_assignment_assessment_row(sent_assessment=1, instructor_result='pass'),
                                canvas_attempt=2)
        events, _ = self._review(quiz, [], capsys)
        out = capsys.readouterr().out
        assert events == [] and not sub.edit.called
        assert "Not assessed yet — run 'assess-follow-up-assignment' first for: Ann Lee (attempt 2)" in out
        assert 'No assessed submissions are waiting for review.' in out

    def test_never_assessed_submission_is_named_from_canvas(self, tmp_path, capsys):
        """A submitter with no assessment row at all (e.g. the Test Student) is named from their Canvas user."""
        quiz, sub = self._setup(tmp_path, row=_assignment_assessment_row(sent_assessment=1))
        other = MagicMock(user_id=9, attempt=1, workflow_state='submitted', user={'id': 9, 'name': 'Test Student'})
        quiz.canvas_course.canvas_course.get_assignment.return_value.get_submissions.return_value = [sub, other]
        self._review(quiz, [], capsys)
        assert 'first for: Test Student (attempt 1)' in capsys.readouterr().out

    def test_held_back_resubmission_is_not_also_listed_as_not_assessed(self, tmp_path, capsys):
        """An unreturned row superseded by a newer attempt is reported once, as resubmitted."""
        quiz, _ = self._setup(tmp_path, canvas_attempt=2)
        self._review(quiz, [], capsys)
        out = capsys.readouterr().out
        assert 'Resubmitted since the last assessment' in out and 'Not assessed yet' not in out

    @pytest.mark.parametrize('stop', [EOFError, KeyboardInterrupt])
    def test_stop_at_the_verdict_prompt_ends_cleanly(self, stop, tmp_path, capsys):
        """Ctrl-D or Ctrl-C at the verdict prompt: no traceback, a stop note, the summary, and the stopped flag (exit 130)."""
        import canvigator_quiz as cq
        quiz, sub = self._setup(tmp_path)
        _, row = self._review(quiz, [stop()], capsys)
        out = capsys.readouterr().out
        assert 'Stopped.' in out and 'progress so far is saved' not in out   # nothing was saved yet
        assert 'Returned 0; reviewed but not returned 0; skipped 0. Nothing changed.' in out
        assert cq.SEND_STOPPED_EARLY is True
        assert pd.isna(row['instructor_result']) and not sub.edit.called

    def test_stop_at_the_settle_prompt_keeps_the_saved_verdict(self, tmp_path, capsys):
        """Ctrl-C at 'Final result' after a disagreeing verdict: the verdict is kept and the summary says it was saved."""
        import canvigator_quiz as cq
        quiz, sub = self._setup(tmp_path)
        _, row = self._review(quiz, ['f', KeyboardInterrupt()], capsys)
        out = capsys.readouterr().out
        assert 'Stopped; your progress so far is saved.' in out and 'Saved: quiz3_999_followup_assessments.csv' in out
        assert row['instructor_result'] == 'fail' and row['sent_assessment'] == 0 and not sub.edit.called
        assert cq.SEND_STOPPED_EARLY is True

    def test_stop_at_the_feedback_prompt_ends_cleanly(self, tmp_path, capsys):
        """Ctrl-D at the accept/edit prompt: verdict saved, nothing returned, no traceback."""
        quiz, sub = self._setup(tmp_path)
        _, row = self._review(quiz, ['p', EOFError()], capsys)
        assert 'Stopped; your progress so far is saved.' in capsys.readouterr().out
        assert row['instructor_result'] == 'pass' and row['sent_assessment'] == 0 and not sub.edit.called

    def test_stop_during_the_canvas_return_warns_to_check_canvas(self, tmp_path, capsys):
        """A stop while the comment is being posted: the row stays unreturned and the instructor is told to check Canvas."""
        import canvigator_quiz as cq
        quiz, sub = self._setup(tmp_path)
        sub.edit.side_effect = KeyboardInterrupt()
        _, row = self._review(quiz, ['p', '', 'y'], capsys)
        out = capsys.readouterr().out
        assert 'Stopped while returning to Ann Lee' in out and 'check Canvas before re-running' in out
        assert row['sent_assessment'] == 0 and cq.SEND_STOPPED_EARLY is True

    def test_stop_right_after_canvas_accepted_the_comment_warns_to_check_canvas(self, tmp_path, capsys):
        """A stop after the post succeeded but before the row is marked returned also gets the check-Canvas warning."""
        import builtins
        quiz, sub = self._setup(tmp_path)
        real_print = builtins.print

        def print_interrupted_at_returned(*args, **kwargs):
            if 'Returned to Ann Lee.' in ' '.join(str(a) for a in args):
                raise KeyboardInterrupt()
            real_print(*args, **kwargs)

        with patch('builtins.print', print_interrupted_at_returned):
            _, row = self._review(quiz, ['p', '', 'y'], capsys)
        out = capsys.readouterr().out
        assert sub.edit.called and row['sent_assessment'] == 0
        assert 'Stopped while returning to Ann Lee' in out and 'check Canvas before re-running' in out

    def test_a_stop_ends_the_review_instead_of_moving_on(self, tmp_path, capsys):
        """With two submissions waiting, Ctrl-C at the first verdict prompt never presents the second."""
        quiz, sub = self._setup(tmp_path)
        second = _assignment_assessment_row(student_id=2, student_name='Bo Diaz')
        pd.DataFrame([_assignment_assessment_row(), second], columns=quiz.ASSESSMENTS_COLUMNS).to_csv(
            quiz._assessmentsPath(), index=False)
        sub2 = MagicMock(user_id=2, attempt=1, workflow_state='submitted')
        quiz.canvas_course.canvas_course.get_assignment.return_value.get_submissions.return_value = [sub, sub2]
        events, _ = self._review(quiz, [KeyboardInterrupt()], capsys)
        assert events.count(('present',)) == 1
        assert len([e for e in events if e[0] == 'prompt']) == 1
        assert 'Bo Diaz' not in capsys.readouterr().out

    def test_quitting_before_any_change_does_not_say_saved(self, tmp_path, capsys):
        """[q] at the first verdict changes nothing, so the closing line doesn't claim a save."""
        quiz, _ = self._setup(tmp_path)
        events, _ = self._review(quiz, ['q'], capsys)
        out = capsys.readouterr().out
        assert 'Saved:' not in out and 'Nothing changed' in out

    def test_a_reviewed_submission_still_reports_the_save(self, tmp_path, capsys):
        """After a verdict is recorded, the closing line names the saved file."""
        quiz, _ = self._setup(tmp_path)
        self._review(quiz, ['p', '', 'y'], capsys)
        assert 'Saved: quiz3_999_followup_assessments.csv' in capsys.readouterr().out

    def test_message_based_rows_are_left_alone(self, tmp_path, capsys):
        """An unsent row from the message-based chain (no assignment_id) is not offered for review."""
        quiz, sub = self._setup(tmp_path, row=_assignment_assessment_row(assignment_id='', attempt='', conversation_id=5))
        events, _ = self._review(quiz, [], capsys)
        assert events == [] and not sub.edit.called


class TestReviewPrompts:
    """The settle and feedback prompts act only on answers they recognize."""

    def test_settle_prompt_honors_typed_words_and_reprompts_on_anything_else(self):
        """Typing 'fail' records fail; Enter or junk asks again."""
        import canvigator_followup as cf
        with patch('builtins.input', side_effect=['fail']):
            assert cf._reconcileResult('pass', 'fail') == 'fail'
        with patch('builtins.input', side_effect=['', 'x', 'p']) as prompt:
            assert cf._reconcileResult('fail', 'pass') == 'pass'
        assert prompt.call_count == 3

    def test_settle_prompt_is_skipped_without_a_pass_fail_disagreement(self):
        """Agreement, or a 'no usable submission' verdict, needs no settling."""
        import canvigator_followup as cf
        with patch('builtins.input') as prompt:
            assert cf._reconcileResult('pass', 'pass') == 'pass'
            assert cf._reconcileResult('no_media', 'pass') == 'no_media'
        assert not prompt.called

    def test_feedback_prompt_edit_word_opens_the_editor(self):
        """Typing 'edit' opens the editor; junk asks again rather than accepting the draft."""
        import canvigator_followup as cf
        row = {'feedback': 'Draft.', 'llm_feedback': 'Draft.', 'llm_result': 'pass'}
        with patch('builtins.input', side_effect=['edit']), patch.object(cf, '_editText', return_value='Mine.'):
            assert cf._chooseFeedback(row, 'pass') == 'Mine.'
        with patch('builtins.input', side_effect=['?', 'a']) as prompt:
            assert cf._chooseFeedback(row, 'pass') == 'Draft.'
        assert prompt.call_count == 2


class TestPresentSubmission:
    """`_presentSubmission` plays audio, opens drawings, and falls back to Canvas when no file exists."""

    def test_audio_is_played_and_drawing_is_opened(self, tmp_path):
        """'explain' goes to the player; 'draw' opens the viewer and waits for Enter."""
        import canvigator_followup as cf
        media = tmp_path / 'm.bin'
        media.write_bytes(b'x')
        with patch.object(cf, '_playAudio') as play, patch.object(cf, '_openWithSystemViewer') as view, \
                patch('builtins.input', return_value='') as prompt:
            cf._presentSubmission(str(media), 'explain', 'http://canvas/sub')
            assert play.called and not view.called and not prompt.called
            cf._presentSubmission(str(media), 'draw', 'http://canvas/sub')
            assert view.called and prompt.called

    def test_missing_file_points_at_canvas(self, tmp_path, capsys):
        """With no downloaded file the instructor is sent to the submission on Canvas."""
        import canvigator_followup as cf
        with patch.object(cf, '_playAudio') as play, patch('builtins.input', return_value=''):
            cf._presentSubmission('', 'explain', 'http://canvas/sub')
        assert not play.called
        assert 'http://canvas/sub' in capsys.readouterr().out

    def test_ctrl_c_stops_playback_not_the_task(self):
        """A KeyboardInterrupt during playback is swallowed so the review continues."""
        import canvigator_followup as cf
        with patch.object(cf.shutil, 'which', return_value='/usr/bin/afplay'), \
                patch.object(cf.subprocess, 'run', side_effect=KeyboardInterrupt):
            cf._playAudio('/tmp/a.wav')


class TestSendAssessmentsIgnoresAssignmentRows:
    """send-follow-up-assessments leaves assignment-based rows to review-return-follow-up-assignment."""

    def test_assignment_row_is_not_collected(self, tmp_path):
        """Only the message-based row is collected for sending."""
        quiz = _bare_quiz(tmp_path)
        df = pd.DataFrame([
            _assignment_assessment_row(),
            _assignment_assessment_row(student_id=2, assignment_id='', attempt='', conversation_id=555),
        ])
        to_send = quiz._collectAssessmentsToSend(df, {})
        assert [(convo_id, row['student_id']) for _, convo_id, row in to_send] == [(555, 2)]


class TestAnonExportDropsMediaPath:
    """export-anon-data drops the assignment flow's media_path (its filename embeds the student's id and name)."""

    def test_media_path_is_an_identifier_column(self):
        """media_path is removed alongside attachment_path / audio_path."""
        from canvigator_course import _IDENTIFIER_DROP_COLUMNS
        assert 'media_path' in _IDENTIFIER_DROP_COLUMNS


# ---------------------------------------------------------------------------
# Student-safety fixes: leftover CLI args, sends recorded on interrupt,
# glob-safe manifest lookup, award-bonus confirmation
# ---------------------------------------------------------------------------

def _run_cli_no_canvas(*args):
    """Run canvigator.py with empty Canvas credentials; return (rc, stdout + stderr)."""
    import os
    import sys
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'PYTHONPATH', 'PYTHONHOME') if k in os.environ}
    env['CANVAS_URL'] = ''
    env['CANVAS_TOKEN'] = ''
    result = subprocess.run([sys.executable, 'canvigator.py', *args], capture_output=True, text=True,
                            cwd=Path(__file__).parent, env=env, timeout=15)
    return result.returncode, result.stdout + result.stderr


class TestLeftoverCliArguments:
    """A mistyped flag must stop the run instead of being ignored (e.g. a real award-bonus)."""

    @pytest.mark.parametrize('typo', ['--dryrun', '-D', '--dry_run', 'extra'])
    def test_mistyped_flag_after_task_is_rejected(self, typo):
        """`award-bonus --dryrun` exits with an error naming the argument, before touching Canvas."""
        rc, out = _run_cli_no_canvas('award-bonus', typo)
        assert rc != 0
        assert 'Unrecognized argument' in out and typo in out
        assert 'CANVAS_URL' not in out

    @pytest.mark.parametrize('args', [('award-bonus', '-d', '-d'), ('--dry-run', 'award-bonus', '-d'),
                                      ('get-quiz-questions', '--tag', '-t')])
    def test_repeated_on_off_flag_is_accepted(self, args):
        """Typing the same on/off flag twice is harmless: it reaches the Canvas check, not 'Unrecognized argument'."""
        rc, out = _run_cli_no_canvas(*args)
        assert 'Unrecognized argument' not in out
        assert 'CANVAS_URL' in out

    @pytest.mark.parametrize('flag, values', [
        ('--crn', ('--crn', '11111', '--crn', '22222')),
        ('--crn', ('-c', '11111', '--crn', '22222')),
        ('--consent', ('--consent', 'a.csv', '--consent', 'b.csv')),
        ('--months', ('--months', '3', '-m', '4')),
        ('--reply-window-days', ('-w', '5', '--reply-window-days', '6')),
        ('--days', ('--days', '7', '-n', '8')),
    ])
    def test_repeated_value_flag_is_named(self, flag, values):
        """Two values could conflict, so the run stops and says which flag was repeated (not 'Unrecognized')."""
        rc, out = _run_cli_no_canvas('award-bonus', *values)
        assert rc == 1
        assert f'{flag} was given more than once' in out
        assert 'Unrecognized argument' not in out
        assert 'CANVAS_URL' not in out

    def test_help_still_wins_over_a_repeated_value_flag(self):
        """`<task> --help` shows help even with a repeated value flag."""
        rc, out = _run_cli_no_canvas('award-bonus', '--crn', '11111', '--crn', '22222', '--help')
        assert rc == 0
        assert 'given more than once' not in out

    def test_valid_flags_still_reach_the_canvas_check(self):
        """A correct `--dry-run` in either position is accepted (it then needs Canvas credentials)."""
        for args in (('award-bonus', '--dry-run'), ('--dry-run', 'award-bonus')):
            rc, out = _run_cli_no_canvas(*args)
            assert 'Unrecognized argument' not in out
            assert 'CANVAS_URL' in out

    @pytest.mark.parametrize('task', ['create-quiz', 'create-media-recording-assignment'])
    def test_dry_run_rejected_for_tasks_that_would_create_for_real(self, task):
        """These tasks have no dry run, so `-d` must not be silently ignored."""
        rc, out = _run_cli_no_canvas(task, '--dry-run')
        assert rc != 0
        assert 'does not support --dry-run' in out
        assert 'CANVAS_URL' not in out


class TestSendsRecordedOnInterrupt:
    """Stopping mid-send (Ctrl-C / EOF) must keep the record of what was already sent."""

    @pytest.mark.parametrize('stop', [KeyboardInterrupt, EOFError])
    def test_interactive_send_returns_what_was_sent(self, stop, capsys):
        """After 'y' then an interrupt, the one sent message is returned (so callers save it)."""
        from canvigator_quiz import _interactiveSend
        canvas = MagicMock()
        canvas.create_conversation.return_value = [SimpleNamespace(id=501)]
        messages = [(11, 'Ann Lee', 'm1', 'missed'), (12, 'Bo Diaz', 'm2', 'missed'), (13, 'Cy Park', 'm3', 'correct')]
        with patch('builtins.input', side_effect=['y', stop()]):
            sent = _interactiveSend(canvas, messages, 'subj', 'hdr')
        assert [m[0] for m in sent] == [11]
        assert canvas.create_conversation.call_count == 1
        assert 'Stopped early' in capsys.readouterr().out

    def test_follow_up_manifest_saved_after_interrupt(self, tmp_path):
        """The follow-up send path writes a manifest for the students sent before the interrupt."""
        quiz = _bare_quiz(tmp_path)
        quiz.canvas.create_conversation.return_value = [SimpleNamespace(id=501)]
        messages = [(11, 'Ann Lee', 'm1', 'missed'), (12, 'Bo Diaz', 'm2', 'missed')]
        with patch('builtins.input', side_effect=['y', KeyboardInterrupt()]):
            sent = quiz._interactiveSend(messages, 'subj', 'Quiz 3', 5)
        quiz._saveFollowUpManifest(sent, 100, 'explain', 'subj', False,
                                   status_by_student={11: 'missed', 12: 'missed'}, open_ended_question='q')
        files = list(tmp_path.glob('quiz3_999_followup_sent_*.csv'))
        assert len(files) == 1
        assert pd.read_csv(files[0])['student_id'].tolist() == [11]

    @pytest.mark.parametrize('stop', [KeyboardInterrupt, EOFError])
    def test_feedback_send_saves_rows_sent_before_interrupt(self, stop, tmp_path, capsys):
        """send-follow-up-assessments writes sent_assessment=1 for rows sent before Ctrl-C / Ctrl-D, and flags the stop."""
        import canvigator_quiz as cq
        quiz = _bare_quiz(tmp_path)
        cols = quiz.ASSESSMENTS_COLUMNS
        rows = [{c: '' for c in cols} for _ in range(3)]
        for i, r in enumerate(rows):
            r.update(student_id=11 + i, student_name=f'S{i}', question_id=100, result='pass',
                     feedback=f'Nice work {i}', sent_assessment=0)
        pd.DataFrame(rows, columns=cols).to_csv(quiz._assessmentsPath(), index=False)
        quiz._buildConversationLookup = lambda: {}
        quiz._collectAssessmentsToSend = lambda df, lookup: [(i, 511 + i, df.iloc[i]) for i in range(3)]
        with patch('builtins.input', side_effect=['y', stop()]):
            quiz.sendFollowUpAssessments()
        saved = pd.read_csv(quiz._assessmentsPath())
        assert saved['sent_assessment'].tolist() == [1, 0, 0]
        out = capsys.readouterr().out
        assert out.count('Stopped early') == 1   # one notice, after the record is saved
        assert 'Stopped early. Sent 1 feedback message(s); updated' in out
        assert 'Stopped while sending' not in out   # stopped at a prompt: nothing was in flight
        assert cq.SEND_STOPPED_EARLY is True

    def test_feedback_send_without_a_stop_leaves_the_flag_clear(self, tmp_path):
        """Answering every prompt (here: skip all) is a normal finish, not a stop."""
        import canvigator_quiz as cq
        quiz = _bare_quiz(tmp_path)
        cols = quiz.ASSESSMENTS_COLUMNS
        rows = [{c: '' for c in cols} for _ in range(2)]
        for i, r in enumerate(rows):
            r.update(student_id=11 + i, student_name=f'S{i}', question_id=100, result='pass',
                     feedback=f'Nice work {i}', sent_assessment=0)
        pd.DataFrame(rows, columns=cols).to_csv(quiz._assessmentsPath(), index=False)
        quiz._buildConversationLookup = lambda: {}
        quiz._collectAssessmentsToSend = lambda df, lookup: [(i, 511 + i, df.iloc[i]) for i in range(2)]
        with patch('builtins.input', return_value='n'):
            quiz.sendFollowUpAssessments()
        assert cq.SEND_STOPPED_EARLY is False


class TestSendTasksKeepRecordsAfterStop:
    """Each real send task keeps its record after a Ctrl-C / Ctrl-D (Canvas faked; the task code is real)."""

    STUDENTS = [{'id': 11, 'name': 'Ann Lee'}, {'id': 12, 'name': 'Bo Diaz'}, {'id': 13, 'name': 'Cy Park'}]

    def _quiz(self, tmp_path):
        quiz = _bare_quiz(tmp_path)
        quiz.canvas.create_conversation.return_value = [SimpleNamespace(id=501)]
        quiz.canvas_course = SimpleNamespace(students=self.STUDENTS,
                                             canvas_course=SimpleNamespace(course_code='CSI-1000-001-12345'))
        quiz._tryLoadRecentSubmissions = lambda: True
        quiz.all_subs_by_question = pd.DataFrame({'student_id': [11, 12, 13]})
        quiz.all_subs_and_events = pd.DataFrame()
        return quiz

    @staticmethod
    def _sent_to(canvas):
        return [int(c.args[0][0]) for c in canvas.create_conversation.call_args_list]

    @pytest.mark.parametrize('stop', [KeyboardInterrupt, EOFError])
    def test_quiz_reminder_log_kept_after_stop(self, stop, tmp_path):
        """send-quiz-reminder: send to the first student, stop -> the reminder log lists that student."""
        import canvigator_quiz as cq
        quiz = self._quiz(tmp_path)
        quiz._loadQuestionInfo = lambda: {}
        quiz._buildQuizScores = lambda: {}
        quiz._classifyStudentForQuiz = lambda *a, **k: ('no attempt', None)
        with patch('builtins.input', side_effect=['y', stop()]):
            quiz.sendQuizReminders()
        files = [f for f in tmp_path.glob('quiz3_999_reminder_sent_*.csv') if 'dryrun' not in f.name]
        assert len(files) == 1
        assert pd.read_csv(files[0])['student_id'].tolist() == [11]
        assert cq.SEND_STOPPED_EARLY is True

    @pytest.mark.parametrize('stop', [KeyboardInterrupt, EOFError])
    def test_all_quiz_reminder_log_kept_after_stop(self, stop, tmp_path, monkeypatch):
        """send-quiz-reminder --all: send to the first student, stop -> the course reminder log lists that student."""
        import canvigator_course
        import canvigator_quiz as cq
        from canvigator_course import CanvigatorCourse
        monkeypatch.setattr(canvigator_course.cu, 'is_quiz_open_for_reminder', lambda q: True)
        q = SimpleNamespace(id=999, title='Quiz 3', points_possible=5, due_at='2099-01-01T00:00:00Z')
        per_quiz = SimpleNamespace(_tryLoadRecentSubmissions=lambda: True, all_subs_by_question=pd.DataFrame(),
                                   all_subs_and_events=pd.DataFrame(), _buildQuizScores=lambda: {},
                                   _classifyStudentForQuiz=lambda *a, **k: ('no attempt', None))
        course = CanvigatorCourse.__new__(CanvigatorCourse)
        course.canvas = MagicMock()
        course.canvas.create_conversation.return_value = [SimpleNamespace(id=501)]
        course.canvas_course = SimpleNamespace(get_quizzes=lambda: [q], course_code='CSI-1000-001-12345')
        course.config = SimpleNamespace(data_path=tmp_path)
        course.students = self.STUDENTS
        course._loadQuizForReminder = lambda quiz: (per_quiz, {})
        with patch('builtins.input', side_effect=['y', stop()]):
            course.sendAllQuizReminders()
        files = [f for f in tmp_path.glob('course_reminder_sent_*.csv') if 'dryrun' not in f.name]
        assert len(files) == 1
        assert pd.read_csv(files[0])['student_id'].tolist() == [11]
        assert cq.SEND_STOPPED_EARLY is True

    def test_follow_up_question_record_kept_and_rerun_skips_sent_student(self, tmp_path):
        """send-follow-up-question: send to the first student, stop; a re-run then messages only the other two."""
        import canvigator_quiz as cq
        quiz = self._quiz(tmp_path)
        quiz._loadQuestionInfo = lambda: {100: {'position': 2, 'keywords': 'water'}}
        quiz._loadOpenEndedQuestions = lambda: {100: {'question_mode': 'explain', 'open_ended_question': 'Explain it.'}}
        quiz._classifyStudentsByQuestionResult = lambda qid, df, info: {11: 'missed', 12: 'correct', 13: 'missed'}
        with patch('builtins.input', side_effect=['y', KeyboardInterrupt()]):
            quiz.sendFollowUpQuestions()
        files = list(tmp_path.glob('quiz3_999_followup_sent_*.csv'))
        assert len(files) == 1
        assert pd.read_csv(files[0])['student_id'].tolist() == [11]
        assert cq.SEND_STOPPED_EARLY is True
        assert self._sent_to(quiz.canvas) == [11]

        quiz.canvas.create_conversation.reset_mock()
        # Each send now gets its own conversation id, so the record can be checked student by student.
        quiz.canvas.create_conversation.side_effect = lambda ids, *a, **k: [SimpleNamespace(id=500 + int(ids[0]))]
        with patch('builtins.input', return_value='y'):
            quiz.sendFollowUpQuestions()
        assert self._sent_to(quiz.canvas) == [12, 13]
        record = pd.read_csv(files[0])   # same day: the re-run appends to the first run's record
        assert record['student_id'].tolist() == [11, 12, 13]
        assert record['conversation_id'].tolist() == [501, 512, 513]


class TestManifestLookupWithSpecialTitles:
    """Quiz titles with glob characters or '/' must not break the already-sent records."""

    def _quiz(self, tmp_path, prefix):
        quiz = _bare_quiz(tmp_path)
        quiz.config.quiz_prefix = prefix
        _write_followup_manifest(tmp_path / f"{prefix}999_followup_sent_20270201.csv", [
            (1, 'Ann Lee', 100, 'explain', 501, 's', '2027-02-01T10:00:00+00:00'),
        ])
        return quiz

    def test_brackets_in_title_still_find_manifest(self, tmp_path):
        """A title like 'Quiz 4 [Ch. 5]' still finds the manifest, so already-sent students are skipped."""
        quiz = self._quiz(tmp_path, 'quiz4_[ch._5]_')
        assert quiz._loadFollowUpManifest()['student_id'].tolist() == [1]
        assert quiz._dropStudentsAlreadySent({1: 'missed', 2: 'correct'}, 100) == {2: 'correct'}

    def test_brackets_in_title_still_find_conversations(self, tmp_path):
        """The conversation lookup used to send feedback finds the thread too."""
        quiz = self._quiz(tmp_path, 'quiz4_[ch._5]_')
        assert quiz._buildConversationLookup()

    @pytest.mark.parametrize('title, expected', [
        ('Quiz 3', 'quiz3'),
        ('Quiz 3: Loops [Ch. 4]', 'quiz3:_loops_[ch._4]'),
        ('Quiz 5 I/O', 'quiz5_i-o'),
        ('Quiz 6 A\\B', 'quiz6_a\\b'),
    ])
    def test_quiz_name_from_title(self, title, expected):
        """Only '/' changes (it could never be saved); every other title keeps its existing file prefix."""
        from canvigator_quiz import _quizNameFromTitle
        assert _quizNameFromTitle(title) == expected


class TestAwardBonusConfirmation:
    """A live award-bonus run shows what it will do and asks first; Enter cancels."""

    def _quiz(self, tmp_path):
        quiz = _bare_quiz(tmp_path)
        quiz.canvas_quiz = SimpleNamespace(id=999, title='Quiz 3', points_possible=5, assignment_id=5)
        sub = MagicMock(user_id=11, score=3.0, attempt=1, started_at='s', finished_at='f', time_spent=60)
        quiz.canvas_quiz.get_submissions = lambda: [sub]
        quiz.canvas_course = SimpleNamespace(canvas_course=MagicMock())
        quiz.df_paired_students = pd.DataFrame({'id': [11], 'bonus': [1.0]})
        quiz.df_retake_students = None
        quiz.quiz_df = pd.DataFrame({'name': ['Ann Lee'], 'id': [11], 'n_correct': [3], 'n_incorrect': [1], 'score': [3.0]})
        quiz._loadAllSubmissions = lambda: pd.DataFrame({'id': [11], 'score': [3.0], 'attempt': [1]})
        return quiz, sub

    @pytest.mark.parametrize('answer', ['', 'n', 'yes'])
    def test_anything_but_y_cancels(self, tmp_path, answer, capsys):
        """Enter, 'n' or 'yes' -> nothing is sent to Canvas."""
        quiz, sub = self._quiz(tmp_path)
        with patch('builtins.input', return_value=answer):
            quiz.awardBonusPoints(dry_run=False)
        sub.update_score_and_comments.assert_not_called()
        out = capsys.readouterr().out
        assert '1 student' in out and 'replaces' in out
        assert 'Cancelled' in out
        assert list(tmp_path.glob('*_scores_w_bonus*.csv')) == []   # a cancelled run writes no scores CSV

    def test_summary_counts_only_students_getting_a_bonus(self, tmp_path, capsys):
        """Three students, two with a bonus (1.0 and 0.5) -> '2 student(s), 1.5 points', not 3 students."""
        quiz, sub = self._quiz(tmp_path)
        quiz.df_paired_students = pd.DataFrame({'id': [11, 12], 'bonus': [1.0, 0.5]})
        quiz.quiz_df = pd.DataFrame({'name': ['Ann Lee', 'Bo Diaz', 'Cy Park'], 'id': [11, 12, 13],
                                     'n_correct': [3, 2, 4], 'n_incorrect': [1, 2, 0], 'score': [3.0, 2.0, 4.0]})
        quiz._loadAllSubmissions = lambda: pd.DataFrame({'id': [11, 12, 13], 'score': [3.0, 2.0, 4.0], 'attempt': [1, 1, 1]})
        quiz.canvas_quiz.get_submissions = lambda: [
            MagicMock(user_id=i, score=sc, attempt=1, started_at='s', finished_at='f', time_spent=60)
            for i, sc in ((11, 3.0), (12, 2.0), (13, 4.0))]
        with patch('builtins.input', return_value=''):
            quiz.awardBonusPoints(dry_run=False)
        out = capsys.readouterr().out
        assert '2 student(s), 1.5 points in total' in out

    def test_summary_counts_only_bonus_students_with_a_canvas_submission(self, tmp_path, capsys):
        """Bonus for 11 (1.0) and 12 (0.5), but Canvas has no submission for 12 -> '1 student(s), 1 point', 12 named."""
        quiz, sub = self._quiz(tmp_path)
        quiz.df_paired_students = pd.DataFrame({'id': [11, 12], 'bonus': [1.0, 0.5]})
        quiz.quiz_df = pd.DataFrame({'name': ['Ann Lee', 'Bo Diaz'], 'id': [11, 12],
                                     'n_correct': [3, 2], 'n_incorrect': [1, 2], 'score': [3.0, 2.0]})
        quiz._loadAllSubmissions = lambda: pd.DataFrame({'id': [11, 12], 'score': [3.0, 2.0], 'attempt': [1, 1]})
        with patch('builtins.input', return_value='y'):
            quiz.awardBonusPoints(dry_run=False)
        out = capsys.readouterr().out
        assert '1 student(s), 1 point in total' in out
        assert 'Bo Diaz' in out and 'no Canvas submission' in out
        sub.update_score_and_comments.assert_called_once()
        assert 'Awarded bonus points to 1 student(s) on Canvas.' in out   # Bo isn't counted as awarded

    def test_no_prompt_when_no_bonus_student_has_a_submission(self, tmp_path, capsys):
        """The only bonus student has no Canvas submission -> named, nothing asked, nothing awarded."""
        quiz, sub = self._quiz(tmp_path)
        quiz.df_paired_students = pd.DataFrame({'id': [12], 'bonus': [0.5]})
        quiz.quiz_df = pd.DataFrame({'name': ['Ann Lee', 'Bo Diaz'], 'id': [11, 12],
                                     'n_correct': [3, 2], 'n_incorrect': [1, 2], 'score': [3.0, 2.0]})
        quiz._loadAllSubmissions = lambda: pd.DataFrame({'id': [11, 12], 'score': [3.0, 2.0], 'attempt': [1, 1]})
        with patch('builtins.input', side_effect=AssertionError('should not prompt')):
            quiz.awardBonusPoints(dry_run=False)
        out = capsys.readouterr().out
        assert 'Bo Diaz' in out and 'Awarded bonus points to 0 student(s)' in out
        sub.update_score_and_comments.assert_not_called()

    def test_submission_from_a_student_not_in_the_report_is_skipped(self, tmp_path):
        """A Canvas submission whose user isn't in the quiz report (e.g. the Test Student) doesn't crash the run."""
        quiz, sub = self._quiz(tmp_path)
        stranger = MagicMock(user_id=99, score=1.0, attempt=1, started_at='s', finished_at='f', time_spent=60)
        quiz.canvas_quiz.get_submissions = lambda: [stranger, sub]
        with patch('builtins.input', return_value='y'):
            quiz.awardBonusPoints(dry_run=False)
        sub.update_score_and_comments.assert_called_once_with(quiz_submissions=[{'attempt': 1, 'fudge_points': 1.0}])
        stranger.update_score_and_comments.assert_not_called()
        assert len(list(tmp_path.glob('*_scores_w_bonus_*.csv'))) == 1

    @staticmethod
    def _note(out):
        """Return only the 'Note:' line, so nothing else printed (e.g. the temp path of the scores CSV) can match."""
        return next((line for line in out.splitlines() if line.startswith('Note:')), '')

    NOTE = 'Note: {} student(s) earned a bonus but have no Canvas submission, so none is awarded: '

    def test_qualifier_gone_from_the_report_and_from_canvas_is_listed(self, tmp_path, capsys):
        """Saved attempts qualify 105 (retake) and 4000008 (partner); neither is in the fresh report or on Canvas -> both listed."""
        quiz, sub = self._quiz(tmp_path)
        quiz.df_paired_students = pd.DataFrame({'id': [11, 12, 4000008], 'bonus': [1.0, 0.5, 0.5]})
        quiz.df_retake_students = pd.DataFrame({'id': [105], 'retake_bonus': [0.75]})
        quiz.quiz_df = pd.DataFrame({'name': ['Ann Lee', 'Bo Diaz'], 'id': [11, 12],
                                     'n_correct': [3, 2], 'n_incorrect': [1, 2], 'score': [3.0, 2.0]})
        # As the real attempts data: every row carries the name the student had in the report when it was fetched.
        quiz._loadAllSubmissions = lambda: pd.DataFrame({'name': ['Ann Lee', 'Bo Diaz', 'Cy Park', 'Dee Ray'], 'id': [11, 12, 4000008, 105],
                                                         'score': [3.0, 2.0, 4.0, 1.0], 'attempt': [1, 1, 1, 1]})
        with patch('builtins.input', return_value='y'):
            quiz.awardBonusPoints(dry_run=False)
        out = capsys.readouterr().out
        # Bo is in the report (listed as before); the two who left it follow in id order, by their saved names.
        assert self._note(out) == self.NOTE.format(3) + ('Bo Diaz (id: 12), Dee Ray (id: 105, not in the quiz report), '
                                                         'Cy Park (id: 4000008, not in the quiz report)')
        assert '1 student(s), 1 point in total' in out   # the confirmation still counts only Ann, who can be awarded
        sub.update_score_and_comments.assert_called_once()
        assert 'Awarded bonus points to 1 student(s) on Canvas.' in out

    @pytest.mark.parametrize('attempts', [
        {'name': ['Ann Lee', float('nan')], 'id': [11, 99], 'score': [3.0, 4.0], 'attempt': [1, 1]},   # the saved name is blank
        {'id': [11, 99], 'score': [3.0, 4.0], 'attempt': [1, 1]},                                      # no name column at all
    ])
    def test_gone_qualifier_without_a_saved_name_is_listed_by_id(self, attempts, tmp_path, capsys):
        """No usable name for 99 in the attempts data -> the id alone (not 'nan')."""
        quiz, sub = self._quiz(tmp_path)
        quiz.df_paired_students = pd.DataFrame({'id': [11, 99], 'bonus': [1.0, 0.5]})
        quiz._loadAllSubmissions = lambda: pd.DataFrame(attempts)
        quiz.awardBonusPoints(dry_run=True)
        assert self._note(capsys.readouterr().out) == self.NOTE.format(1) + 'id: 99 (not in the quiz report)'

    def test_qualifier_in_both_detections_is_listed_once_and_a_zero_bonus_not_at_all(self, tmp_path, capsys):
        """99 earned a partner and a retake bonus -> one entry; 97's bonus is 0 -> no entry."""
        quiz, sub = self._quiz(tmp_path)
        quiz.df_paired_students = pd.DataFrame({'id': [11, 97, 99], 'bonus': [1.0, 0.0, 0.5]})
        quiz.df_retake_students = pd.DataFrame({'id': [99], 'retake_bonus': [0.75]})
        quiz.awardBonusPoints(dry_run=True)
        assert self._note(capsys.readouterr().out) == self.NOTE.format(1) + 'id: 99 (not in the quiz report)'

    def test_retake_only_run_lists_a_gone_retaker(self, tmp_path, capsys):
        """award-bonus-retake-only never runs partner detection (no partner frame): a gone retake qualifier is still listed."""
        quiz, sub = self._quiz(tmp_path)
        del quiz.df_paired_students
        quiz.df_retake_students = pd.DataFrame({'id': [11, 98], 'retake_bonus': [0.75, 0.75]})
        quiz.awardBonusPoints(dry_run=True)
        assert self._note(capsys.readouterr().out) == self.NOTE.format(1) + 'id: 98 (not in the quiz report)'

    def test_qualifier_with_a_canvas_submission_is_not_listed_as_having_none(self, tmp_path, capsys):
        """99 qualified and left the report, but Canvas still lists a submission -> not in the 'no Canvas submission' note."""
        quiz, sub = self._quiz(tmp_path)
        quiz.df_paired_students = pd.DataFrame({'id': [11, 99], 'bonus': [1.0, 0.5]})
        other = MagicMock(user_id=99, score=1.0, attempt=1, started_at='s', finished_at='f', time_spent=60)
        quiz.canvas_quiz.get_submissions = lambda: [other, sub]
        quiz.awardBonusPoints(dry_run=True)
        assert 'have no Canvas submission' not in capsys.readouterr().out

    def test_no_note_when_every_qualifier_has_a_submission(self, tmp_path, capsys):
        """The usual case (a guard, unchanged by the fix): the one qualifier is in the report and on Canvas -> no note."""
        quiz, sub = self._quiz(tmp_path)
        quiz.awardBonusPoints(dry_run=True)
        assert 'earned a bonus but' not in capsys.readouterr().out

    @pytest.mark.parametrize('stop', [EOFError, KeyboardInterrupt])
    def test_closed_input_or_ctrl_c_at_the_prompt_cancels(self, tmp_path, stop, capsys):
        """Ctrl-D (closed input) or Ctrl-C at the [y/N] prompt -> 'Cancelled', nothing on Canvas, no scores CSV."""
        quiz, sub = self._quiz(tmp_path)
        with patch('builtins.input', side_effect=stop()):
            quiz.awardBonusPoints(dry_run=False)
        sub.update_score_and_comments.assert_not_called()
        assert 'Cancelled' in capsys.readouterr().out
        assert list(tmp_path.glob('*_scores_w_bonus*.csv')) == []

    def test_typed_no_marks_the_task_cancelled_and_ctrl_c_marks_it_stopped(self, tmp_path):
        """Enter at the prompt -> TASK_CANCELLED (the CLI prints 'Cancelled', not 'Done'); Ctrl-C -> stopped (exit 130)."""
        import canvigator_quiz as cq
        quiz, sub = self._quiz(tmp_path)
        with patch('builtins.input', return_value=''):
            quiz.awardBonusPoints(dry_run=False)
        assert cq.TASK_CANCELLED is True and cq.SEND_STOPPED_EARLY is False
        cq.TASK_CANCELLED = False
        with patch('builtins.input', side_effect=KeyboardInterrupt()):
            quiz.awardBonusPoints(dry_run=False)
        assert cq.SEND_STOPPED_EARLY is True

    def test_y_does_not_mark_the_task_cancelled(self, tmp_path):
        """A confirmed award is a normal finish."""
        import canvigator_quiz as cq
        quiz, sub = self._quiz(tmp_path)
        with patch('builtins.input', return_value='y'):
            quiz.awardBonusPoints(dry_run=False)
        assert cq.TASK_CANCELLED is False and cq.SEND_STOPPED_EARLY is False

    def test_live_run_ends_with_a_summary_and_the_scores_file(self, tmp_path, capsys):
        """After 'y': how many students got a bonus, and where the scores CSV went (the dry run already says so)."""
        quiz, sub = self._quiz(tmp_path)
        with patch('builtins.input', return_value='y'):
            quiz.awardBonusPoints(dry_run=False)
        out = capsys.readouterr().out
        assert 'Awarded bonus points to 1 student(s) on Canvas.' in out
        assert f'Scores saved: {tmp_path}/quiz3_999_scores_w_bonus_' in out   # the full path, as the dry run prints

    def test_scores_csv_shows_which_bonuses_were_given(self, tmp_path):
        """Bo earned 0.5 but has no Canvas submission: his score_w_bonus is his score (not 0.0) and bonus_awarded is 0."""
        quiz, sub = self._quiz(tmp_path)
        quiz.df_paired_students = pd.DataFrame({'id': [11, 12], 'bonus': [1.0, 0.5]})
        quiz.quiz_df = pd.DataFrame({'name': ['Ann Lee', 'Bo Diaz'], 'id': [11, 12],
                                     'n_correct': [3, 2], 'n_incorrect': [1, 2], 'score': [3.0, 2.0]})
        quiz._loadAllSubmissions = lambda: pd.DataFrame({'id': [11, 12], 'score': [3.0, 2.0], 'attempt': [1, 1]})
        with patch('builtins.input', return_value='y'):
            quiz.awardBonusPoints(dry_run=False)
        df = pd.read_csv(next(tmp_path.glob('*_scores_w_bonus_*.csv'))).set_index('id')
        assert df.loc[11, 'score_w_bonus'] == 4.0 and df.loc[11, 'bonus_awarded'] == 1.0
        assert df.loc[12, 'score_w_bonus'] == 2.0 and df.loc[12, 'bonus_awarded'] == 0.0

    @pytest.mark.parametrize('dry_run', [False, True])
    @pytest.mark.filterwarnings('error:Setting an item of incompatible dtype:FutureWarning')   # pandas 2.x only warns; fail on it too
    def test_whole_number_scores_with_a_fractional_bonus(self, tmp_path, dry_run):
        """Report scores read as integers (8) plus a 1.5 bonus -> score_w_bonus 9.5, no dtype error partway through."""
        quiz, sub = self._quiz(tmp_path)
        quiz.df_paired_students = pd.DataFrame({'id': [11], 'bonus': [1.5]})
        quiz.quiz_df = pd.DataFrame({'name': ['Ann Lee'], 'id': [11], 'n_correct': [8], 'n_incorrect': [2], 'score': [8]})
        sub.score = 8
        with patch('builtins.input', return_value='y'):
            quiz.awardBonusPoints(dry_run=dry_run)
        df = pd.read_csv(next(tmp_path.glob('*_scores_w_bonus*.csv')))
        assert df.loc[0, 'score_w_bonus'] == 9.5
        assert df.loc[0, 'bonus_awarded'] == 1.5   # in a dry run, what would be awarded

    def test_ctrl_c_at_the_prompt_is_a_stop_not_a_cancel(self, tmp_path):
        """Ctrl-C sets only the stopped flag (exit 130), not TASK_CANCELLED."""
        import canvigator_quiz as cq
        quiz, sub = self._quiz(tmp_path)
        with patch('builtins.input', side_effect=KeyboardInterrupt()):
            quiz.awardBonusPoints(dry_run=False)
        assert cq.SEND_STOPPED_EARLY is True and cq.TASK_CANCELLED is False

    def test_y_awards(self, tmp_path):
        """'y' -> the bonus is set on the attempt."""
        quiz, sub = self._quiz(tmp_path)
        with patch('builtins.input', return_value='y'):
            quiz.awardBonusPoints(dry_run=False)
        sub.update_score_and_comments.assert_called_once_with(quiz_submissions=[{'attempt': 1, 'fudge_points': 1.0}])

    def test_dry_run_does_not_ask(self, tmp_path):
        """A dry run previews without a prompt."""
        quiz, sub = self._quiz(tmp_path)
        with patch('builtins.input', side_effect=AssertionError('should not prompt')):
            quiz.awardBonusPoints(dry_run=True)
        sub.update_score_and_comments.assert_not_called()


class TestSafetyFixFollowUps:
    """Follow-ups from the review of the student-safety fixes."""

    def test_stopped_dry_run_preview_writes_no_dry_run_record(self, tmp_path, capsys):
        """Ctrl-C during a feedback dry-run preview must not unlock --send-all with a dry-run record."""
        quiz = _bare_quiz(tmp_path)
        cols = quiz.ASSESSMENTS_COLUMNS
        rows = [{c: '' for c in cols} for _ in range(3)]
        for i, r in enumerate(rows):
            r.update(student_id=11 + i, student_name=f'S{i}', question_id=100, result='pass',
                     feedback=f'Nice work {i}', sent_assessment=0)
        pd.DataFrame(rows, columns=cols).to_csv(quiz._assessmentsPath(), index=False)
        quiz._buildConversationLookup = lambda: {}
        quiz._collectAssessmentsToSend = lambda df, lookup: [(i, 511 + i, df.iloc[i]) for i in range(3)]
        quiz._sendOneAssessment = MagicMock(side_effect=[False, KeyboardInterrupt()])
        quiz.sendFollowUpAssessments(dry_run=True)
        assert list(tmp_path.glob('*dryrun*')) == []
        out = capsys.readouterr().out
        assert 'will be recorded' not in out
        assert 'no dry-run record' in out
        assert 'Stopped while sending' not in out

    def test_ctrl_c_during_the_canvas_send_names_the_student(self, capsys):
        """Ctrl-C inside create_conversation: say whose message may be on Canvas unrecorded; keep the earlier send."""
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.side_effect = [[SimpleNamespace(id=501)], KeyboardInterrupt()]
        messages = [(11, 'Ann Lee', 'm1', 'missed'), (12, 'Bo Diaz', 'm2', 'missed'), (13, 'Cy Park', 'm3', 'missed')]
        sent = cq._interactiveSend(canvas, messages, 'subj', 'hdr', send_all=True)
        assert [m[0] for m in sent] == [11]
        out = capsys.readouterr().out
        assert 'Stopped while sending to Bo Diaz (id: 12)' in out
        assert out.count('Stopped while sending') == 1
        assert cq.SEND_STOPPED_EARLY is True

    def test_ctrl_c_during_the_feedback_send_names_the_student(self, tmp_path, capsys):
        """Ctrl-C inside add_message: name that student; their row stays unsent, the earlier row is saved."""
        import canvigator_quiz as cq
        quiz = _bare_quiz(tmp_path)
        cols = quiz.ASSESSMENTS_COLUMNS
        rows = [{c: '' for c in cols} for _ in range(3)]
        for i, r in enumerate(rows):
            r.update(student_id=11 + i, student_name=f'S{i}', question_id=100, result='pass',
                     feedback=f'Nice work {i}', sent_assessment=0)
        pd.DataFrame(rows, columns=cols).to_csv(quiz._assessmentsPath(), index=False)
        quiz._buildConversationLookup = lambda: {}
        quiz._collectAssessmentsToSend = lambda df, lookup: [(i, 511 + i, df.iloc[i]) for i in range(3)]
        quiz.canvas.get_conversation.return_value.add_message.side_effect = [None, KeyboardInterrupt()]
        with patch('builtins.input', return_value='y'):
            quiz.sendFollowUpAssessments()
        assert pd.read_csv(quiz._assessmentsPath())['sent_assessment'].tolist() == [1, 0, 0]
        out = capsys.readouterr().out
        assert 'Stopped while sending to S1 (id: 12)' in out
        assert 'Stopped early. Sent 1 feedback message(s)' in out
        assert cq.SEND_STOPPED_EARLY is True

    def test_stopped_preview_relocks_send_all_after_an_earlier_full_preview(self, tmp_path):
        """Full preview, then a stopped one (e.g. after editing feedback) -> --send-all refuses and sends nothing."""
        quiz = _bare_quiz(tmp_path)
        cols = quiz.ASSESSMENTS_COLUMNS
        rows = [{c: '' for c in cols} for _ in range(3)]
        for i, r in enumerate(rows):
            r.update(student_id=11 + i, student_name=f'S{i}', question_id=100, result='pass',
                     feedback=f'Nice work {i}', sent_assessment=0)
        pd.DataFrame(rows, columns=cols).to_csv(quiz._assessmentsPath(), index=False)
        quiz._buildConversationLookup = lambda: {}
        quiz._collectAssessmentsToSend = lambda df, lookup: [(i, 511 + i, df.iloc[i]) for i in range(3)]
        quiz.sendFollowUpAssessments(dry_run=True)
        assert len(list(tmp_path.glob('*_assessments_sent_dryrun_*.csv'))) == 1
        with patch.object(quiz, '_sendOneAssessment', side_effect=[False, KeyboardInterrupt()]):
            quiz.sendFollowUpAssessments(dry_run=True)
        assert list(tmp_path.glob('*_assessments_sent_dryrun_*.csv')) == []
        with pytest.raises(RuntimeError, match='--send-all requires a fresh --dry-run'):
            quiz.sendFollowUpAssessments(send_all=True)
        quiz.canvas.get_conversation.assert_not_called()

    def test_discard_removes_only_the_dry_run_records_that_unlock_send_all(self, tmp_path):
        """Recent dry-run records go (yesterday's too, near midnight); an old one and the real-send log stay."""
        import os
        import time
        from canvigator_quiz import _discardRecentDryRunManifests, _hasRecentDryRunManifest
        pattern = 'quiz3_999_assessments_sent'
        old = tmp_path / f'{pattern}_dryrun_20261101.csv'
        before_midnight = tmp_path / f'{pattern}_dryrun_20261124.csv'
        today = tmp_path / f'{pattern}_dryrun_20261125.csv'
        sent_log = tmp_path / f'{pattern}_20261125.csv'
        for f in (old, before_midnight, today, sent_log):
            f.write_text('student_id\n11\n')
        an_hour_ago = time.time() - 3600
        os.utime(old, (an_hour_ago, an_hour_ago))
        _discardRecentDryRunManifests(tmp_path, pattern)
        assert sorted(f.name for f in tmp_path.iterdir()) == [sent_log.name, old.name]
        assert not _hasRecentDryRunManifest(tmp_path, pattern)

    def test_help_still_wins_over_new_argument_checks(self):
        """`<task> --help` shows help even with -d or a stray argument."""
        for args in (('create-quiz', '--help', '-d'), ('award-bonus', 'extra', '--help')):
            rc, out = _run_cli_no_canvas(*args)
            assert rc == 0, out
            assert 'Unrecognized' not in out and 'does not support' not in out

    def test_dry_run_error_does_not_claim_a_confirmation(self):
        """The create tasks don't ask before creating, so the error must not say they do."""
        rc, out = _run_cli_no_canvas('create-quiz', '--dry-run')
        assert rc != 0
        assert 'asks before' not in out
        assert 'right away' in out

    @pytest.mark.parametrize('stop', [KeyboardInterrupt, EOFError])
    def test_interrupted_send_is_flagged_for_a_nonzero_exit(self, stop):
        """After a stopped send, SEND_STOPPED_EARLY is set so the CLI exits non-zero."""
        import canvigator_quiz as cq
        canvas = MagicMock()
        with patch('builtins.input', side_effect=[stop()]):
            cq._interactiveSend(canvas, [(11, 'Ann Lee', 'm1', 'missed')], 'subj', 'hdr')
        assert cq.SEND_STOPPED_EARLY is True

    def test_uninterrupted_send_leaves_the_flag_clear(self):
        """A normal run doesn't set the flag."""
        import canvigator_quiz as cq
        with patch('builtins.input', return_value=''):
            cq._interactiveSend(MagicMock(), [(11, 'Ann Lee', 'm1', 'missed')], 'subj', 'hdr')
        assert cq.SEND_STOPPED_EARLY is False

    @pytest.mark.parametrize('stopped, rc_expected, text', [(True, 130, 'Exited early'), (False, 0, '*** Done ***')])
    def test_cli_exit_code_reflects_a_stopped_send(self, stopped, rc_expected, text, tmp_path):
        """Run the real canvigator.py to the end (Canvas and the task faked): a stopped send exits 130, else 0."""
        import os
        import sys
        wrapper = tmp_path / 'run_cli.py'
        wrapper.write_text(
            "import runpy, sys\n"
            "from unittest.mock import MagicMock\n"
            "import canvasapi, canvigator_utils as cu, canvigator_course as cc, canvigator_quiz as cq\n"
            "canvasapi.Canvas = MagicMock()\n"
            "cu.CanvigatorConfig = MagicMock()\n"
            "cu.selectCourse = lambda canvas: MagicMock()\n"
            "cc.CanvigatorCourse = MagicMock()\n"
            "cu.selectCSVFromList = lambda *a, **k: 'tagged.csv'\n"
            f"cq.generateOpenEndedQuestions = lambda path: ({stopped} and print('Stopped early: 1 sent'), "
            f"setattr(cq, 'SEND_STOPPED_EARLY', {stopped}))\n"
            "sys.argv = ['canvigator.py', 'generate-follow-up-questions']\n"
            "runpy.run_path('canvigator.py', run_name='__main__')\n"
        )
        env = {k: os.environ[k] for k in ('PATH', 'HOME', 'PYTHONHOME') if k in os.environ}
        repo = str(Path(__file__).parent)
        env.update(CANVAS_URL='https://canvas.invalid', CANVAS_TOKEN='fake', PYTHONPATH=repo)
        result = subprocess.run([sys.executable, str(wrapper)], capture_output=True, text=True,
                                cwd=repo, env=env, timeout=30)
        assert result.returncode == rc_expected, result.stdout + result.stderr
        assert text in result.stdout
        assert ('*** Done ***' in result.stdout) == (not stopped)
        assert result.stdout.count('Stopped early') == (1 if stopped else 0)   # the task's line only, not the banner too

    def test_cli_cancelled_task_says_cancelled_not_done(self, tmp_path):
        """Run the real canvigator.py with a task that cancels (as award-bonus does on Enter): 'Cancelled', no 'Done', exit 0."""
        import os
        import sys
        wrapper = tmp_path / 'run_cli_cancel.py'
        wrapper.write_text(
            "import runpy, sys\n"
            "from unittest.mock import MagicMock\n"
            "import canvasapi, canvigator_utils as cu, canvigator_course as cc, canvigator_quiz as cq\n"
            "canvasapi.Canvas = MagicMock()\n"
            "cu.CanvigatorConfig = MagicMock()\n"
            "cu.selectCourse = lambda canvas: MagicMock()\n"
            "cc.CanvigatorCourse = MagicMock()\n"
            "cu.selectCSVFromList = lambda *a, **k: 'tagged.csv'\n"
            "cq.generateOpenEndedQuestions = lambda path: setattr(cq, 'TASK_CANCELLED', True)\n"
            "sys.argv = ['canvigator.py', 'generate-follow-up-questions']\n"
            "runpy.run_path('canvigator.py', run_name='__main__')\n"
        )
        env = {k: os.environ[k] for k in ('PATH', 'HOME', 'PYTHONHOME') if k in os.environ}
        repo = str(Path(__file__).parent)
        env.update(CANVAS_URL='https://canvas.invalid', CANVAS_TOKEN='fake', PYTHONPATH=repo)
        result = subprocess.run([sys.executable, str(wrapper)], capture_output=True, text=True,
                                cwd=repo, env=env, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        assert '*** Cancelled' in result.stdout
        assert '*** Done ***' not in result.stdout

    def test_constructor_uses_the_safe_prefix(self, tmp_path):
        """CanvigatorQuiz.__init__ builds the file prefix with _quizNameFromTitle."""
        from canvigator_quiz import CanvigatorQuiz

        class _Config:
            data_path = tmp_path
            quiz_prefix = ''

            def modifyQuizPrefix(self, new_prefix):
                self.quiz_prefix = new_prefix

        canvas_quiz = SimpleNamespace(id=5, title='Quiz 5 I/O', published=False, get_questions=lambda: [])
        quiz = CanvigatorQuiz(MagicMock(), MagicMock(), canvas_quiz, _Config(), skip_student_data=True)
        assert quiz.config.quiz_prefix == 'quiz5_i-o_'

    def test_retake_only_award_also_asks(self, tmp_path):
        """The retake-only path shows the same confirmation; Enter cancels."""
        quiz, sub = TestAwardBonusConfirmation()._quiz(tmp_path)
        quiz.df_paired_students = None
        quiz.df_retake_students = pd.DataFrame({'id': [11], 'retake_bonus': [0.75]})
        with patch('builtins.input', return_value=''):
            quiz.awardBonusPoints(dry_run=False)
        sub.update_score_and_comments.assert_not_called()

    def test_bonus_comment_text(self):
        """The submission comment wording is unchanged by the refactor."""
        from canvigator_quiz import _bonusCommentText
        assert _bonusCommentText(1.0, 0.5, 1.5) == "Bonus points: partner bonus = 1.0, retake bonus = 0.5 (total = 1.5)"
        assert _bonusCommentText(0.0, 0.5, 0.5) == "Bonus points: retake bonus = 0.5 (total = 0.5)"

    @pytest.mark.parametrize('task', ['award-bonus', 'award-bonus-partner-only', 'award-bonus-retake-only'])
    def test_help_mentions_the_confirmation(self, task):
        """Each award task's help says a live run asks first and that Canvas replaces an existing bonus."""
        from canvigator_help import TASK_HELP
        text = TASK_HELP[task]['description']
        assert 'asks' in text and 'replaces' in text
        assert 'keeps only the later one' not in text   # not true when the two runs pick different attempts


class TestStoppedSendOutput:
    """After a stop: sent / skipped / not reached are counted apart, and the record is confirmed once saved."""

    MESSAGES = [(11, 'Ann Lee', 'm1', 'missed'), (12, 'Bo Diaz', 'm2', 'missed'), (13, 'Cy Park', 'm3', 'missed')]

    @pytest.mark.parametrize('answers, expected', [
        (['', KeyboardInterrupt()], '0 sent, 1 skipped, 2 not sent.'),
        (['y', EOFError()], '1 sent, 0 skipped, 2 not sent.'),
        (['y', '', 'y'], None),
    ])
    def test_messages_never_shown_are_not_counted_as_skipped(self, answers, expected, capsys):
        """Stopping at student 2 of 3 leaves 2 not sent; a full run prints the usual sent/skipped line."""
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.return_value = [SimpleNamespace(id=501)]
        with patch('builtins.input', side_effect=answers):
            cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')
        out = capsys.readouterr().out
        if expected:
            assert expected in out
            assert 'message(s) sent,' not in out   # no second summary that counts the unreached as skipped
            assert ('Saving the record' in out) == expected.startswith('1 sent')   # nothing to save when 0 were sent
        else:
            assert '2 message(s) sent, 1 skipped.' in out
            assert 'not sent' not in out

    def test_stop_summary_is_not_repeated_as_a_console_warning(self, caplog):
        """The stop line is printed once; its log copy is INFO (log file only), not a WARNING echoed to the console."""
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.return_value = [SimpleNamespace(id=501)]
        with caplog.at_level('INFO'), patch('builtins.input', side_effect=['y', KeyboardInterrupt()]):
            cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')
        interrupted = [r for r in caplog.records if 'Interactive send interrupted' in r.message]
        assert len(interrupted) == 1 and interrupted[0].levelname == 'INFO'

    def test_stop_during_the_canvas_call_counts_that_student_as_maybe_sent(self, capsys):
        """--send-all, Ctrl-C inside the 2nd send: that one may have reached Canvas, so it isn't counted as not sent."""
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.side_effect = [[SimpleNamespace(id=501)], KeyboardInterrupt()]
        cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr', send_all=True)
        out = capsys.readouterr().out
        assert '1 sent, 0 skipped, 1 may have been sent (check Canvas), 1 not sent.' in out
        assert 'Stopped while sending to Bo Diaz' in out

    def test_record_is_confirmed_only_after_it_is_saved(self, tmp_path):
        """send-quiz-reminder stopped after one send: 'Saving the record' first; 'Manifest saved' only once the file exists."""
        import builtins
        quiz = TestSendTasksKeepRecordsAfterStop()._quiz(tmp_path)
        quiz._loadQuestionInfo = lambda: {}
        quiz._buildQuizScores = lambda: {}
        quiz._classifyStudentForQuiz = lambda *a, **k: ('no attempt', None)
        printed = []   # (text, whether the real-send record existed when it was printed)
        real_print = builtins.print

        def recording_print(*args, **kwargs):
            text = ' '.join(str(a) for a in args)
            printed.append((text, any(f for f in tmp_path.glob('quiz3_999_reminder_sent_*.csv') if 'dryrun' not in f.name)))
            real_print(*args, **kwargs)

        with patch('builtins.input', side_effect=['y', KeyboardInterrupt()]), patch('builtins.print', recording_print):
            quiz.sendQuizReminders()
        texts = [t for t, _ in printed]
        assert not any('will be recorded' in t for t in texts)
        saving = next(i for i, t in enumerate(texts) if 'Saving the record' in t)
        saved = next(i for i, t in enumerate(texts) if 'Manifest saved: quiz3_999_reminder_sent_' in t)
        assert saving < saved
        assert printed[saving][1] is False and printed[saved][1] is True

    def test_stop_right_after_a_successful_send_counts_and_keeps_it(self):
        """Ctrl-C just after Canvas accepted student 1's message (during 'Sent!'): recorded and counted as sent."""
        import builtins
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.return_value = [SimpleNamespace(id=501)]
        real_print = builtins.print
        lines = []

        def print_interrupted_at_sent(*args, **kwargs):
            text = ' '.join(str(a) for a in args)
            lines.append(text)
            if '-> Sent!' in text:
                raise KeyboardInterrupt()
            real_print(*args, **kwargs)

        with patch('builtins.input', return_value='y'), patch('builtins.print', print_interrupted_at_sent):
            sent = cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')
        assert [m[0] for m in sent] == [11]
        stop = next(t for t in lines if 'Stopped early' in t)
        assert '1 sent, 0 skipped, 2 not sent.' in stop

    def test_stop_during_the_skipped_line_counts_that_student_as_skipped(self):
        """Ctrl-C during student 1's 'Skipped.' line: counted as skipped, not as never reached."""
        import builtins
        import canvigator_quiz as cq
        canvas = MagicMock()
        real_print = builtins.print
        lines = []

        def print_interrupted_at_skipped(*args, **kwargs):
            text = ' '.join(str(a) for a in args)
            lines.append(text)
            if '-> Skipped.' in text:
                raise KeyboardInterrupt()
            real_print(*args, **kwargs)

        with patch('builtins.input', return_value='n'), patch('builtins.print', print_interrupted_at_skipped):
            sent = cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')
        assert sent == []
        stop = next(t for t in lines if 'Stopped early' in t)
        assert '0 sent, 1 skipped, 2 not sent.' in stop

    def test_failed_send_then_stop_counts_the_failure_as_failed(self, capsys):
        """Send error for student 1 (after 'y'), Ctrl-C at student 2 -> '1 failed', not 'skipped' (the instructor said yes)."""
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.side_effect = RuntimeError('Canvas said no')
        with patch('builtins.input', side_effect=['y', KeyboardInterrupt()]):
            cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')
        assert '0 sent, 0 skipped, 1 failed, 2 not sent.' in capsys.readouterr().out

    def test_failed_send_is_counted_as_failed_in_the_normal_summary(self, capsys):
        """Error for student 1, 'y' for 2, skip 3 -> '1 message(s) sent, 1 skipped, 1 failed.'"""
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.side_effect = [RuntimeError('Canvas said no'), [SimpleNamespace(id=502)]]
        with patch('builtins.input', side_effect=['y', 'y', '']):
            cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')
        assert '1 message(s) sent, 1 skipped, 1 failed.' in capsys.readouterr().out

    def test_timed_out_send_is_counted_as_maybe_sent_in_the_normal_summary(self, capsys, caplog):
        """Timeout for student 1, 'y' for 2, skip 3 -> student 1 is named and counted as 'may have been sent', not failed."""
        import requests
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.side_effect = [requests.ReadTimeout('Read timed out.'), [SimpleNamespace(id=502)]]
        with caplog.at_level('INFO'), patch('builtins.input', side_effect=['y', 'y', '']):
            sent = cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')
        assert [m[0] for m in sent] == [12]   # no conversation id came back for student 1, so there is nothing to record
        out = capsys.readouterr().out
        assert '1 message(s) sent, 1 skipped, 1 may have been sent (check Canvas).' in out
        assert 'failed' not in out and 'ERROR sending' not in out
        notice = next(line for line in out.splitlines() if 'Ann Lee (id: 11)' in line and 'To:' not in line)
        assert 'No answer from Canvas' in notice
        assert 'may have been sent: check Canvas before sending to this student again.\n\n--- Student 2/3 ---' in out
        logged = [r for r in caplog.records if 'id=11' in r.message and 'may have been sent' in r.message]
        assert len(logged) == 1 and logged[0].levelname == 'INFO'   # log file only: the printed notice is the console copy
        assert any('Interactive send: 1 sent, 1 skipped, 1 may have been sent (check Canvas)' in r.message for r in caplog.records)
        assert cq.SEND_STOPPED_EARLY is False   # a timeout is not a stop: the run goes on to the next student

    def test_stop_during_the_no_answer_notice_still_counts_it_as_maybe_sent(self, caplog):
        """Timeout for student 1, Ctrl-C while its notice prints: counted as 'may have been sent' (not 'not sent'), and logged."""
        import builtins
        import requests
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.side_effect = requests.ReadTimeout('Read timed out.')
        real_print = builtins.print
        lines = []

        def print_interrupted_at_notice(*args, **kwargs):
            text = ' '.join(str(a) for a in args)
            lines.append(text)
            if 'No answer from Canvas' in text:
                raise KeyboardInterrupt()
            real_print(*args, **kwargs)

        with caplog.at_level('INFO'), patch('builtins.input', return_value='y'), patch('builtins.print', print_interrupted_at_notice):
            sent = cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')
        assert sent == []
        stop = next(t for t in lines if 'Stopped early' in t)
        assert '0 sent, 0 skipped, 1 may have been sent (check Canvas), 2 not sent.' in stop
        assert any('id=11' in r.message and 'may have been sent' in r.message for r in caplog.records)

    def test_timed_out_follow_up_is_not_recorded_as_sent(self, tmp_path, capsys):
        """send-follow-up-question: 11 times out, 12 is sent, 13 skipped -> the manifest lists only 12."""
        import requests
        quiz = TestSendTasksKeepRecordsAfterStop()._quiz(tmp_path)
        quiz._loadQuestionInfo = lambda: {100: {'position': 2, 'keywords': 'water'}}
        quiz._loadOpenEndedQuestions = lambda: {100: {'question_mode': 'explain', 'open_ended_question': 'Explain it.'}}
        quiz._classifyStudentsByQuestionResult = lambda qid, df, info: {11: 'missed', 12: 'correct', 13: 'missed'}
        quiz.canvas.create_conversation.side_effect = [requests.ReadTimeout('Read timed out.'), [SimpleNamespace(id=512)]]
        with patch('builtins.input', side_effect=['y', 'y', '']):
            quiz.sendFollowUpQuestions()
        record = pd.read_csv(next(tmp_path.glob('quiz3_999_followup_sent_*.csv')))
        assert record['student_id'].tolist() == [12]
        assert record['conversation_id'].tolist() == [512]
        assert '1 message(s) sent, 1 skipped, 1 may have been sent (check Canvas).' in capsys.readouterr().out

    def test_timed_out_send_then_stop_counts_it_as_maybe_sent(self, capsys):
        """Timeout for student 1 (after 'y'), Ctrl-C at student 2 -> '1 may have been sent', not '1 failed'."""
        import requests
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.side_effect = requests.ReadTimeout('Read timed out.')
        with patch('builtins.input', side_effect=['y', KeyboardInterrupt()]):
            cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')
        out = capsys.readouterr().out
        assert '0 sent, 0 skipped, 1 may have been sent (check Canvas), 2 not sent.' in out
        assert 'failed' not in out

    def test_timeout_and_a_stop_during_the_next_send_are_both_maybe_sent(self, capsys):
        """--send-all: timeout for student 1, Ctrl-C inside student 2's send -> '2 may have been sent', 1 not sent."""
        import requests
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.side_effect = [requests.ReadTimeout('Read timed out.'), KeyboardInterrupt()]
        cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr', send_all=True)
        assert '0 sent, 0 skipped, 2 may have been sent (check Canvas), 1 not sent.' in capsys.readouterr().out

    def test_timeout_and_definite_failure_are_counted_apart(self, capsys):
        """--send-all: timeout, then an error answer from Canvas, then a send -> one of each in the summary."""
        import requests
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.side_effect = [requests.ReadTimeout('Read timed out.'), RuntimeError('Canvas said no'),
                                                  [SimpleNamespace(id=503)]]
        cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr', send_all=True)
        assert '1 message(s) sent, 0 skipped, 1 failed, 1 may have been sent (check Canvas).' in capsys.readouterr().out

    def test_connect_timeout_is_a_definite_failure(self, capsys):
        """A connect timeout never reached Canvas, so nothing was sent: it stays '1 failed'."""
        import requests
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.side_effect = requests.ConnectTimeout('Connection to canvas timed out.')
        with patch('builtins.input', side_effect=['y', '', '']):
            cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')
        out = capsys.readouterr().out
        assert '0 message(s) sent, 2 skipped, 1 failed.' in out
        assert 'may have been sent' not in out

    @staticmethod
    def _print_log(tmp_path, record_glob):
        """Patch print to log (text, whether a real-send record matching record_glob existed at that moment)."""
        import builtins
        printed = []
        real_print = builtins.print

        def recording_print(*args, **kwargs):
            exists = any(f for f in tmp_path.glob(record_glob) if 'dryrun' not in f.name)
            printed.append((' '.join(str(a) for a in args), exists))
            real_print(*args, **kwargs)

        return printed, patch('builtins.print', recording_print)

    @staticmethod
    def _assert_saved_after_write(printed):
        texts = [t for t, _ in printed]
        saving = next(i for i, t in enumerate(texts) if 'Saving the record' in t)
        saved = next(i for i, t in enumerate(texts) if 'Manifest saved:' in t)
        assert saving < saved
        assert printed[saving][1] is False and printed[saved][1] is True

    def test_follow_up_record_is_confirmed_only_after_it_is_saved(self, tmp_path):
        """send-follow-up-question stopped after one send: 'Manifest saved' only once the record exists."""
        quiz = TestSendTasksKeepRecordsAfterStop()._quiz(tmp_path)
        quiz._loadQuestionInfo = lambda: {100: {'position': 2, 'keywords': 'water'}}
        quiz._loadOpenEndedQuestions = lambda: {100: {'question_mode': 'explain', 'open_ended_question': 'Explain it.'}}
        quiz._classifyStudentsByQuestionResult = lambda qid, df, info: {11: 'missed', 12: 'correct', 13: 'missed'}
        printed, print_patch = self._print_log(tmp_path, 'quiz3_999_followup_sent_*.csv')
        with patch('builtins.input', side_effect=['y', KeyboardInterrupt()]), print_patch:
            quiz.sendFollowUpQuestions()
        self._assert_saved_after_write(printed)

    def test_course_reminder_record_is_confirmed_only_after_it_is_saved(self, tmp_path, monkeypatch):
        """send-quiz-reminder --all stopped after one send: 'Manifest saved' only once the record exists."""
        import canvigator_course
        from canvigator_course import CanvigatorCourse
        monkeypatch.setattr(canvigator_course.cu, 'is_quiz_open_for_reminder', lambda q: True)
        q = SimpleNamespace(id=999, title='Quiz 3', points_possible=5, due_at='2099-01-01T00:00:00Z')
        per_quiz = SimpleNamespace(_tryLoadRecentSubmissions=lambda: True, all_subs_by_question=pd.DataFrame(),
                                   all_subs_and_events=pd.DataFrame(), _buildQuizScores=lambda: {},
                                   _classifyStudentForQuiz=lambda *a, **k: ('no attempt', None))
        course = CanvigatorCourse.__new__(CanvigatorCourse)
        course.canvas = MagicMock()
        course.canvas.create_conversation.return_value = [SimpleNamespace(id=501)]
        course.canvas_course = SimpleNamespace(get_quizzes=lambda: [q], course_code='CSI-1000-001-12345')
        course.config = SimpleNamespace(data_path=tmp_path)
        course.students = TestSendTasksKeepRecordsAfterStop.STUDENTS
        course._loadQuizForReminder = lambda quiz: (per_quiz, {})
        printed, print_patch = self._print_log(tmp_path, 'course_reminder_sent_*.csv')
        with patch('builtins.input', side_effect=['y', KeyboardInterrupt()]), print_patch:
            course.sendAllQuizReminders()
        self._assert_saved_after_write(printed)


def _send_error(kind):
    """Build a send error the way requests does (it wraps the urllib3 error that caused it)."""
    import requests
    from http.client import RemoteDisconnected
    from urllib3.exceptions import MaxRetryError, NewConnectionError, ProtocolError, ReadTimeoutError
    return {
        'dropped before any answer': lambda: requests.ConnectionError(
            ProtocolError('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))),
        'answer stalled partway': lambda: requests.ConnectionError(ReadTimeoutError(None, None, 'Read timed out.')),
        'dropped partway through the answer': lambda: requests.exceptions.ChunkedEncodingError(
            ProtocolError('Response ended prematurely')),
        'never connected': lambda: requests.ConnectionError(
            MaxRetryError(None, '/api/v1/conversations', NewConnectionError(None, 'Failed to establish a new connection'))),
        'connection error of unknown cause': lambda: requests.ConnectionError('something else'),
        'connection error with no detail': lambda: requests.ConnectionError(),
    }[kind]()


class TestSendErrorClassification:
    """Which send errors leave open whether Canvas accepted the message ('may have been sent'), and which are failures."""

    MESSAGES = [(11, 'Ann Lee', 'm1', 'missed'), (12, 'Bo Diaz', 'm2', 'missed'), (13, 'Cy Park', 'm3', 'missed')]

    @pytest.mark.parametrize('kind, maybe_sent', [
        ('dropped before any answer', True),
        ('answer stalled partway', True),
        ('dropped partway through the answer', True),
        ('never connected', False),
        ('connection error of unknown cause', False),
        ('connection error with no detail', False),
    ])
    def test_dropped_connection_is_maybe_sent_but_one_never_made_is_failed(self, kind, maybe_sent, capsys):
        """The request went out and the answer never fully arrived -> 'may have been sent'; no connection at all -> 'failed'."""
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.side_effect = _send_error(kind)
        with patch('builtins.input', side_effect=['y', '', '']):
            cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')
        out = capsys.readouterr().out
        if maybe_sent:
            assert '0 message(s) sent, 2 skipped, 1 may have been sent (check Canvas).' in out
            assert 'No answer from Canvas while sending to Ann Lee (id: 11)' in out
            assert 'failed' not in out
        else:
            assert '0 message(s) sent, 2 skipped, 1 failed.' in out
            assert 'may have been sent' not in out

    @pytest.mark.parametrize('behaviour, error, cause, maybe_sent', [
        ('takes the request, then drops the connection', 'ConnectionError', 'ProtocolError', True),
        ('takes the request, then never answers', 'ReadTimeout', 'ReadTimeoutError', True),
        ('sends the status line, then stalls', 'ConnectionError', 'ReadTimeoutError', True),
        ('sends part of the answer, then drops the connection', 'ChunkedEncodingError', 'ProtocolError', True),
        ('refuses the connection', 'ConnectionError', 'MaxRetryError', False),
    ])
    def test_classification_matches_what_requests_really_raises(self, behaviour, error, cause, maybe_sent):
        """A real POST to a local server that misbehaves: requests raises the error named, and it is classified as the name says."""
        import socket
        import threading
        import requests
        import canvigator_quiz as cq
        stalls = 'stalls' in behaviour or 'never answers' in behaviour
        srv = socket.socket()
        srv.bind(('127.0.0.1', 0))
        port = srv.getsockname()[1]
        gave_up = threading.Event()
        head = b'HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: 50\r\n\r\n'

        def serve():
            conn, _ = srv.accept()
            conn.recv(65536)   # the request (at least its start) has arrived
            if behaviour == 'sends the status line, then stalls':
                conn.sendall(head)
            elif behaviour == 'sends part of the answer, then drops the connection':
                conn.sendall(head + b'[{"id": 5')
            if stalls:
                gave_up.wait(10)   # no (further) answer until the client has given up
            conn.close()

        if behaviour != 'refuses the connection':   # a bound socket that never listens refuses, and keeps the port taken
            srv.listen(1)
            threading.Thread(target=serve, daemon=True).start()
        session = requests.Session()
        session.trust_env = False   # go straight to 127.0.0.1, whatever proxy the environment names
        try:
            with pytest.raises(requests.RequestException) as raised:
                # A stalling server is waited on briefly; the others answer at once, and 5 s only bounds a hang.
                session.post(f'http://127.0.0.1:{port}/api/v1/conversations', data={'body': 'made-up'}, timeout=0.3 if stalls else 5)
        finally:
            gave_up.set()
            session.close()
            srv.close()
        assert type(raised.value).__name__ == error, repr(raised.value)
        assert type(raised.value.args[0]).__name__ == cause, repr(raised.value)
        assert cq._deliveryUnconfirmed(raised.value) is maybe_sent


class TestStopDuringTheSendSummary:
    """A Ctrl-C while a send's closing summary is written (the sends are over) must not lose the record."""

    MESSAGES = [(11, 'Ann Lee', 'm1', 'missed'), (12, 'Bo Diaz', 'm2', 'missed'), (13, 'Cy Park', 'm3', 'missed')]

    @staticmethod
    def _interrupt_print_at(marker):
        """Patch print to raise KeyboardInterrupt instead of printing the first line that contains ``marker``."""
        import builtins
        real_print = builtins.print
        hits = []

        def interrupted_print(*args, **kwargs):
            if marker in ' '.join(str(a) for a in args) and not hits:
                hits.append(1)
                raise KeyboardInterrupt()
            real_print(*args, **kwargs)

        return patch('builtins.print', interrupted_print)

    @staticmethod
    def _interrupt_log_at(marker):
        """Patch canvigator_quiz's logger.info to raise KeyboardInterrupt on the first message that contains ``marker``."""
        import canvigator_quiz as cq
        real_info = cq.logger.info
        hits = []

        def interrupted_info(msg, *args, **kwargs):
            if marker in str(msg) and not hits:
                hits.append(1)
                raise KeyboardInterrupt()
            real_info(msg, *args, **kwargs)

        return patch.object(cq.logger, 'info', interrupted_info)

    @staticmethod
    def _run(task):
        """Run a send task; a Ctrl-C that escapes it fails the test (instead of stopping pytest)."""
        try:
            task()
        except KeyboardInterrupt:
            pytest.fail("The Ctrl-C escaped the send task, so the record of the sent messages was never saved")

    @pytest.mark.parametrize('interrupt_at', ['print', 'log'])
    def test_follow_up_record_has_the_delivered_conversations(self, interrupt_at, tmp_path):
        """send-follow-up-question: every send done, Ctrl-C at the final summary -> the manifest is saved; a re-run skips them."""
        import canvigator_quiz as cq
        quiz = TestSendTasksKeepRecordsAfterStop()._quiz(tmp_path)
        quiz._loadQuestionInfo = lambda: {100: {'position': 2, 'keywords': 'water'}}
        quiz._loadOpenEndedQuestions = lambda: {100: {'question_mode': 'explain', 'open_ended_question': 'Explain it.'}}
        quiz._classifyStudentsByQuestionResult = lambda qid, df, info: {11: 'missed', 12: 'correct', 13: 'missed'}
        quiz.canvas.create_conversation.side_effect = lambda ids, *a, **k: [SimpleNamespace(id=500 + int(ids[0]))]
        interrupt = (self._interrupt_print_at('message(s) sent,') if interrupt_at == 'print'
                     else self._interrupt_log_at('Interactive send:'))
        with patch('builtins.input', side_effect=['y', '', 'y']), interrupt:
            self._run(quiz.sendFollowUpQuestions)
        files = list(tmp_path.glob('quiz3_999_followup_sent_*.csv'))
        assert len(files) == 1
        record = pd.read_csv(files[0])
        assert record['student_id'].tolist() == [11, 13]
        assert record['conversation_id'].tolist() == [511, 513]
        assert cq.SEND_STOPPED_EARLY is True   # the instructor pressed Ctrl-C, so the CLI exits 130

        quiz.canvas.create_conversation.reset_mock()
        with patch('builtins.input', return_value='y'):
            quiz.sendFollowUpQuestions()
        assert TestSendTasksKeepRecordsAfterStop._sent_to(quiz.canvas) == [12]   # 11 and 13 are not messaged twice

    def test_reminder_log_is_saved_when_the_final_summary_is_interrupted(self, tmp_path):
        """send-quiz-reminder: both sends done, Ctrl-C at the final summary -> the reminder log lists both students."""
        quiz = TestSendTasksKeepRecordsAfterStop()._quiz(tmp_path)
        quiz.canvas_course.students = TestSendTasksKeepRecordsAfterStop.STUDENTS[:2]
        quiz._loadQuestionInfo = lambda: {}
        quiz._buildQuizScores = lambda: {}
        quiz._classifyStudentForQuiz = lambda *a, **k: ('no attempt', None)
        with patch('builtins.input', return_value='y'), self._interrupt_print_at('message(s) sent,'):
            self._run(quiz.sendQuizReminders)
        files = [f for f in tmp_path.glob('quiz3_999_reminder_sent_*.csv') if 'dryrun' not in f.name]
        assert len(files) == 1
        assert pd.read_csv(files[0])['student_id'].tolist() == [11, 12]

    def test_interrupted_final_summary_reports_the_counts_and_the_save(self, capsys):
        """Ctrl-C at the final summary: the stop line gives the counts (nothing left unsent) and says the record is saved."""
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.return_value = [SimpleNamespace(id=501)]
        sent = []
        with patch('builtins.input', side_effect=['y', '', 'y']), self._interrupt_print_at('message(s) sent,'):
            self._run(lambda: sent.extend(cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')))
        assert [m[0] for m in sent] == [11, 13]
        out = capsys.readouterr().out
        assert 'Stopped early: 2 sent, 1 skipped, 0 not sent. Saving the record of the sent message(s).' in out

    def test_second_ctrl_c_during_the_stop_summary_still_returns_what_was_sent(self):
        """'y', Ctrl-C at student 2's prompt, Ctrl-C again while 'Stopped early' prints: student 1's send is still returned."""
        import canvigator_quiz as cq
        canvas = MagicMock()
        canvas.create_conversation.return_value = [SimpleNamespace(id=501)]
        sent = []
        with patch('builtins.input', side_effect=['y', KeyboardInterrupt()]), self._interrupt_print_at('Stopped early'):
            self._run(lambda: sent.extend(cq._interactiveSend(canvas, self.MESSAGES, 'subj', 'hdr')))
        assert [m[:2] + m[4:] for m in sent] == [(11, 'Ann Lee', 501)]
        assert cq.SEND_STOPPED_EARLY is True


class TestFeedbackSendWithoutAnAnswer:
    """send-follow-up-assessments: a reply Canvas gave no answer to may have been sent; it is not a plain error."""

    @staticmethod
    def _quiz(tmp_path):
        """Three unsent feedback rows for S0, S1, S2 (ids 11-13)."""
        quiz = _bare_quiz(tmp_path)
        cols = quiz.ASSESSMENTS_COLUMNS
        rows = [{c: '' for c in cols} for _ in range(3)]
        for i, r in enumerate(rows):
            r.update(student_id=11 + i, student_name=f'S{i}', question_id=100, result='pass',
                     feedback=f'Nice work {i}', sent_assessment=0)
        pd.DataFrame(rows, columns=cols).to_csv(quiz._assessmentsPath(), index=False)
        quiz._buildConversationLookup = lambda: {}
        quiz._collectAssessmentsToSend = lambda df, lookup: [(i, 511 + i, df.iloc[i]) for i in range(3)]
        return quiz

    @pytest.mark.parametrize('kind', ['timeout', 'dropped before any answer'])
    def test_unanswered_reply_is_named_and_counted_as_maybe_sent(self, kind, tmp_path, capsys, caplog):
        """S1's reply gets no answer -> named, 'check Canvas', counted in the closing line; the row stays unsent; the run goes on."""
        import requests
        import canvigator_quiz as cq
        quiz = self._quiz(tmp_path)
        error = requests.ReadTimeout('Read timed out.') if kind == 'timeout' else _send_error(kind)
        quiz.canvas.get_conversation.return_value.add_message.side_effect = [None, error, None]
        with caplog.at_level('INFO'), patch('builtins.input', return_value='y'):
            quiz.sendFollowUpAssessments()
        assert pd.read_csv(quiz._assessmentsPath())['sent_assessment'].tolist() == [1, 0, 1]
        out = capsys.readouterr().out
        # Indented like the other lines of a feedback preview, not as a new '  -> student' header.
        assert '\n     No answer from Canvas while sending to S1 (id: 12)' in out
        assert '-> No answer' not in out
        assert 'may have been sent: check Canvas before sending to this student again' in out
        assert 'Sent 2 feedback message(s), 1 may have been sent (check Canvas); updated' in out
        assert 'ERROR' not in out
        logged = [r for r in caplog.records if 'S1' in r.message and 'may have been sent' in r.message]
        assert len(logged) == 1 and logged[0].levelname == 'INFO'   # log file only: the printed notice is the console copy
        assert any('Sent 2 follow-up feedback messages, 1 may have been sent (check Canvas)' in r.message for r in caplog.records)
        assert cq.SEND_STOPPED_EARLY is False

    def test_timeout_while_fetching_the_conversation_is_a_plain_error(self, tmp_path, capsys):
        """The timeout hits get_conversation, before anything is posted -> nothing was sent: 'ERROR', no 'may have been sent'."""
        import requests
        quiz = self._quiz(tmp_path)
        quiz.canvas.get_conversation.side_effect = requests.ReadTimeout('Read timed out.')
        with patch('builtins.input', return_value='y'):
            quiz.sendFollowUpAssessments()
        assert pd.read_csv(quiz._assessmentsPath())['sent_assessment'].tolist() == [0, 0, 0]
        out = capsys.readouterr().out
        assert out.count('ERROR: Read timed out.') == 3
        assert 'may have been sent' not in out
        assert 'Sent 0 feedback message(s); updated' in out
        quiz.canvas.get_conversation.return_value.add_message.assert_not_called()

    def test_definite_failure_is_still_a_plain_error(self, tmp_path, capsys):
        """Canvas answers with an error for S1 -> 'ERROR', not counted as maybe sent."""
        quiz = self._quiz(tmp_path)
        quiz.canvas.get_conversation.return_value.add_message.side_effect = [None, RuntimeError('Canvas said no'), None]
        with patch('builtins.input', return_value='y'):
            quiz.sendFollowUpAssessments()
        out = capsys.readouterr().out
        assert 'ERROR: Canvas said no' in out
        assert 'may have been sent' not in out
        assert 'Sent 2 feedback message(s); updated' in out

    def test_unanswered_reply_then_stop_is_counted_in_the_stopped_line(self, tmp_path, capsys):
        """S0's reply gets no answer, Ctrl-C at S1's prompt -> 'Stopped early. Sent 0 ..., 1 may have been sent'."""
        import requests
        quiz = self._quiz(tmp_path)
        quiz.canvas.get_conversation.return_value.add_message.side_effect = requests.ReadTimeout('Read timed out.')
        with patch('builtins.input', side_effect=['y', KeyboardInterrupt()]):
            quiz.sendFollowUpAssessments()
        out = capsys.readouterr().out
        assert 'Stopped early. Sent 0 feedback message(s), 1 may have been sent (check Canvas); updated' in out

    def test_stop_while_the_reply_is_posted_is_counted_as_maybe_sent_too(self, tmp_path, capsys):
        """Ctrl-C inside S1's add_message: named (as before) and now also counted in the stopped line."""
        quiz = self._quiz(tmp_path)
        quiz.canvas.get_conversation.return_value.add_message.side_effect = [None, KeyboardInterrupt()]
        with patch('builtins.input', return_value='y'):
            quiz.sendFollowUpAssessments()
        out = capsys.readouterr().out
        assert 'Stopped while sending to S1 (id: 12)' in out
        assert 'Stopped early. Sent 1 feedback message(s), 1 may have been sent (check Canvas); updated' in out

    def test_stop_while_the_conversation_is_fetched_gets_no_notice_and_no_count(self, tmp_path, capsys):
        """Ctrl-C inside S1's get_conversation, before anything is posted: no 'may have reached Canvas' notice, nothing counted."""
        quiz = self._quiz(tmp_path)
        quiz.canvas.get_conversation.side_effect = [MagicMock(), KeyboardInterrupt()]
        with patch('builtins.input', return_value='y'):
            quiz.sendFollowUpAssessments()
        assert pd.read_csv(quiz._assessmentsPath())['sent_assessment'].tolist() == [1, 0, 0]
        out = capsys.readouterr().out
        assert 'Stopped early. Sent 1 feedback message(s); updated' in out
        assert 'may have been sent (check Canvas)' not in out
        assert 'Stopped while sending' not in out and 'may have reached Canvas' not in out

    def test_stop_during_the_no_answer_notice_still_counts_and_logs_it(self, tmp_path, caplog):
        """S0's reply gets no answer, Ctrl-C while its notice prints -> still '1 may have been sent' in the stopped line, and logged."""
        import builtins
        import requests
        quiz = self._quiz(tmp_path)
        quiz.canvas.get_conversation.return_value.add_message.side_effect = requests.ReadTimeout('Read timed out.')
        real_print = builtins.print
        lines = []

        def print_interrupted_at_notice(*args, **kwargs):
            text = ' '.join(str(a) for a in args)
            lines.append(text)
            if 'No answer from Canvas' in text:
                raise KeyboardInterrupt()
            real_print(*args, **kwargs)

        with caplog.at_level('INFO'), patch('builtins.input', return_value='y'), patch('builtins.print', print_interrupted_at_notice):
            quiz.sendFollowUpAssessments()
        assert any('Stopped early. Sent 0 feedback message(s), 1 may have been sent (check Canvas); updated' in t for t in lines)
        assert any('S0' in r.message and 'may have been sent' in r.message for r in caplog.records)   # logged before the notice


class TestFeedbackSendIsNeverRepeated:
    """send-follow-up-assessments: a blank result is skipped, and a crash can't lose the record of earlier sends."""

    @staticmethod
    def _quiz(tmp_path, results):
        """One unsent feedback row per result, for S0, S1, ... (ids 11+, conversations 511+)."""
        quiz = _bare_quiz(tmp_path)
        rows = [{'student_id': 11 + i, 'student_name': f'S{i}', 'question_id': 100, 'conversation_id': 511 + i,
                 'result': result, 'feedback': f'Feedback {i}', 'sent_assessment': 0} for i, result in enumerate(results)]
        pd.DataFrame(rows, columns=quiz.ASSESSMENTS_COLUMNS).to_csv(quiz._assessmentsPath(), index=False)
        return quiz

    @staticmethod
    def _send(quiz, **kwargs):
        """Run the task answering 'y' to every prompt; return the conversation ids fetched for sending."""
        quiz.canvas.get_conversation.reset_mock()
        with patch('builtins.input', return_value='y'):
            quiz.sendFollowUpAssessments(**kwargs)
        return [c.args[0] for c in quiz.canvas.get_conversation.call_args_list]

    @pytest.mark.parametrize('blank', ['', '  '])
    def test_blank_result_is_skipped_with_a_warning(self, blank, tmp_path, caplog):
        """The student with a blank result is named and left unsent; the others get their feedback once."""
        quiz = self._quiz(tmp_path, ['pass', blank, 'fail'])
        assert self._send(quiz) == [511, 513]
        saved = pd.read_csv(quiz._assessmentsPath())
        assert saved['sent_assessment'].tolist() == [1, 0, 1]
        assert saved['feedback'].tolist() == ['Feedback 0', 'Feedback 1', 'Feedback 2']
        warnings = [r.message for r in caplog.records if r.levelname == 'WARNING']
        assert len(warnings) == 1 and 'S1' in warnings[0] and "'result' is blank" in warnings[0]
        assert self._send(quiz) == []   # a re-run repeats nothing

    def test_blank_result_is_left_out_of_the_dry_run(self, tmp_path, caplog):
        """The preview warns too, and its record (which unlocks --send-all) lists only what would be sent."""
        quiz = self._quiz(tmp_path, ['pass', '', 'fail'])
        assert self._send(quiz, dry_run=True) == []
        manifest = pd.read_csv(next(tmp_path.glob('*_assessments_sent_dryrun_*.csv')))
        assert manifest['student_id'].tolist() == [11, 13]
        assert any("'result' is blank" in r.message for r in caplog.records)

    def test_unexpected_error_keeps_the_record_of_earlier_sends(self, tmp_path):
        """A crash at S1 -> S0 is already saved as sent, so a re-run sends only to S1 and S2."""
        import canvigator_quiz as cq
        quiz = self._quiz(tmp_path, ['pass', 'pass', 'pass'])
        with patch.object(cq, '_composeFollowUpFeedbackMessage', side_effect=['Hi S0', ValueError('unexpected')]):
            with pytest.raises(ValueError, match='unexpected'):
                self._send(quiz)
        assert pd.read_csv(quiz._assessmentsPath())['sent_assessment'].tolist() == [1, 0, 0]
        assert self._send(quiz) == [512, 513]


# ---------------------------------------------------------------------------
# Follow-up generation: account errors, all-failed runs
# ---------------------------------------------------------------------------

def _gen_rows(n=3):
    """Tagged-question rows like *_questions_w_tags_*.csv produces."""
    return [{'question_id': 100 + i, 'position': i, 'question_name': f'Q{i}',
             'question_text': f'<p>Question {i} text</p>', 'keywords': f'topic{i}', 'answers': '[]'}
            for i in range(1, n + 1)]


def _fake_chat_client(fail_when):
    """Return a MagicMock client whose chat() raises ConnectionError when fail_when(user_prompt) is true.

    Successful calls return a reply that every generation step can parse.
    """
    import json as _json

    def chat(model=None, messages=None, options=None, **_kw):
        user = [m for m in messages if m['role'] == 'user'][-1]['content']
        if fail_when(user):
            raise ConnectionError("simulated network failure")
        last = user.strip().splitlines()[-1]
        if last.startswith('Tags:'):
            content = 'alpha, beta'
        elif last.startswith('Best assessment mode'):
            content = 'explain'
        elif 'must start with' in last:
            content = '1. Explain one.\n2. Explain two.\n3. Explain three.'
        elif last.startswith('Rubric JSON:'):
            content = _json.dumps({'canonical_answer': 'x', 'pass_criteria': ['y']})
        elif last.startswith('Exemplars JSON:'):
            content = _json.dumps({'exemplar_pass': 'p', 'exemplar_fail': 'f'})
        else:
            content = 'A short guide.'
        return {'message': {'content': content}}

    client = MagicMock()
    client.chat.side_effect = chat
    return client


class TestLLMAccountErrors:
    """401/402/403 from Ollama are account problems: stop at once instead of failing every call quietly."""

    @pytest.mark.parametrize('status', [401, 402, 403])
    def test_chat_with_retry_raises_account_error_without_retrying(self, status):
        """An account refusal raises LLMAccountError carrying Ollama's message, after one call."""
        import ollama
        import canvigator_llm
        client = MagicMock()
        client.chat.side_effect = ollama.ResponseError('Add usage credits', status)
        with pytest.raises(canvigator_llm.LLMAccountError) as exc:
            canvigator_llm._chat_with_retry(client, model='m', messages=[])
        assert client.chat.call_count == 1
        assert str(status) in str(exc.value)
        assert 'Add usage credits' in str(exc.value)

    def test_other_client_errors_are_unchanged(self):
        """A 404 (e.g. unknown model) still raises the original ResponseError after one call, not LLMAccountError."""
        import ollama
        import canvigator_llm
        client = MagicMock()
        client.chat.side_effect = ollama.ResponseError('model not found', 404)
        with pytest.raises(ollama.ResponseError) as exc:
            canvigator_llm._chat_with_retry(client, model='m', messages=[])
        assert not isinstance(exc.value, canvigator_llm.LLMAccountError)
        assert client.chat.call_count == 1   # a client error is not retried like a 5xx

    def test_tagging_stops_on_first_account_error(self, monkeypatch):
        """tag_questions raises on a 402 instead of logging it for every question."""
        import ollama
        import canvigator_llm
        client = MagicMock()
        client.chat.side_effect = ollama.ResponseError('Add usage credits', 402)
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: client)
        with pytest.raises(canvigator_llm.LLMAccountError):
            canvigator_llm.tag_questions(_gen_rows(3))
        assert client.chat.call_count == 1

    def test_generation_stops_on_first_account_error(self, monkeypatch):
        """generate_open_ended_questions raises on a 401 instead of emitting empty rows."""
        import ollama
        import canvigator_llm
        client = MagicMock()
        client.chat.side_effect = ollama.ResponseError('unauthorized', 401)
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: client)
        with pytest.raises(canvigator_llm.LLMAccountError):
            canvigator_llm.generate_open_ended_questions(_gen_rows(3))
        assert client.chat.call_count == 1


class TestTaggingFailureReporting:
    """Tagging (get-quiz-questions --tag) must not report success or save a file when it failed."""

    def _quiz(self, tmp_path, n=3):
        """Return a CanvigatorQuiz built without __init__, with n stub questions."""
        from canvigator_quiz import CanvigatorQuiz
        quiz = CanvigatorQuiz.__new__(CanvigatorQuiz)
        quiz.canvas_quiz = SimpleNamespace(id=999, assignment_id=1)
        quiz.config = SimpleNamespace(data_path=tmp_path, quiz_prefix='quiz')
        quiz.quiz_questions = [
            SimpleNamespace(id=100 + i, question_name=f'Q{i}', question_type='multiple_choice_question',
                            question_text=f'<p>Question {i} text</p>', points_possible=1.0, answers=[])
            for i in range(1, n + 1)
        ]
        return quiz

    def test_all_questions_untagged_raises_and_saves_nothing(self, tmp_path, monkeypatch):
        """When every tagging call fails, no *_questions_w_tags_* file is written."""
        import canvigator_llm
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: _fake_chat_client(lambda u: True))
        with pytest.raises(RuntimeError, match='all 3 questions'):
            self._quiz(tmp_path).getQuizQuestions(tag=True)
        assert list(tmp_path.glob('*questions_w_tags*')) == []

    def test_some_questions_untagged_saves_and_names_them(self, tmp_path, monkeypatch, caplog):
        """A partial failure still saves the file but warns which questions have no tags."""
        import canvigator_llm
        client = _fake_chat_client(lambda u: 'Question 2 text' in u)
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: client)
        with caplog.at_level('WARNING'):
            self._quiz(tmp_path).getQuizQuestions(tag=True)
        df = pd.read_csv(next(tmp_path.glob('*questions_w_tags*')))
        assert df['keywords'].isna().tolist() == [False, True, False]
        assert any('1 of 3 questions' in r.message and 'Q2' in r.message for r in caplog.records)

    @pytest.mark.parametrize('error, stops', [
        ("RuntimeError('Tagging failed for all 3 questions')", False),
        ("canvigator_llm.LLMAccountError('Ollama refused the request (HTTP 402)')", True),
    ])
    def test_all_flag_skips_a_failed_quiz_but_stops_on_account_error(self, error, stops, tmp_path):
        """Run the real canvigator.py for 'get-quiz-questions --all --tag' with three quizzes, the 2nd failing.

        A failed quiz is skipped and named, and the export goes on; an account error ends the run at that quiz.
        """
        import os
        import sys
        repo = Path(__file__).parent
        wrapper = tmp_path / 'run_cli.py'
        wrapper.write_text(
            "import runpy, sys\n"
            "from types import SimpleNamespace\n"
            "from unittest.mock import MagicMock\n"
            "import canvasapi, canvigator_utils as cu, canvigator_course as cc, canvigator_quiz as cq, canvigator_llm\n"
            "canvasapi.Canvas = MagicMock()\n"
            "cu.CanvigatorConfig = MagicMock()\n"
            "course_choice = MagicMock()\n"
            "course_choice.get_quizzes.return_value = [SimpleNamespace(title=t, published=True) for t in ('Quiz A', 'Quiz B', 'Quiz C')]\n"
            "cu.selectCourse = lambda canvas: course_choice\n"
            "cc.CanvigatorCourse = MagicMock()\n"
            "class FakeQuiz:\n"
            "    def __init__(self, canvas, course, q, config, **kwargs):\n"
            "        self.title = q.title\n"
            "    def getQuizQuestions(self, tag=False):\n"
            "        assert tag\n"
            "        if self.title == 'Quiz B':\n"
            f"            raise {error}\n"
            "        print(f'exported {self.title}')\n"
            "cq.CanvigatorQuiz = FakeQuiz\n"
            "sys.argv = ['canvigator.py', 'get-quiz-questions', '--all', '--tag']\n"
            f"runpy.run_path({str(repo / 'canvigator.py')!r}, run_name='__main__')\n"
        )
        env = {k: os.environ[k] for k in ('PATH', 'HOME', 'PYTHONHOME') if k in os.environ}
        env.update(CANVAS_URL='https://canvas.invalid', CANVAS_TOKEN='fake', PYTHONPATH=str(repo))
        # Run in tmp_path: the made-up warning and error this logs must not land in the repo's own log file.
        result = subprocess.run([sys.executable, str(wrapper)], capture_output=True, text=True,
                                cwd=tmp_path, env=env, timeout=30)
        out = result.stdout + result.stderr
        assert 'exported Quiz A' in result.stdout
        if stops:
            assert result.returncode != 0, out
            assert result.returncode == 1, out
            assert 'ERROR - Ollama refused the request (HTTP 402)' in result.stderr   # its message, without a traceback
            assert 'Traceback' not in result.stderr
            assert 'Quiz C' not in result.stdout
            assert '*** Done ***' not in result.stdout
        else:
            assert result.returncode == 0, out
            assert "WARNING: Skipped 'Quiz B': Tagging failed for all 3 questions" in result.stdout
            assert 'exported Quiz C' in result.stdout
            assert "1 of 3 quiz(zes) not exported: 'Quiz B'" in result.stdout
            assert '*** Done ***' in result.stdout


class TestGenerationFailureReporting:
    """Generation (generate-follow-up-questions) must not report success or save a file when it failed."""

    def _tagged_csv(self, tmp_path):
        """Write a 3-question *_questions_w_tags_* CSV and return its path."""
        path = tmp_path / 'quiz999_questions_w_tags_20260101.csv'
        pd.DataFrame(_gen_rows(3)).to_csv(path, index=False)
        return path

    def test_all_questions_failed_raises_and_saves_nothing(self, tmp_path, monkeypatch):
        """When no question gets any candidate, no *_open_ended_* file is written."""
        import canvigator_llm
        import canvigator_quiz
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: _fake_chat_client(lambda u: True))
        with pytest.raises(RuntimeError, match='any of the 3 questions'):
            canvigator_quiz.generateOpenEndedQuestions(self._tagged_csv(tmp_path))
        assert list(tmp_path.glob('*open_ended*')) == []

    def test_some_questions_failed_saves_and_names_them(self, tmp_path, monkeypatch, caplog):
        """A partial failure still saves all rows but warns which questions have no candidates."""
        import canvigator_llm
        import canvigator_quiz
        client = _fake_chat_client(lambda u: 'Question 2 text' in u)
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: client)
        with caplog.at_level('WARNING'):
            canvigator_quiz.generateOpenEndedQuestions(self._tagged_csv(tmp_path))
        df = pd.read_csv(next(tmp_path.glob('*open_ended*')))
        assert len(df) == 9
        assert df.groupby('position')['open_ended_question'].apply(lambda s: s.notna().any()).tolist() == [True, False, True]
        assert any('1 of 3 questions' in r.message and 'Q2' in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Empty CSV cells (read back by pandas as NaN) must not reach a prompt or the digest as "nan"
# ---------------------------------------------------------------------------

def _mentions_nan(text):
    """Return True when ``text`` has 'nan' as a word of its own (not inside e.g. 'dominant')."""
    import re
    return re.search(r'\bnan\b', text, re.IGNORECASE) is not None


class TestEmptyCellsAreNotNan:
    """An empty cell in a tagged or open-ended CSV comes back as NaN, which is truthy and formats as 'nan'."""

    OE_COLUMNS = ['selected_question', 'question_id', 'position', 'question_name', 'keywords', 'question_mode',
                  'est_difficulty', 'open_ended_question', 'assessment_guide', 'rubric_json', 'exemplar_pass',
                  'exemplar_pass_note', 'exemplar_fail', 'exemplar_fail_note', 'original_question_text']
    BLANKED = ['keywords', 'assessment_guide', 'rubric_json', 'exemplar_pass', 'exemplar_pass_note',
               'exemplar_fail', 'exemplar_fail_note', 'original_question_text']

    def _open_ended_row(self, data_path, legacy=False, **cells):
        """Save an open-ended CSV with one selected row for question 100 (text cells empty unless given) and load it back."""
        row = dict.fromkeys(self.OE_COLUMNS, '')
        row.update(selected_question=1, question_id=100, position=3, open_ended_question='Explain base cases.')
        row.update(cells)
        columns = [c for c in self.OE_COLUMNS if not (legacy and c == 'selected_question')]
        pd.DataFrame([row], columns=columns).to_csv(data_path / 'quiz3_999_open_ended_20260101.csv', index=False)
        return _bare_quiz(data_path)._loadOpenEndedQuestions()[100]

    @staticmethod
    def _grading_prompt(oe_row, tmp_path, monkeypatch):
        """Grade one made-up 'explain' reply against ``oe_row`` and return the prompt the model was given."""
        import json
        import canvigator_llm
        seen = []

        def chat(model=None, messages=None, **_kw):
            seen.append(messages[-1]['content'])
            return {'message': {'content': json.dumps({'result': 'pass', 'feedback': 'ok'})}}

        client = MagicMock()
        client.chat.side_effect = chat
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: client)
        monkeypatch.setattr(canvigator_llm, 'transcribe_audio', lambda *a, **k: 'the student transcript')
        audio = tmp_path / 'a.wav'
        audio.write_bytes(b'x' * 4096)
        reply = {'student_id': 1, 'student_name': 'Ann', 'question_id': 100, 'question_mode': 'explain', 'audio_path': str(audio)}
        canvigator_llm.assess_replies([reply], oe_row, n_consistency=1)
        assert len(seen) == 1
        return seen[0]

    @pytest.mark.parametrize('untagged', [(2,), (1, 2, 3)])
    def test_untagged_question_gets_no_keywords_line_in_generation_prompts(self, untagged, tmp_path, monkeypatch):
        """A question that failed tagging has an empty keywords cell: none of its prompts says 'Topic keywords: nan'."""
        import canvigator_llm
        import canvigator_quiz
        rows = _gen_rows(3)
        for row in rows:
            if row['position'] in untagged:
                row['keywords'] = ''
        path = tmp_path / 'quiz999_questions_w_tags_20260101.csv'
        pd.DataFrame(rows).to_csv(path, index=False)
        prompts = []
        client = _fake_chat_client(lambda user: prompts.append(user) or False)
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: client)
        canvigator_quiz.generateOpenEndedQuestions(path)
        assert len(prompts) == 33   # per question: classify, candidates, then a guide, rubric and exemplars for each of 3
        assert not [p for p in prompts if _mentions_nan(p)]
        for position in (1, 2, 3):
            mine = [p for p in prompts if f'Question {position} text' in p]
            assert len(mine) == 11
            with_keywords = [p for p in mine if p.startswith(f'Topic keywords: topic{position}\n')]
            assert len(with_keywords) == (0 if position in untagged else 11)
            if position in untagged:
                assert not [p for p in mine if 'Topic keywords' in p]
        saved = pd.read_csv(next(tmp_path.glob('*open_ended*')))
        assert len(saved) == 9
        assert saved['keywords'].isna().tolist() == [position in untagged for position in (1, 2, 3) for _ in range(3)]

    @pytest.mark.parametrize('legacy', [False, True])
    def test_open_ended_row_is_loaded_with_empty_text_not_nan(self, legacy, tmp_path):
        """Empty text cells of the open-ended CSV load as '' (also in the old one-row-per-question format); the rest is untouched."""
        row = self._open_ended_row(tmp_path, legacy=legacy)
        assert {column: row[column] for column in self.BLANKED} == dict.fromkeys(self.BLANKED, '')
        assert row['question_mode'] == 'explain'   # an empty mode means 'explain' for every task that reads the row
        assert row['open_ended_question'] == 'Explain base cases.'
        assert int(row['question_id']) == 100 and int(row['position']) == 3
        if not legacy:
            assert int(row['selected_question']) == 1

    def test_filled_cells_are_loaded_unchanged(self, tmp_path):
        """Only empty cells are blanked: text that is there stays as written."""
        row = self._open_ended_row(tmp_path, keywords='recursion, base case', question_mode='draw',
                                   assessment_guide='Look for a base case.', exemplar_pass='It stops at n == 0.')
        assert (row['keywords'], row['question_mode']) == ('recursion, base case', 'draw')
        assert (row['assessment_guide'], row['exemplar_pass']) == ('Look for a base case.', 'It stops at n == 0.')
        assert row['exemplar_fail'] == ''

    def test_grading_prompt_leaves_out_what_the_row_does_not_have(self, tmp_path, monkeypatch):
        """Empty keywords, guide, examples and original question: the grading prompt has none of those lines, and no 'nan'."""
        prompt = self._grading_prompt(self._open_ended_row(tmp_path, question_mode='explain'), tmp_path, monkeypatch)
        assert not _mentions_nan(prompt)
        for absent in ('Topic keywords', 'Original quiz question', 'Assessment guide', 'Calibration exemplars',
                       'Passing example', 'Failing example'):
            assert absent not in prompt
        assert 'Follow-up question asked: Explain base cases.' in prompt
        assert 'the student transcript' in prompt

    def test_grading_prompt_keeps_what_the_row_has(self, tmp_path, monkeypatch):
        """A row with keywords, a guide and one example still gives the model those lines (and no line for the empty example)."""
        oe_row = self._open_ended_row(tmp_path, question_mode='explain', keywords='recursion', assessment_guide='Look for a base case.',
                                      exemplar_pass='It stops at n == 0.', original_question_text='What ends the recursion?')
        prompt = self._grading_prompt(oe_row, tmp_path, monkeypatch)
        assert 'Topic keywords: recursion' in prompt
        assert 'Original quiz question: What ends the recursion?' in prompt
        assert 'Assessment guide (instructor framing): Look for a base case.' in prompt
        assert 'Passing example: "It stops at n == 0."' in prompt
        assert 'Failing example' not in prompt and not _mentions_nan(prompt)

    @pytest.mark.parametrize('mode_cell', ['', '  '])
    def test_empty_question_mode_loads_as_explain(self, mode_cell, tmp_path):
        """An empty or blank mode cell loads as 'explain'; a mode that is there is unchanged."""
        assert self._open_ended_row(tmp_path, question_mode=mode_cell)['question_mode'] == 'explain'
        assert self._open_ended_row(tmp_path, question_mode='draw')['question_mode'] == 'draw'

    def test_file_without_a_question_mode_column_still_loads(self, tmp_path):
        """An open-ended CSV that has no question_mode column at all loads as before (the tasks default to 'explain')."""
        pd.DataFrame([{'selected_question': 1, 'question_id': 100, 'open_ended_question': 'Explain base cases.'}]).to_csv(
            tmp_path / 'quiz3_999_open_ended_20260101.csv', index=False)
        row = _bare_quiz(tmp_path)._loadOpenEndedQuestions()[100]
        assert row['open_ended_question'] == 'Explain base cases.' and 'question_mode' not in row

    def _send_follow_up(self, tmp_path, rows, capsys):
        """Run send-follow-up-question for real ('y' at each prompt, fake Canvas) on made-up open-ended rows.

        Student 1 missed question 100. Returns the quiz and what was printed.
        """
        quiz = _followup_quiz(tmp_path)
        pd.DataFrame(rows).to_csv(tmp_path / 'quiz3_999_open_ended_20260101.csv', index=False)
        quiz._tryLoadRecentSubmissions = lambda: True
        quiz.all_subs_by_question = pd.DataFrame([{'id': 1, 'attempt': 1, 'question_id': 100, 'points': 0.0}])
        quiz.canvas_course.canvas_course.course_code = 'CS 101'
        quiz.canvas.create_conversation.return_value = [SimpleNamespace(id=511)]
        with patch('builtins.input', return_value='y'):
            quiz.sendFollowUpQuestions()
        return quiz, capsys.readouterr().out

    def test_send_records_explain_for_an_empty_mode_cell(self, tmp_path, capsys):
        """send-follow-up-question shows and records the mode of a row with an empty mode cell as 'explain'."""
        row = {'selected_question': 1, 'question_id': 100, 'question_mode': '', 'open_ended_question': 'Explain base cases.',
               'keywords': 'recursion', 'original_question_text': 'orig'}
        quiz, out = self._send_follow_up(tmp_path, [row], capsys)
        assert quiz.canvas.create_conversation.call_count == 1
        record = pd.read_csv(next(tmp_path.glob('quiz3_999_followup_sent_*.csv')))
        assert record['question_mode'].tolist() == ['explain']
        assert 'Mode: explain' in out

    @pytest.mark.parametrize('row_mode_cell, recorded_mode, graded_as', [
        ('', float('nan'), 'explain'), ('explain', float('nan'), 'explain'), ('draw', float('nan'), 'explain'),
        ('explain', 'draw', 'draw'), ('draw', 'explain', 'explain'),
    ])
    def test_reply_with_an_empty_recorded_mode_is_graded_as_explain(self, row_mode_cell, recorded_mode, graded_as, tmp_path, monkeypatch):
        """An empty mode in the send record means the voice instructions went out, so the reply is graded as 'explain'.

        That holds whatever the row's mode is now. A mode that was recorded is kept.
        """
        import json
        import canvigator_llm
        oe_row = self._open_ended_row(tmp_path, question_mode=row_mode_cell)
        calls = []

        def chat(model=None, messages=None, **_kw):
            calls.append(messages[-1])
            return {'message': {'content': json.dumps({'result': 'pass', 'feedback': 'ok'})}}

        client = MagicMock()
        client.chat.side_effect = chat
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: client)
        monkeypatch.setattr(canvigator_llm, 'transcribe_audio', lambda *a, **k: 'the student transcript')
        media = tmp_path / 'reply.bin'
        media.write_bytes(b'x' * 4096)
        reply = {'student_id': 1, 'student_name': 'Ann', 'question_id': 100, 'question_mode': recorded_mode,
                 'audio_path': str(media), 'attachment_path': str(media), 'conversation_id': 511, 'message_id': 9}
        results = _bare_quiz(tmp_path)._assessQuestionReplies(100, [reply], oe_row, None, 'm', False, {})
        assert [(r['question_mode'], r['result']) for r in results] == [(graded_as, 'pass')]
        assert len(calls) == 3   # graded by the model (three self-consistency runs), not skipped for lack of media
        assert ('the student transcript' in calls[0]['content']) == (graded_as == 'explain')

    @pytest.mark.parametrize('value, text', [
        (None, ''), (float('nan'), ''), (pd.NA, ''), ('', ''), ('   ', ''), ('  It stops.  ', 'It stops.'),
        (0, '0'), (0.67, '0.67'), (False, 'False'),
    ])
    def test_cell_text(self, value, text):
        """cell_text gives '' for every kind of empty cell, and the stripped text of anything else (0 and False included)."""
        from canvigator_utils import cell_text
        assert cell_text(value) == text
        if isinstance(value, float):
            assert cell_text(pd.Series([value]).iloc[0]) == text   # the numpy float a DataFrame hands back

    def test_blank_empty_cells_changes_only_the_empty_cells_of_the_named_columns(self):
        """Values that are there keep their type; columns that are not named, or not in the file, are left alone."""
        from canvigator_utils import blank_empty_cells
        df = pd.DataFrame({'keywords': ['loops', None], 'points': [1.5, float('nan')], 'other': [float('nan'), 'x']})
        assert blank_empty_cells(df, ['keywords', 'points', 'not_in_the_file']) is df
        assert df['keywords'].tolist() == ['loops', '']
        assert df['points'].tolist() == [1.5, ''] and isinstance(df['points'][0], float)
        assert pd.isna(df['other'][0])

    def _assessments_from_csv(self, tmp_path, rows):
        """Round-trip made-up assessment rows through a CSV, so empty cells come back as pandas reads them."""
        path = tmp_path / 'assessments.csv'
        pd.DataFrame(rows).to_csv(path, index=False)
        return pd.read_csv(path)

    def test_approved_example_without_a_transcript_is_left_out(self, tmp_path):
        """A sent assessment with an empty transcript is no calibration example; empty feedback stays empty, not 'nan'."""
        import canvigator_llm
        base = {'question_id': 100, 'sent_assessment': 1, 'question_mode': 'explain'}
        df = self._assessments_from_csv(tmp_path, [
            dict(base, student_id=1, result='pass', transcript='', feedback='Graded by hand.'),
            dict(base, student_id=2, result='pass', transcript='It stops at n == 0.', feedback=''),
            dict(base, student_id=3, result='fail', transcript='It never stops.', feedback='No base case named.'),
        ])
        examples = _bare_quiz(tmp_path)._collectLockedExamples(df, 100)
        assert examples == [
            {'response': 'It stops at n == 0.', 'result': 'pass', 'feedback': ''},
            {'response': 'It never stops.', 'result': 'fail', 'feedback': 'No base case named.'},
        ]
        assert not _mentions_nan(canvigator_llm._render_locked_examples_block(examples))

    def test_digest_theme_prompt_has_no_nan_for_empty_cells(self, tmp_path):
        """Empty result, confidence, transcript and feedback cells of the assessments CSV are left out of the digest's prompt."""
        from canvigator_digest import _buildFollowupThemePrompt
        rows = self._assessments_from_csv(tmp_path, [
            {'student_id': 1, 'result': 'fail', 'confidence': '', 'transcript': '', 'feedback': ''},
            {'student_id': 2, 'result': 'fail', 'confidence': 'high', 'transcript': 'It never stops.', 'feedback': 'No base case.'},
            {'student_id': 3, 'result': '', 'confidence': 'borderline', 'transcript': '', 'feedback': ''},
        ]).to_dict('records')
        prompt = _buildFollowupThemePrompt('quiz3', 100, rows, 'explain')
        assert not _mentions_nan(prompt)
        assert 'Student 1 (result=fail):' in prompt
        assert 'Student 2 (result=fail, confidence=high):' in prompt
        assert 'Student 3 (confidence=borderline):' in prompt
        assert 'Transcript: It never stops.' in prompt and 'Grader feedback: No base case.' in prompt
        assert prompt.count('Transcript:') == 1 and prompt.count('Grader feedback:') == 1

        drawing_prompt = _buildFollowupThemePrompt('quiz3', 100, rows, 'draw')   # this mode has no transcripts
        assert not _mentions_nan(drawing_prompt)
        assert 'Student 3 (confidence=borderline):' in drawing_prompt
        assert drawing_prompt.count('Grader feedback:') == 1 and 'Transcript:' not in drawing_prompt

    def test_empty_question_mode_does_not_break_the_rubric_parser(self, tmp_path):
        """An empty question_mode cell used to raise AttributeError ('float' has no 'strip') when grading began."""
        import canvigator_llm
        _rubric, exemplars, mode = canvigator_llm._parse_rubric_from_row(self._open_ended_row(tmp_path))
        assert mode == 'explain'
        assert set(exemplars.values()) == {''}

    def _write_open_ended(self, data_path, rows, legacy=False):
        """Save an open-ended CSV from (selected_question, question_id, open_ended_question) tuples."""
        frame = pd.DataFrame([{'selected_question': sel, 'question_id': qid, 'question_mode': 'explain',
                               'open_ended_question': text, 'keywords': 'k', 'original_question_text': 'orig'}
                              for sel, qid, text in rows])
        if legacy:
            frame = frame.drop(columns='selected_question')
        frame.to_csv(data_path / 'quiz3_999_open_ended_20260101.csv', index=False)

    @pytest.mark.parametrize('text', ['', '   '])
    def test_selected_row_without_a_question_is_skipped_and_named(self, text, tmp_path, caplog):
        """A selected row whose question cell is empty is not used; one warning says why, and other questions still load."""
        self._write_open_ended(tmp_path, [(1, 100, text), (0, 100, 'Explain it.'), (0, 100, ''), (1, 200, 'Draw a heap.')])
        with caplog.at_level('WARNING'):
            rows = _bare_quiz(tmp_path)._loadOpenEndedQuestions()
        assert list(rows) == [200]
        assert rows[200]['open_ended_question'] == 'Draw a heap.'
        # One warning, not also "no `selected_question` row marked" for the same question. Its wording prepares the
        # tasks' own next line ("No `selected_question=1` rows found"), which would otherwise contradict it.
        assert [r.message for r in caplog.records] == [
            "quiz3_999_open_ended_20260101.csv: question_id(s) [100]: a row marked selected_question=1 has no question "
            "text, so it is ignored as if it were not marked. Fill in its question or select another candidate."]

    @pytest.mark.parametrize('rows', [[(1, 100, 'Explain it.'), (1, 100, '')], [(1, 100, ''), (1, 100, 'Explain it.')]])
    def test_selected_row_without_a_question_does_not_hide_another_selected_row(self, rows, tmp_path, caplog):
        """Two rows selected for one question, one of them empty, in either order: the one with a question is used."""
        self._write_open_ended(tmp_path, rows)
        with caplog.at_level('WARNING'):
            loaded = _bare_quiz(tmp_path)._loadOpenEndedQuestions()
        assert loaded[100]['open_ended_question'] == 'Explain it.'
        assert len(caplog.records) == 1 and 'is ignored as if it were not marked' in caplog.records[0].message

    def test_unselected_empty_candidates_are_not_reported(self, tmp_path, caplog):
        """Empty rows that are not selected (generation pads a short list with them) raise no warning."""
        self._write_open_ended(tmp_path, [(1, 100, 'Explain it.'), (0, 100, ''), (0, 100, '')])
        with caplog.at_level('WARNING'):
            rows = _bare_quiz(tmp_path)._loadOpenEndedQuestions()
        assert list(rows) == [100] and caplog.records == []

    def test_old_format_row_without_a_question_is_skipped_and_named(self, tmp_path, caplog):
        """In the old one-row-per-question format, a row with an empty question is skipped the same way."""
        self._write_open_ended(tmp_path, [(1, 100, ''), (1, 200, 'Draw a heap.')], legacy=True)
        with caplog.at_level('WARNING'):
            rows = _bare_quiz(tmp_path)._loadOpenEndedQuestions()
        assert list(rows) == [200]
        assert len(caplog.records) == 1
        message = caplog.records[0].message
        assert message.endswith('question_id(s) [100]: the row has no question text, so it is ignored.')
        assert 'selected' not in message and 'candidate' not in message   # this format has neither

    def test_no_assignment_is_created_from_a_selected_row_without_a_question(self, tmp_path, capsys):
        """create-follow-up-assignment used to offer an assignment whose question text was 'nan'; now it creates nothing."""
        import canvigator_followup as cf
        quiz = _followup_quiz(tmp_path)
        self._write_open_ended(tmp_path, [(1, 100, ''), (0, 100, 'Explain it.')])
        with patch('builtins.input', side_effect=AssertionError('nothing should be asked')):
            cf.createFollowUpAssignment(quiz)
        quiz.canvas_course.canvas_course.create_assignment.assert_not_called()
        out = capsys.readouterr().out
        assert 'No `selected_question=1` rows found' in out
        assert not _mentions_nan(out)

    @pytest.mark.parametrize('selected_text, n_sent', [('Explain it.', 1), ('', 0)])
    def test_no_follow_up_is_sent_from_a_selected_row_without_a_question(self, selected_text, n_sent, tmp_path, capsys):
        """send-follow-up-question used to end in a TypeError on such a row; now it sends nothing.

        The same run with a question in the selected row does send, so "nothing sent" is not an accident of the setup.
        """
        rows = [{'selected_question': sel, 'question_id': 100, 'question_mode': 'explain', 'open_ended_question': text,
                 'keywords': 'k', 'original_question_text': 'orig'} for sel, text in ((1, selected_text), (0, 'Explain something else.'))]
        quiz, out = self._send_follow_up(tmp_path, rows, capsys)
        assert quiz.canvas.create_conversation.call_count == n_sent
        assert ('No `selected_question=1` rows found' in out) == (n_sent == 0)
        assert not _mentions_nan(out)

    def test_replies_to_a_question_whose_selected_row_has_no_text_are_not_graded(self, tmp_path, capsys, monkeypatch):
        """assess-replies skips the replies to such a question (no model call) and says which question."""
        import canvigator_llm
        quiz = _followup_quiz(tmp_path)
        self._write_open_ended(tmp_path, [(1, 100, ''), (0, 100, 'Explain it.')])
        pd.DataFrame([{'student_id': 1, 'student_name': 'Ann Lee', 'question_id': 100, 'question_mode': 'explain',
                       'conversation_id': 511, 'message_id': 9, 'reply_text': '', 'audio_path': 'a.wav',
                       'attachment_path': '', 'latest': True}]).to_csv(
            tmp_path / 'quiz3_999_followup_replies_20260102.csv', index=False)
        monkeypatch.setattr(canvigator_llm, 'assess_replies', MagicMock(side_effect=AssertionError('nothing should be graded')))
        quiz.getFollowUpReplies = lambda **_kw: None   # the replies file above stands in for the fetch from Canvas
        quiz.assessFollowUpReplies()
        assert 'No selected open-ended question found for question_id 100' in capsys.readouterr().out

    def test_digest_does_not_count_misses_on_a_tag_called_nan(self, tmp_path):
        """A missed question with an empty keywords cell adds no tag to the digest's miss counts."""
        from datetime import date
        from canvigator_digest import _loadQuizMisses
        pd.DataFrame([
            {'question_id': 100, 'position': 1, 'keywords': 'loops, lists'},
            {'question_id': 200, 'position': 2, 'keywords': ''},
        ]).to_csv(tmp_path / 'quiz3_999_questions_w_tags_20260101.csv', index=False)
        pd.DataFrame([
            {'id': 1, 'question_id': 100, 'points': 0.0, 'points_possible': 1.0},
            {'id': 1, 'question_id': 200, 'points': 0.0, 'points_possible': 1.0},
        ]).to_csv(tmp_path / 'quiz3_999_all_subs_by_question_20260510.csv', index=False)
        result = _loadQuizMisses(tmp_path, date(2026, 4, 1))
        assert len(result) == 1
        assert dict(result[0]['n_missed_per_tag']) == {'loops': 1, 'lists': 1}


class TestAccountErrorReporting:
    """How an Ollama account error (rejected key, no credit) reads to the instructor."""

    def test_hint_does_not_tell_every_user_to_check_the_key(self):
        """The local grading path has no key, so the hint names OLLAMA_API_KEY only as something for cloud models."""
        import ollama
        import canvigator_llm
        client = MagicMock()
        client.chat.side_effect = ollama.ResponseError('unauthorized', 401)
        with pytest.raises(canvigator_llm.LLMAccountError) as exc:
            canvigator_llm._chat_with_retry(client, model='m', messages=[])
        message = str(exc.value)
        assert message.endswith('Check your Ollama account; for a cloud model, also check OLLAMA_API_KEY.')
        assert 'Check OLLAMA_API_KEY and' not in message

    ACCOUNT_ERROR = "canvigator_llm.LLMAccountError('Ollama refused the request (HTTP 402): Add usage credits.')"

    @pytest.mark.parametrize('argv, error, traceback_expected', [
        (['generate-follow-up-questions'], ACCOUNT_ERROR, False),
        (['get-quiz-questions', '--tag'], ACCOUNT_ERROR, False),
        (['generate-follow-up-questions'], "RuntimeError('some other failure')", True),
    ])
    def test_cli_ends_an_account_error_with_its_message_not_a_traceback(self, argv, error, traceback_expected, tmp_path):
        """Run the real canvigator.py (Canvas and the task faked): an account error prints its message and exits 1."""
        import os
        import sys
        repo = Path(__file__).parent
        wrapper = tmp_path / 'run_cli.py'
        wrapper.write_text(
            "import runpy, sys\n"
            "from types import SimpleNamespace\n"
            "from unittest.mock import MagicMock\n"
            "import canvasapi, canvigator_llm, canvigator_utils as cu, canvigator_course as cc, canvigator_quiz as cq\n"
            "canvasapi.Canvas = MagicMock()\n"
            "cu.CanvigatorConfig = MagicMock()\n"
            "course_choice = MagicMock()\n"
            "course_choice.get_quizzes.return_value = [SimpleNamespace(title='Quiz A', published=True)]\n"
            "cu.selectCourse = lambda canvas: course_choice\n"
            "cu.selectFromList = lambda items, kind: items[0]\n"
            "cc.CanvigatorCourse = MagicMock()\n"
            "cu.selectCSVFromList = lambda *a, **k: 'tagged.csv'\n"
            "def fail(*args, **kwargs):\n"
            "    sys.stdout.write('\\r  spinner line left open  ')\n"
            f"    raise {error}\n"
            "cq.generateOpenEndedQuestions = fail\n"
            "cq.CanvigatorQuiz = lambda *a, **k: SimpleNamespace(getQuizQuestions=fail)\n"
            f"sys.argv = ['canvigator.py'] + {argv!r}\n"
            f"runpy.run_path({str(repo / 'canvigator.py')!r}, run_name='__main__')\n"
        )
        env = {k: os.environ[k] for k in ('PATH', 'HOME', 'PYTHONHOME') if k in os.environ}
        # Unbuffered and into one pipe, so stdout and stderr arrive in the order a terminal would show them.
        env.update(CANVAS_URL='https://canvas.invalid', CANVAS_TOKEN='fake', PYTHONPATH=str(repo), PYTHONUNBUFFERED='1')
        # Run in tmp_path, so the log line this writes doesn't land in the repo's own log file.
        result = subprocess.run([sys.executable, str(wrapper)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                cwd=tmp_path, env=env, timeout=30)
        out = result.stdout
        assert result.returncode == 1, out
        assert '*** Done ***' not in out
        assert ('Traceback' in out) == traceback_expected
        if traceback_expected:
            assert 'RuntimeError: some other failure' in out   # any other error still ends as before
        else:
            # The open spinner line is ended first, so the error starts on a line of its own.
            assert 'spinner line left open  \nERROR - Ollama refused the request (HTTP 402): Add usage credits.\n' in out
            assert '*** Stopped: see the error above ***' in out
            log = next(tmp_path.glob('canvigator_*.log')).read_text()
            assert 'ERROR - Ollama refused the request (HTTP 402): Add usage credits.' in log   # in the log file too


# ---------------------------------------------------------------------------
# 5xx retries, later generation steps stopping on account errors, missing rubric/exemplar report
# ---------------------------------------------------------------------------

class TestServerErrorRetries:
    """5xx errors are retried with backoff, up to 4 calls in all (unchanged from main; pinned here)."""

    def _err(self, status=503):
        import ollama
        return ollama.ResponseError('service unavailable', status)

    def test_server_error_every_time_raises_after_four_calls(self, monkeypatch):
        """Four 5xx replies in a row -> the original ResponseError after exactly 4 calls."""
        import ollama
        import canvigator_llm
        monkeypatch.setattr(canvigator_llm.time, 'sleep', lambda s: None)
        client = MagicMock()
        client.chat.side_effect = self._err()
        with pytest.raises(ollama.ResponseError):
            canvigator_llm._chat_with_retry(client, model='m', messages=[])
        assert client.chat.call_count == 4

    def test_three_server_errors_then_reply_succeeds(self, monkeypatch):
        """Three 5xx then a reply -> the reply, with growing waits between tries."""
        import canvigator_llm
        waits = []
        monkeypatch.setattr(canvigator_llm.time, 'sleep', waits.append)
        client = MagicMock()
        client.chat.side_effect = [self._err(), self._err(500), self._err(502), {'message': {'content': 'ok'}}]
        assert canvigator_llm._chat_with_retry(client, model='m', messages=[]) == {'message': {'content': 'ok'}}
        assert client.chat.call_count == 4
        assert waits == [1.0, 2.0, 4.0]


class TestLaterStepsStopOnAccountError:
    """An account error in any generation step stops the run, not just in the first (classify) call."""

    @pytest.mark.parametrize('step', ['candidates', 'guide', 'rubric', 'exemplars'])
    def test_later_generation_steps_also_stop(self, monkeypatch, step):
        """An account error in the candidates, guide, rubric or exemplar step stops the run (not just classify)."""
        import canvigator_llm

        def fail_when(user):
            """True for this step's prompt (same prompt endings _fake_chat_client answers by)."""
            last = user.strip().splitlines()[-1]
            if step == 'candidates':
                return 'must start with' in last
            if step == 'rubric':
                return last.startswith('Rubric JSON:')
            if step == 'exemplars':
                return last.startswith('Exemplars JSON:')
            other = ('Tags:', 'Best assessment mode', 'Rubric JSON:', 'Exemplars JSON:')
            return not last.startswith(other) and 'must start with' not in last

        client = _fake_chat_client(lambda u: False)
        ok_chat = client.chat.side_effect

        def chat(**kw):
            user = [m for m in kw['messages'] if m['role'] == 'user'][-1]['content']
            if fail_when(user):
                raise canvigator_llm.LLMAccountError('simulated: Ollama refused the request (HTTP 402)')
            return ok_chat(**kw)

        client.chat.side_effect = chat
        monkeypatch.setattr(canvigator_llm, '_chat_with_retry', lambda c, **kw: c.chat(**kw))
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: client)
        with pytest.raises(canvigator_llm.LLMAccountError):
            canvigator_llm.generate_open_ended_questions(_gen_rows(2))


class TestMissingRubricAndExemplarReport:
    """generate-follow-up-questions names candidates whose rubric or example answers came back empty."""

    def test_missing_rubric_or_exemplars_are_named(self, tmp_path, monkeypatch, caplog):
        """A candidate with an empty rubric and one with empty exemplars are both listed in one warning."""
        import canvigator_llm
        import canvigator_quiz
        path = tmp_path / 'quiz999_questions_w_tags_20260101.csv'
        pd.DataFrame(_gen_rows(2)).to_csv(path, index=False)
        state = {'rubric': 0, 'exemplars': 0}

        def fail_some(user):
            last = user.strip().splitlines()[-1]
            for kind, marker in (('rubric', 'Rubric JSON:'), ('exemplars', 'Exemplars JSON:')):
                if last.startswith(marker):
                    state[kind] += 1
                    # 2nd rubric call (Q1 candidate 2) and 6th exemplars call (Q2 candidate 3) fail
                    return (kind, state[kind]) in (('rubric', 2), ('exemplars', 6))
            return False

        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: _fake_chat_client(fail_some))
        with caplog.at_level('WARNING'):
            canvigator_quiz.generateOpenEndedQuestions(path)
        msgs = [r.message for r in caplog.records if 'missing a rubric, assessment guide or example answers' in r.message]
        assert len(msgs) == 1
        assert '2 of 6 candidates' in msgs[0]
        assert 'Q1 candidate 2' in msgs[0] and 'Q2 candidate 3' in msgs[0]

    def test_either_missing_example_answer_is_named(self, caplog):
        """A candidate missing only its failing example, or only its passing one, is named; a complete one isn't."""
        import json
        from canvigator_quiz import _warnMissingRubricsOrExemplars
        rubric = json.dumps({'canonical_answer': 'x', 'pass_criteria': ['y']})
        rows = [
            {'open_ended_question': 'Explain A.', 'position': 1, 'rubric_json': rubric, 'exemplar_pass': 'p', 'exemplar_fail': '',
             'assessment_guide': 'g'},
            {'open_ended_question': 'Explain B.', 'position': 1, 'rubric_json': rubric, 'exemplar_pass': '', 'exemplar_fail': 'f',
             'assessment_guide': 'g'},
            {'open_ended_question': 'Explain C.', 'position': 1, 'rubric_json': rubric, 'exemplar_pass': 'p', 'exemplar_fail': 'f',
             'assessment_guide': 'g'},
        ]
        with caplog.at_level('WARNING'):
            _warnMissingRubricsOrExemplars(rows)
        msgs = [r.message for r in caplog.records if 'missing a rubric, assessment guide or example answers' in r.message]
        assert len(msgs) == 1
        assert '2 of 3 candidates' in msgs[0]
        assert 'Q1 candidate 1' in msgs[0] and 'Q1 candidate 2' in msgs[0] and 'Q1 candidate 3' not in msgs[0]

    def test_missing_assessment_guide_is_named(self, caplog):
        """A failed guide call leaves the guide empty: that candidate is named; one with every part isn't."""
        import json
        from canvigator_quiz import _warnMissingRubricsOrExemplars
        rubric = json.dumps({'canonical_answer': 'x', 'pass_criteria': ['y']})
        full = {'open_ended_question': 'Explain A.', 'position': 2, 'rubric_json': rubric,
                'exemplar_pass': 'p', 'exemplar_fail': 'f', 'assessment_guide': 'g'}
        rows = [full, {**full, 'open_ended_question': 'Explain B.', 'assessment_guide': ''}]
        with caplog.at_level('WARNING'):
            _warnMissingRubricsOrExemplars(rows)
        msgs = [r.message for r in caplog.records if 'missing a rubric, assessment guide or example answers' in r.message]
        assert len(msgs) == 1
        assert '1 of 2 candidates is missing' in msgs[0] and 'Q2 candidate 2' in msgs[0] and 'Q2 candidate 1' not in msgs[0]
        assert 'guide' in msgs[0]

    def test_complete_output_has_no_missing_warning(self, tmp_path, monkeypatch, caplog):
        """When every candidate has a rubric and exemplars, no such warning is logged."""
        import canvigator_llm
        import canvigator_quiz
        path = tmp_path / 'quiz999_questions_w_tags_20260101.csv'
        pd.DataFrame(_gen_rows(2)).to_csv(path, index=False)
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: _fake_chat_client(lambda u: False))
        with caplog.at_level('WARNING'):
            canvigator_quiz.generateOpenEndedQuestions(path)
        assert not any('missing a rubric' in r.message for r in caplog.records)


class TestGenerationMessagesNameQuestionsByPosition:
    """Per-call generation warnings say 'Q2 (id 102)', as the end-of-run summaries do; the spinner counts failures."""

    ROW = {'question_id': 102, 'position': 2, 'question_name': 'Q2', 'question_text': '<p>Question 2 text</p>',
           'keywords': 'topic2', 'answers': '[]'}

    @staticmethod
    def _failing_client():
        client = MagicMock()
        client.chat.side_effect = ConnectionError('server unreachable')
        return client

    @pytest.mark.parametrize('call', [
        lambda m, row, c: m.tag_question(row, c, 'model'),
        lambda m, row, c: m.classify_question_mode(row, c, 'model'),
        lambda m, row, c: m.generate_open_ended_candidates(row, c, 'model', 'explain'),
        lambda m, row, c: m.generate_assessment_guide(row, c, 'model', 'explain', 'Explain it.'),
        lambda m, row, c: m.generate_structured_rubric(row, c, 'model', 'explain', 'Explain it.'),
        lambda m, row, c: m.generate_exemplars(row, c, 'model', 'explain', 'Explain it.',
                                               {'canonical_answer': 'x', 'pass_criteria': ['y']}),
    ])
    def test_failed_call_names_the_question_by_position(self, call, caplog):
        """A failed model call for question id 102 at position 2 is reported as 'Q2 (id 102)'."""
        import canvigator_llm
        with caplog.at_level('WARNING'):
            call(canvigator_llm, dict(self.ROW), self._failing_client())
        msgs = [r.message for r in caplog.records if 'failed for' in r.message]
        assert msgs and all('Q2 (id 102)' in m for m in msgs), [r.message for r in caplog.records]

    def test_no_candidates_warning_names_the_question_by_position(self, monkeypatch, caplog):
        """Q2's candidate call fails -> 'No candidates generated for Q2 (id 102)'."""
        import canvigator_llm
        monkeypatch.setattr(canvigator_llm, '_make_client',
                            lambda cloud=False: _fake_chat_client(lambda u: 'Question 2 text' in u))
        with caplog.at_level('WARNING'):
            canvigator_llm.generate_open_ended_questions(_gen_rows(3))
        assert any('No candidates generated for Q2 (id 102)' in r.message for r in caplog.records), \
            [r.message for r in caplog.records]

    def test_skipped_question_warning_names_the_question_by_position(self, monkeypatch, caplog):
        """An unexpected error for Q2 in the per-question loop -> 'Q2 (id 102) failed and was skipped'."""
        import canvigator_llm
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: _fake_chat_client(lambda u: False))
        real_classify = canvigator_llm.classify_question_mode

        def classify(row, client, model):
            if row.get('question_id') == 102:
                raise ValueError('unexpected')
            return real_classify(row, client, model)

        monkeypatch.setattr(canvigator_llm, 'classify_question_mode', classify)
        with caplog.at_level('WARNING'):
            canvigator_llm.generate_open_ended_questions(_gen_rows(3))
        assert any('Q2 (id 102) failed and was skipped' in r.message for r in caplog.records), \
            [r.message for r in caplog.records]

    def test_spinner_counts_only_the_questions_that_were_tagged(self, monkeypatch):
        """3 questions, Q2's tagging fails -> 'Tagged 2 of 3 questions', not 'Tagged 3 questions'."""
        import canvigator_llm
        monkeypatch.setattr(canvigator_llm, '_make_client',
                            lambda cloud=False: _fake_chat_client(lambda u: 'Question 2 text' in u))
        done = []
        canvigator_llm.tag_questions(_gen_rows(3), progress=(lambda i, msg: None, done.append))
        assert done == ['Tagged 2 of 3 questions']

    def test_spinner_wording_unchanged_when_all_were_tagged(self, monkeypatch):
        """Every question tagged -> 'Tagged 3 questions'."""
        import canvigator_llm
        monkeypatch.setattr(canvigator_llm, '_make_client', lambda cloud=False: _fake_chat_client(lambda u: False))
        done = []
        canvigator_llm.tag_questions(_gen_rows(3), progress=(lambda i, msg: None, done.append))
        assert done == ['Tagged 3 questions']


class TestFetchSubmissionsProgressLabel:
    """The 'Fetching submissions' spinner never shows a count above its total (e.g. 'student 1/0')."""

    @pytest.mark.parametrize('i, n_total, expected', [
        (0, 3, 'student 1/3'),
        (2, 3, 'student 3/3'),
        (0, 0, 'student 1'),    # the Test Student isn't in the quiz report's student count
        (3, 3, 'student 4'),
    ])
    def test_label(self, i, n_total, expected):
        """Shows 'i/total' while the count fits, and just the count once it doesn't."""
        from canvigator_quiz import _fetchProgressLabel
        assert _fetchProgressLabel(i, n_total).rstrip() == f"Fetching submissions... {expected}"

    def test_short_label_is_padded_over_the_previous_one(self):
        """'student 31' after 'student 30/30' is padded, so the spinner's carriage-return overwrite leaves no stray characters."""
        from canvigator_quiz import _fetchProgressLabel
        assert len(_fetchProgressLabel(30, 30)) >= len(_fetchProgressLabel(29, 30))
