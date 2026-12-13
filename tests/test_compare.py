"""Unit tests for the output comparison helpers."""

from compare import CompareResult, diff_rows, diff_trees, normalise_text

def test_identical_trees_have_no_difference():
    """Checks that identical trees produce no difference."""
    same, missing, extra, differing = diff_trees({'a.wav': '11', 'b.csv': '22'}, {'a.wav': '11', 'b.csv': '22'})
    assert same == ['a.wav', 'b.csv']
    assert not missing and not extra and not differing

def test_one_changed_byte_is_reported_as_differing():
    """Checks that one changed byte is listed as differing."""
    same, missing, extra, differing = diff_trees({'a.wav': '11', 'b.wav': '22'}, {'a.wav': '11', 'b.wav': '23'})
    assert same == ['a.wav']
    assert differing == ['b.wav']
    assert not missing and not extra

def test_missing_and_extra_files_are_reported_separately():
    """Checks that missing and extra files are listed separately."""
    same, missing, extra, differing = diff_trees({'a.wav': '11'}, {'c.wav': '33'})
    assert missing == ['a.wav']
    assert extra == ['c.wav']
    assert not same and not differing

def test_empty_manifest_rows_are_equal():
    """Checks that two empty manifests compare equal."""
    assert diff_rows([], []) == []

def test_changed_manifest_field_is_named():
    """Checks that a changed manifest field is named in the report."""
    rows_a = [{'index': '1321', 'name': 'SE', 'peak': '13202'}]
    rows_b = [{'index': '1321', 'name': 'SE', 'peak': '12683'}]
    problems = diff_rows(rows_a, rows_b)
    assert len(problems) == 1
    assert 'peak' in problems[0] and '13202' in problems[0] and '12683' in problems[0]

def test_row_present_on_one_side_only():
    """Checks that a manifest row present on one side only is reported."""
    row = {'index': '2', 'name': 'STRM', 'status': 'loop'}
    assert diff_rows([row], []) == ['row only in A: 2 STRM']
    assert diff_rows([], [row]) == ['row only in B: 2 STRM']

def test_manifest_columns_order_does_not_matter():
    """Checks that the column order of the manifests does not change the result."""
    rows_a = [{'index': '1', 'name': 'X', 'status': 'ok'}]
    rows_b = [{'status': 'ok', 'name': 'X', 'index': '1'}]
    assert diff_rows(rows_a, rows_b) == []

def test_console_text_folds_the_output_directory():
    """Checks that the per-run output directory is folded away in console text."""
    text = 'Exporting to C:\\tmp\\run-1\\STRM and C:/tmp/run-1/STRM'
    folded = normalise_text(text, 'C:\\tmp\\run-1')
    assert 'run-1' not in folded
    assert folded.count('<OUT>') == 2

def test_agreeing_files_make_a_result_ok():
    """Checks that agreeing outputs make the result ok."""
    result = CompareResult(['a'], ['b'], ['--file', 'x'])
    result.code_reference = 0
    result.code_candidate = 0
    result.same = ['SEQ\\sound.wav']
    assert result.ok

def test_comparing_nothing_is_not_a_pass():
    """Checks that comparing nothing does not count as a pass."""
    result = CompareResult(['a'], ['b'], ['--file', 'x'])
    result.code_reference = 0
    result.code_candidate = 0
    result.nothing_compared = True
    assert not result.ok
    assert 'nothing compared' in result.describe()
