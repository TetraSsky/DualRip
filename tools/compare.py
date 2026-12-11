"""Compare two output directories: file hashes, manifest rows and console text."""

from __future__ import annotations

import csv
import hashlib
import os
import shlex
import shutil
import subprocess
import tempfile

def file_sha256(path):
    """Hex SHA-256 of one file."""
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()

def tree_hashes(root):
    """Relative path to SHA-256 for every file under root."""
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            out[os.path.relpath(path, root)] = file_sha256(path)
    return out

def diff_trees(hashes_a, hashes_b):
    """(same, missing, extra, differing) relative paths between two hash maps."""
    same = sorted(p for p in hashes_a if p in hashes_b and hashes_a[p] == hashes_b[p])
    missing = sorted(p for p in hashes_a if p not in hashes_b)
    extra = sorted(p for p in hashes_b if p not in hashes_a)
    differing = sorted(p for p in hashes_a if p in hashes_b and hashes_a[p] != hashes_b[p])
    return same, missing, extra, differing

def manifest_rows(path):
    """Manifest rows as dicts, empty when the file is absent."""
    if not os.path.exists(path):
        return []
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))

def diff_rows(rows_a, rows_b):
    """Readable differences between two manifest row lists, keyed by index and name."""

    def key(row):
        return (row.get('index', ''), row.get('name', ''))

    index_a = {key(r): r for r in rows_a}
    index_b = {key(r): r for r in rows_b}
    problems = []
    for k in sorted(index_a):
        if k not in index_b:
            problems.append(f'row only in A: {k[0]} {k[1]}')
            continue
        ra, rb = index_a[k], index_b[k]
        for field in sorted(set(ra) | set(rb)):
            if ra.get(field) != rb.get(field):
                problems.append(f'row {k[0]} {k[1]}: {field} A={ra.get(field)!r} B={rb.get(field)!r}')
    for k in sorted(index_b):
        if k not in index_a:
            problems.append(f'row only in B: {k[0]} {k[1]}')
    return problems

def normalise_text(text, out_dir):
    """Console text with the per-run output directory folded away."""
    folded = text.replace(out_dir, '<OUT>')
    return folded.replace(out_dir.replace('\\', '/'), '<OUT>')

def split_spec(spec):
    """Split a command spec into argv, keeping an existing path as one token."""
    if os.path.exists(spec):
        return [spec]
    return shlex.split(spec, posix=(os.name != 'nt'))

def make_workspace(workdir=None, tag='cmp'):
    """Writable directory for one comparison, plus whether to keep it."""
    candidates = [workdir] if workdir else [tempfile.gettempdir(), os.getcwd()]
    root = None
    for base in candidates:
        if not base:
            continue
        trial = os.path.join(base, f'.compare-{tag}-{os.getpid()}')
        try:
            shutil.rmtree(trial, ignore_errors=True)
            os.makedirs(trial)
        except OSError:
            continue
        root = trial
        break
    if root is None:
        raise RuntimeError('no writable directory for the comparison, pass a workdir')
    keep = bool(workdir) or os.environ.get('DUALRIP_CMP_KEEP') == '1'
    return root, keep

class CompareResult:
    """Outcome of one comparison of two output trees."""

    def __init__(self, reference, candidate, ripargs):
        """Starts an empty outcome for the reference and candidate commands."""
        self.reference = list(reference)
        self.candidate = list(candidate)
        self.ripargs = list(ripargs)
        self.code_reference = None
        self.code_candidate = None
        self.same = []
        self.missing = []
        self.extra = []
        self.differing = []
        self.manifests = []
        self.text_differs = False
        self.first_text_difference = None
        self.nothing_compared = False

    @property
    def ok(self):
        """True when both sides produced the same files and agreed everywhere."""
        return (
            not self.missing
            and not self.extra
            and not self.differing
            and not self.text_differs
            and not self.nothing_compared
            and self.code_reference == self.code_candidate
        )

    def describe(self):
        """Readable one-block report."""
        lines = [
            f'reference: {" ".join(self.reference)} -> exit {self.code_reference}',
            f'candidate: {" ".join(self.candidate)} -> exit {self.code_candidate}',
            f'files: {len(self.same) + len(self.differing) + len(self.missing)} reference, '
            f'{len(self.same) + len(self.differing) + len(self.extra)} candidate, '
            f'{len(self.same)} identical, {len(self.differing)} differing, '
            f'{len(self.missing)} missing, {len(self.extra)} extra',
        ]
        lines += [f'DIFFERENT {p}' for p in self.differing]
        lines += [f'MISSING {p}' for p in self.missing]
        lines += [f'EXTRA {p}' for p in self.extra]
        lines += [f'manifest {p}: {problem}' for p, problem in self.manifests]
        if self.text_differs:
            lines.append('  console text differs')
            if self.first_text_difference is not None:
                left, right = self.first_text_difference
                lines.append(f'reference: {left}')
                lines.append(f'candidate: {right}')
        if self.nothing_compared:
            lines.append(' nothing compared: no file and no console output on either side')
        lines.append('VERDICT: ' + ('IDENTICAL' if self.ok else 'DIFFERENT'))
        return '\n'.join(lines)

def _run(cmd, ripargs, out_dir):
    """Run one implementation, returning (exit code, combined output)."""
    full = list(cmd) + list(ripargs) + ['--out', out_dir]
    try:
        proc = subprocess.run(full, capture_output=True, text=True, errors='replace')
    except FileNotFoundError:
        return 127, f'command not found: {cmd[0]}\n'
    return proc.returncode, proc.stdout + proc.stderr

def compare_commands(reference, candidate, ripargs, workdir=None):
    """Run both implementations on one invocation and compare their outputs."""
    for label, cmd in (('reference', reference), ('candidate', candidate)):
        if not (os.path.exists(cmd[0]) or shutil.which(cmd[0])):
            raise RuntimeError(f'{label} command not found: {cmd[0]}')
    result = CompareResult(reference, candidate, ripargs)
    root, keep = make_workspace(workdir)
    dir_reference = os.path.join(root, 'reference')
    dir_candidate = os.path.join(root, 'candidate')
    try:
        os.makedirs(dir_reference)
        os.makedirs(dir_candidate)
        result.code_reference, text_reference = _run(reference, ripargs, dir_reference)
        result.code_candidate, text_candidate = _run(candidate, ripargs, dir_candidate)
        hashes_reference = tree_hashes(dir_reference)
        hashes_candidate = tree_hashes(dir_candidate)
        result.same, result.missing, result.extra, result.differing = diff_trees(hashes_reference, hashes_candidate)
        for rel in sorted(p for p in hashes_reference if p.lower().endswith('manifest.csv')):
            if rel not in hashes_candidate:
                continue
            for problem in diff_rows(manifest_rows(os.path.join(dir_reference, rel)), manifest_rows(os.path.join(dir_candidate, rel))):
                result.manifests.append((rel, problem))
        text_reference = normalise_text(text_reference, dir_reference)
        text_candidate = normalise_text(text_candidate, dir_candidate)
        result.text_differs = text_reference != text_candidate
        if result.text_differs:
            lines_reference = text_reference.splitlines()
            lines_candidate = text_candidate.splitlines()
            for index in range(max(len(lines_reference), len(lines_candidate))):
                left = lines_reference[index] if index < len(lines_reference) else '<absent>'
                right = lines_candidate[index] if index < len(lines_candidate) else '<absent>'
                if left != right:
                    result.first_text_difference = (left, right)
                    break
        result.nothing_compared = not hashes_reference and not hashes_candidate and not text_reference.strip() and not text_candidate.strip()
        return result
    finally:
        if not keep:
            shutil.rmtree(root, ignore_errors=True)
