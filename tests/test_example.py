"""
End-to-end regression test: run the bundled example through the installed
`compass` command and compare its outputs with example/sample_output

By default every output must match the reference byte for byte, which is the
right check in the environment that produced the reference (recorded in its
provenance.json).  Setting COMPASS_TEST_TOLERANCE instead accepts the
differences other dependency versions legitimately produce;
scripts/compat_matrix.py uses that mode to decide whether a dependency
combination still reproduces the reference.
COMPASS_TEST_SUMMARY names a JSON file to write the per-file differences, the
installed versions and the run duration to.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "example"
REFERENCE_DIR = EXAMPLE_DIR / "sample_output"

# Too large to keep in the repository (169 MB)
NOT_IN_REFERENCE = {"graph_cutoff_5_shortest_paths.txt"}

# Unset: compare byte for byte. Set: largest accepted difference between two
# saved values. The matrices are written with 4 decimals, so float noise shows
# up as whole rounding steps of 1e-4 and anything larger is a real change.
TOLERANCE = (float(os.environ["COMPASS_TEST_TOLERANCE"])
             if os.environ.get("COMPASS_TEST_TOLERANCE") else None)
SUMMARY_PATH = os.environ.get("COMPASS_TEST_SUMMARY")

# Outputs whose line order or labels carry no information: Leiden numbers its
# communities arbitrarily, and paths or nodes of equal cost can be listed in
# either order without anything having changed
UNORDERED = ("_communities_leiden.txt", "_cliques.txt",
             "_shortest_paths.txt", "_top_5_percent_nodes.txt")

# What the summary file reports, filled in as the tests run
SUMMARY = {"tolerance": TOLERANCE, "files": {}}


def list_outputs(root, with_images=True):
    """Relative paths of the files under root that the reference covers"""
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.name not in NOT_IN_REFERENCE
        and (with_images or path.suffix != ".png")
    )


# Contents that change from run to run (dates, versions, paths): presence only
NOT_COMPARED = {"provenance.json"}

# PNG contents depend on the matplotlib version, so only their presence is checked
COMPARED_FILES = [name for name in list_outputs(REFERENCE_DIR, with_images=False)
                  if Path(name).name not in NOT_COMPARED]


@pytest.fixture(scope="session", autouse=True)
def write_summary():
    """Write the JSON summary once every comparison has run"""
    yield
    if SUMMARY_PATH:
        SUMMARY["python"] = ".".join(str(n) for n in sys.version_info[:3])
        SUMMARY["versions"] = {
            name: version for name, version in sorted(
                (dist.metadata["Name"], dist.version)
                for dist in metadata.distributions()
                if dist.metadata["Name"])
        }
        Path(SUMMARY_PATH).write_text(json.dumps(SUMMARY, indent=2,
                                                 sort_keys=True))


@pytest.fixture(scope="module")
def output_dir(tmp_path_factory):
    """Run the example once in a temporary directory and return its outputs"""
    run_dir = tmp_path_factory.mktemp("example")
    # compass writes files next to the topology, so work on copies of the inputs
    for name in ("1kx5_dry.pdb", "params_1kx5.cfg"):
        shutil.copy(EXAMPLE_DIR / name, run_dir / name)
    (run_dir / "1kx5_MD1.dcd").symlink_to(EXAMPLE_DIR / "1kx5_MD1.dcd")

    # Use the compass command installed alongside the running interpreter
    compass = Path(sys.executable).parent / "compass"
    env = dict(os.environ, MPLBACKEND="Agg")
    started = time.monotonic()
    result = subprocess.run([str(compass), "params_1kx5.cfg"], cwd=run_dir,
                            env=env, capture_output=True, text=True)
    SUMMARY["duration_s"] = round(time.monotonic() - started, 2)
    assert result.returncode == 0, (
        f"compass failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
    return run_dir / "TestRun"


def test_same_output_files(output_dir):
    assert list_outputs(output_dir) == list_outputs(REFERENCE_DIR)


# mdtraj stamps the current date into every PDB it writes
PDB_DATE_STAMP = b"REMARK   1 CREATED WITH MDTraj"

# The PDB records that describe the structure, the only ones compared under a
# tolerance. The others are the writer's own bookkeeping, such as its version or
# whether a single frame is wrapped in MODEL and ENDMDL.
PDB_STRUCTURE_RECORDS = ("ATOM", "HETATM", "TER", "CRYST1")


def comparable_bytes(path):
    """File contents, without the lines that change from run to run"""
    content = path.read_bytes()
    if path.suffix == ".pdb":
        content = b"".join(line for line in content.splitlines(keepends=True)
                           if not line.startswith(PDB_DATE_STAMP))
    return content


def comparable_text(path):
    """What a tolerant comparison looks at in a text output"""
    text = path.read_text()
    if path.suffix == ".pdb":
        text = "\n".join(line for line in text.splitlines()
                         if line.startswith(PDB_STRUCTURE_RECORDS))
    return text


def matrix_difference(produced, expected):
    """Largest absolute difference between two saved matrices"""
    diff = np.abs(np.loadtxt(produced) - np.loadtxt(expected))
    return float(diff.max()), int(np.count_nonzero(diff))


def json_difference(produced, expected):
    """Largest difference between two JSON files, or None if they differ in shape"""
    worst = 0.0

    def walk(a, b):
        nonlocal worst
        if isinstance(a, bool) or isinstance(b, bool):
            return a == b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            worst = max(worst, abs(a - b))
            return True
        if isinstance(a, dict) and isinstance(b, dict):
            return (a.keys() == b.keys()
                    and all(walk(a[k], b[k]) for k in a))
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(walk(x, y) for x, y in zip(a, b))
        return a == b

    same_shape = walk(json.loads(produced.read_text()),
                      json.loads(expected.read_text()))
    return (worst if same_shape else None), None


def text_difference(produced, expected):
    """Largest difference between the numbers of two text files

    Everything that is not a number has to match exactly; the numbers are
    returned as a difference so the caller can apply a tolerance.
    """
    def split(path):
        skeleton, numbers = [], []
        for token in comparable_text(path).split():
            try:
                numbers.append(float(token))
                skeleton.append("#")
            except ValueError:
                skeleton.append(token)
        return " ".join(skeleton), np.array(numbers)

    produced_skeleton, produced_numbers = split(produced)
    expected_skeleton, expected_numbers = split(expected)
    if (produced_skeleton != expected_skeleton
            or produced_numbers.shape != expected_numbers.shape):
        return None, None
    diff = np.abs(produced_numbers - expected_numbers)
    return (float(diff.max()) if diff.size else 0.0), int(np.count_nonzero(diff))


def unordered_lines(path):
    """A file's lines as an order-independent set of token sets

    Drops a leading `label:` so renumbered communities still compare equal, and
    treats `a->b` as two tokens so paths listed in another order still match.
    """
    lines = set()
    for line in path.read_text().splitlines():
        body = line.split(":", 1)[1] if ":" in line else line
        tokens = tuple(sorted(t for t in re.split(r"[,\s]+|->", body) if t))
        if tokens:
            lines.add(tokens)
    return lines


def tolerant_difference(produced, expected):
    """Compare one output the way its contents allow

    Returns:
        (difference, differing_values, kind): difference is None when the two
        files cannot be compared at all, and 0.0 when they are equivalent.
    """
    name = produced.name
    if produced.suffix == ".pml":
        # PyMOL scripts only restate selections taken from the files above
        return 0.0, None, "presence"
    if produced.suffix == ".mat":
        return (*matrix_difference(produced, expected), "numeric")
    if produced.suffix == ".json":
        return (*json_difference(produced, expected), "numeric")
    if any(name.endswith(suffix) for suffix in UNORDERED):
        same = unordered_lines(produced) == unordered_lines(expected)
        return (0.0 if same else None), None, "unordered"
    return (*text_difference(produced, expected), "numeric")


@pytest.mark.parametrize("name", COMPARED_FILES)
def test_output_matches_reference(output_dir, name):
    produced, expected = output_dir / name, REFERENCE_DIR / name
    assert produced.is_file(), f"{name} was not produced"

    if comparable_bytes(produced) == comparable_bytes(expected):
        SUMMARY["files"][name] = {"status": "identical", "difference": 0.0}
        return

    if TOLERANCE is None:
        detail = ""
        if produced.suffix == ".mat":
            worst, differing = matrix_difference(produced, expected)
            detail = (f" (max abs diff {worst:.3g},"
                      f" {differing} values differ)")
        pytest.fail(f"{name} differs from the reference{detail}")

    # A difference of exactly one rounding step is the float noise the
    # tolerance exists to accept, and it does not survive a round trip through
    # the saved decimals exactly, so leave room for the representation error
    difference, differing, kind = tolerant_difference(produced, expected)
    within = difference is not None and difference <= TOLERANCE * (1 + 1e-9)
    SUMMARY["files"][name] = {
        "status": "close" if within else "different",
        "difference": difference, "differing_values": differing, "kind": kind}
    assert within, (
        f"{name} differs from the reference beyond the tolerance: "
        + ("cannot be compared" if difference is None
           else f"{difference:.3g} > {TOLERANCE:.3g}"
                + (f", {differing} values differ" if differing else "")))
