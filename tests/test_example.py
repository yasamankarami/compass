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

The tests marked version_independent check compass's own logic on a second
run in the same environment (the trajectory listed twice, the path finder on),
so their outcome does not depend on the dependency versions and
scripts/compat_matrix.py skips them.
"""
import configparser
import json
import os
import re
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import networkx as nx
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


def run_example(run_dir, replicas=1, find_path=False, flags=()):
    """Run the example in run_dir, its trajectory listed `replicas` times,
    with the given command-line flags

    Returns:
        (outputs, duration): the outputs directory and the run's duration in
        seconds
    """
    # The configuration is edited below, so work on copies of the inputs
    for name in ("1kx5_dry.pdb", "params_1kx5.cfg"):
        shutil.copy(EXAMPLE_DIR / name, run_dir / name)
    (run_dir / "1kx5_MD1.dcd").symlink_to(EXAMPLE_DIR / "1kx5_MD1.dcd")
    config = run_dir / "params_1kx5.cfg"
    config.write_text(re.sub(
        r"^(trajectory\s*=\s*)(\S+)",
        lambda m: m.group(1) + " ".join([m.group(2)] * replicas),
        config.read_text(), count=1, flags=re.MULTILINE))
    config.write_text(re.sub(r"^(find_path\s*=\s*)\S+",
                             lambda m: m.group(1) + str(find_path),
                             config.read_text(), count=1, flags=re.MULTILINE))

    # Use the compass command installed alongside the running interpreter
    compass = Path(sys.executable).parent / "compass"
    env = dict(os.environ, MPLBACKEND="Agg")
    started = time.monotonic()
    result = subprocess.run([str(compass), config.name, *flags], cwd=run_dir,
                            env=env, capture_output=True, text=True)
    duration = round(time.monotonic() - started, 2)
    assert result.returncode == 0, (
        f"compass failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
    return run_dir / "TestRun", duration


@pytest.fixture(scope="module")
def output_dir(tmp_path_factory):
    """Run the example once in a temporary directory and return its outputs"""
    outputs, SUMMARY["duration_s"] = run_example(
        tmp_path_factory.mktemp("example"))
    return outputs


@pytest.fixture(scope="module")
def replicas_output_dir(tmp_path_factory):
    """Run the example with its trajectory listed twice and the path finder
    on, whose outputs the reference does not cover; return its outputs"""
    return run_example(tmp_path_factory.mktemp("replicas"), replicas=2,
                       find_path=True)[0]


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


# Listing the trajectory twice doubles every frame, which leaves averages,
# variances and correlations unchanged: only the summation order differs, which
# can move a saved value by one rounding step
REPLICAS_TOLERANCE = 1e-4


@pytest.mark.version_independent
@pytest.mark.parametrize("name", COMPARED_FILES)
def test_replicas_match_single_run(output_dir, replicas_output_dir, name):
    produced, expected = replicas_output_dir / name, output_dir / name
    assert produced.is_file(), f"{name} was not produced"
    if comparable_bytes(produced) == comparable_bytes(expected):
        return
    difference, differing, _ = tolerant_difference(produced, expected)
    assert (difference is not None
            and difference <= REPLICAS_TOLERANCE * (1 + 1e-9)), (
        f"{name} differs with the trajectory listed twice: "
        + ("cannot be compared" if difference is None
           else f"{difference:.3g}"
                + (f", {differing} values differ" if differing else "")))


@pytest.mark.version_independent
def test_paths_between_requested_residues(replicas_output_dir):
    """Each source and target pair gets its own files, holding a shortest
    path between those residues and an alternative one"""
    config = configparser.ConfigParser(inline_comment_prefixes="#")
    config.read(replicas_output_dir.parent / "params_1kx5.cfg")
    sources, targets = (
        list(dict.fromkeys(residue.strip()
                           for residue in config["paths"][key].split(",")))
        for key in ("sources", "targets"))
    network = replicas_output_dir / "network"
    data = json.loads((network / "graph_cutoff_5.json").read_text())
    try:
        G = nx.node_link_graph(data["graph"], edges="links")
    except TypeError:  # networkx before 3.4
        G = nx.node_link_graph(data["graph"])
    mapping = data["atom_mapping"]
    node_of = {(str(values[2]), str(values[3]).strip()): int(node)
               for node, values in mapping.items()}

    def node(label):
        """Node of a path step written `number, chain` or `number`"""
        number, chain = (label + ",").split(",")[:2]
        return node_of[(number.strip(), chain.strip())]

    def length(path):
        return sum(G.edges[u, v]["weight"] for u, v in zip(path, path[1:]))

    written = sorted(path.name for path in network.glob("*_alt_paths_*.txt"))
    assert len(written) == len(sources) * len(targets)
    for source, target in ((s, t) for s in sources for t in targets):
        pair = f"{source}_{target}".replace(":", "").replace(" ", "")
        listing = network / f"graph_cutoff_5_alt_paths_{pair}.txt"
        script = listing.with_suffix(".pml").read_text()
        assert all(f"group path_{i}, " in script for i in (1, 2)), (
            f"{pair}: not one PyMOL group per path")
        paths = [[node(step) for step in line.split(":", 1)[1].split("->")]
                 for line in listing.read_text().splitlines()]
        expected = tuple(node(residue.replace(":", ","))
                         for residue in (source, target))
        assert len(paths) == 2
        for path in paths:
            assert (path[0], path[-1]) == expected, f"{pair}: wrong ends"
            assert all(G.has_edge(u, v) for u, v in zip(path, path[1:]))
        # Equal-length paths may come in either order, so compare the lengths
        assert length(paths[0]) == pytest.approx(
            nx.shortest_path_length(G, *expected, weight="weight")), (
            f"{pair}: the first path is not a shortest one")
        assert paths[1] != paths[0], f"{pair}: no alternative path"


# Every optional output switched off on the command line
SKIP_FLAGS = ("--no-images", "--no-pymol", "--no-shortest-paths")


@pytest.fixture(scope="module")
def skipped_output_dir(tmp_path_factory):
    """Run the example with SKIP_FLAGS and the path finder on; return its
    outputs"""
    return run_example(tmp_path_factory.mktemp("skipped"), find_path=True,
                       flags=SKIP_FLAGS)[0]


@pytest.mark.version_independent
def test_skipped_outputs(output_dir, skipped_output_dir):
    """With SKIP_FLAGS, the plots, PyMOL scripts and shortest paths are not
    written, and every other output is the same as in a full run"""
    def optional(name):
        return name.endswith((".png", ".pml", ".pdb", "_shortest_paths.txt"))

    produced = list_outputs(skipped_output_dir)
    assert [name for name in produced if optional(name)] == []
    # The path finder still lists its paths
    assert any("_alt_paths_" in name for name in produced)
    expected = [name for name in list_outputs(output_dir)
                if not optional(name)]
    assert [name for name in produced if "_alt_paths_" not in name] == expected
    for name in expected:
        if Path(name).name not in NOT_COMPARED:
            assert (comparable_bytes(skipped_output_dir / name)
                    == comparable_bytes(output_dir / name)), name
