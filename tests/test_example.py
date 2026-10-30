"""
End-to-end regression test: run the bundled example through the installed
`compass` command and compare its outputs with example/sample_output
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "example"
REFERENCE_DIR = EXAMPLE_DIR / "sample_output"

# Too large to keep in the repository (169 MB)
NOT_IN_REFERENCE = {"graph_cutoff_5_shortest_paths.txt"}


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
    result = subprocess.run([str(compass), "params_1kx5.cfg"], cwd=run_dir,
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, (
        f"compass failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
    return run_dir / "TestRun"


def test_same_output_files(output_dir):
    assert list_outputs(output_dir) == list_outputs(REFERENCE_DIR)


# mdtraj stamps the current date into every PDB it writes
PDB_DATE_STAMP = b"REMARK   1 CREATED WITH MDTraj"


def comparable_bytes(path):
    """File contents, without the lines that change from run to run"""
    content = path.read_bytes()
    if path.suffix == ".pdb":
        content = b"".join(line for line in content.splitlines(keepends=True)
                           if not line.startswith(PDB_DATE_STAMP))
    return content


@pytest.mark.parametrize("name", COMPARED_FILES)
def test_output_matches_reference(output_dir, name):
    produced, expected = output_dir / name, REFERENCE_DIR / name
    assert produced.is_file(), f"{name} was not produced"
    if comparable_bytes(produced) == comparable_bytes(expected):
        return

    detail = ""
    if produced.suffix == ".mat":
        diff = np.abs(np.loadtxt(produced) - np.loadtxt(expected))
        detail = (f" (max abs diff {diff.max():.3g},"
                  f" {np.count_nonzero(diff)} values differ)")
    pytest.fail(f"{name} differs from the reference{detail}")
