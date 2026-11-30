#!/usr/bin/env python3
"""
Find which Python and dependency versions still reproduce example/sample_output

The reference is the environment that produced those outputs, which compass
recorded in example/sample_output/provenance.json: those versions are known to
produce them byte for byte.  This script searches outwards from that point and
reports the widest set of versions that still reproduces them within a
tolerance, so `requires-python` and `dependencies` can state a real support
window instead of a single verified combination.

What it searches is discovered when it runs: the interpreters from uv (or the
system), the packages from pyproject.toml, their versions and the numpy
generations from PyPI.  It needs no editing as any of those change.

How the search works
    phase 0  ask PyPI which versions have a wheel for this platform and each
             interpreter.  This is metadata only, costs nothing, and settles
             most of the movement between Python versions before anything is
             installed.  An interpreter that a dependency publishes no wheel
             for is left out here.
    phase 1  run the reference versions once, as the timing baseline.  Then,
             for each (interpreter, regime), build the regime's reference
             environment and run the suite.  A regime is a numpy generation:
             each major version of numpy is a separate world because the
             compiled packages around it are tied to its binary layout, so a
             range found in one says nothing about another.  A regime's
             reference is the reference versions if they install and pass in
             that world; failing that, those versions with as little moved as
             that world needs (no wheel there, or rejected by the resolver:
             moved to the closest version that has a wheel and is accepted);
             failing that, the newest wheels the resolver can combine there.
    phase 2  inside each regime, move one package at a time and bisect for the
             oldest and newest version that still passes.  A package that
             cannot move alone takes its partners along, left to the resolver
             (PARTNERS).  A version the resolver refuses next to the regime's
             numpy gets a second try with that numpy and what is built for it
             left free.  Ranges carry from one interpreter to the next: their
             ends are re-tested where the new interpreter can install them,
             and the search goes further only where there are versions the
             previous one could not install, not past an end it saw fail.  It
             starts over only if an end fails here.
    phase 3  install the block the report suggests, as a resolver would, and
             run the suite at its newest and oldest in each regime.  The ranges
             come from moving one package at a time, so this is the first time
             their ends meet.

Every result is cached under --work-dir, keyed by exactly what was asked for,
so an interrupted run resumes where it stopped and repeated points are free.
The cache is set aside automatically when compass, its test or the reference
outputs change.

Usage
    python scripts/compat_matrix.py --dry-run      # phase 0 only, no installs
    python scripts/compat_matrix.py --smoke        # the timing baseline only
    python scripts/compat_matrix.py                # the full search

uv is optional but does two things pip cannot: it supplies the interpreters
themselves, and it shares a wheel cache between environments.  Without it the
search is limited to the interpreters already installed on the system.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import (InvalidWheelFilename, canonicalize_name,
                             parse_wheel_filename)
from packaging.version import InvalidVersion, Version

REPO = Path(__file__).resolve().parents[1]
REFERENCE_DIR = REPO / "example" / "sample_output"
PYPI = "https://pypi.org/pypi/{}/json"

# PyPI's answers are reused for a day, so a later run still sees new releases
PYPI_MAX_AGE_S = 24 * 3600

# numpy and the compiled packages built against its binary layout. A regime
# fixes only a numpy range and leaves the rest of this group to the resolver.
NUMPY_STACK = ["numpy", "numba", "scipy", "scikit-learn", "pandas"]

# Packages that cannot move alone. Moving one leaves its partners to the
# resolver, so its range is really a range for the group: each numpy needs a
# numba, scipy, scikit-learn and pandas built for it, and each leidenalg
# release is built on igraph's C core and accepts only a narrow igraph range.
PARTNERS = {"numpy": NUMPY_STACK[1:], "igraph": ["leidenalg"],
            "leidenalg": ["igraph"]}

# Wheel platform tags this machine accepts (manylinux_2_39_x86_64 and older,
# and "any"). They depend on the operating system and processor, not on the
# interpreter, so the running interpreter can answer for all of them.
PLATFORMS = {tag.platform for tag in sys_tags()}

# What a cached result depends on besides the versions it ran with
FINGERPRINTED = ["src/compass", "tests/test_example.py",
                 "example/1kx5_dry.pdb", "example/1kx5_MD1.dcd",
                 "example/params_1kx5.cfg", "example/sample_output"]

WARN = "\033[33m" if sys.stdout.isatty() else ""
RESET = "\033[0m" if sys.stdout.isatty() else ""


# --------------------------------------------------------------------- inputs

def reference_environment():
    """The interpreter and versions that produced example/sample_output

    compass records them in the provenance file beside its outputs, so the
    reference follows the outputs when they are regenerated, whether
    pyproject.toml pins versions or states ranges.

    Returns:
        (interpreter as "3.11", {package: version})
    """
    try:
        provenance = json.loads(
            (REFERENCE_DIR / "provenance.json").read_text())
    except FileNotFoundError:
        raise SystemExit(f"{REFERENCE_DIR} has no provenance.json: regenerate "
                         f"it with the current compass")
    python = Version(provenance["python"])
    return (f"{python.major}.{python.minor}",
            {canonicalize_name(name): version
             for name, version in provenance["dependencies"].items()})


def declared_dependencies():
    """The packages pyproject.toml depends on, sorted"""
    config = tomllib.loads((REPO / "pyproject.toml").read_text())
    requirements = [Requirement(spec)
                    for spec in config["project"]["dependencies"]]
    return sorted(canonicalize_name(requirement.name)
                  for requirement in requirements
                  if requirement.marker is None
                  or requirement.marker.evaluate())


def requirement_name(spec):
    """The package a requirement string such as "numpy>=2" is about"""
    return canonicalize_name(Requirement(spec).name)


def platform_name():
    """A short name for this machine's platform, for messages"""
    manylinux = [p for p in PLATFORMS if p.startswith("manylinux_")]
    if manylinux:
        return max(manylinux, key=lambda p: tuple(
            int(part) for part in p.split("_")[1:3]))
    return sorted(PLATFORMS)[0]


# ------------------------------------------------------------------- phase 0

def pypi_json(package, cache_dir):
    """PyPI's description of every release of a package"""
    cache = cache_dir / f"pypi-{package}.json"
    if cache.exists() and time.time() - cache.stat().st_mtime < PYPI_MAX_AGE_S:
        return json.loads(cache.read_text())
    try:
        with urllib.request.urlopen(PYPI.format(package), timeout=30) as f:
            raw = json.load(f)
    except (urllib.error.URLError, TimeoutError) as error:
        if cache.exists():
            print(f"{WARN}could not reach PyPI for {package} ({error}), "
                  f"using its earlier answer{RESET}")
            return json.loads(cache.read_text())
        raise SystemExit(f"could not reach PyPI for {package}: {error}")
    cache.write_text(json.dumps(raw))
    return raw


def wheel_pythons(filename):
    """The interpreters a wheel installs on here: {"3.12", ...}, "*" for any"""
    try:
        tags = parse_wheel_filename(filename)[3]
    except (InvalidWheelFilename, InvalidVersion):
        return set()
    covered = set()
    for tag in tags:
        if tag.platform not in PLATFORMS:
            continue
        if tag.interpreter.startswith("py") and tag.abi == "none":
            covered.add("*")  # pure Python
            continue
        if not tag.interpreter.startswith("cp3"):
            continue  # PyPy and other implementations
        try:
            minor = int(tag.interpreter[3:])
        except ValueError:
            continue
        if tag.abi == "abi3":
            # A stable ABI wheel names the oldest interpreter it supports and
            # works on every later one (igraph, leidenalg)
            covered.update(f"3.{later}" for later in range(minor, 30))
        elif not tag.abi.endswith("t"):
            # Free-threaded interpreters ("cp313t") need wheels of their own
            covered.add(f"3.{minor}")
    return covered


def pypi_releases(package, cache_dir):
    """Every release of a package with the interpreters it has wheels for here

    Returns:
        {version: (set of "3.x" covered, "*" meaning any; requires_python)}
    """
    releases = {}
    for version, files in pypi_json(package, cache_dir)["releases"].items():
        covered, requires = set(), ""
        for entry in files:
            if entry.get("yanked") or not entry["filename"].endswith(".whl"):
                continue
            requires = entry.get("requires_python") or requires
            covered |= wheel_pythons(entry["filename"])
        if covered:
            releases[version] = (covered, requires)
    return releases


def supported_versions(package, python, cache_dir):
    """Versions of a package with a wheel for this platform and interpreter

    Args:
        package: distribution name on PyPI
        python: interpreter as "3.12"
        cache_dir: where the PyPI responses are cached

    Returns:
        The versions, oldest first
    """
    usable = []
    releases = pypi_releases(package, cache_dir)
    for version, (covered, requires) in releases.items():
        try:
            parsed = Version(version)
        except InvalidVersion:
            continue
        if parsed.is_prerelease or parsed.is_devrelease:
            continue
        if python not in covered and "*" not in covered:
            continue
        try:
            if requires and f"{python}.0" not in SpecifierSet(requires):
                continue
        except InvalidSpecifier:
            pass
        usable.append(parsed)
    return sorted(usable)


def numpy_regimes(candidates):
    """The numpy generations to search apart: every major version with wheels

    Returns:
        {"np1": "numpy>=1,<2", ...}, oldest first
    """
    majors = sorted({version.major
                     for (_, package), versions in candidates.items()
                     if package == "numpy" for version in versions})
    return {f"np{major}": f"numpy>={major},<{major + 1}" for major in majors}


def regime_versions(candidates, python, package, spec):
    """Installable versions of a package, keeping only the regime's numpy

    Args:
        candidates: {(python, package): versions}, from phase 0
        python: interpreter as "3.12"
        package: the package
        spec: the regime's requirement, as "numpy>=2,<3"
    """
    versions = candidates[(python, package)]
    if package == "numpy":
        allowed = Requirement(spec).specifier
        versions = [v for v in versions if v in allowed]
    return versions


# ------------------------------------------------------- environment handling

class Installer:
    """Creates environments and installs into them, with or without uv"""

    def __init__(self):
        # `pip install uv` puts it beside the running interpreter, which is not
        # necessarily on PATH when the script is called by its full path
        beside = Path(sys.executable).parent / "uv"
        self.uv = str(beside) if beside.exists() else shutil.which("uv")

    def pythons(self):
        """Every CPython minor version this installer can provide, oldest first

        uv knows what it can download, pre-releases aside.  Without it, that is
        what is installed here: a python3.x on the PATH that can make a venv.
        """
        found = set()
        if self.uv:
            listed = json.loads(run(
                [self.uv, "python", "list", "--all-versions",
                 "--output-format", "json"]).stdout)
            for entry in listed:
                version = Version(entry["version"])
                if (entry["implementation"] == "cpython"
                        and not version.is_prerelease):
                    found.add(f"{version.major}.{version.minor}")
        else:
            for folder in os.environ.get("PATH", "").split(os.pathsep):
                for binary in Path(folder or ".").glob("python3.*"):
                    if not re.fullmatch(r"python3\.\d+", binary.name):
                        continue
                    # Debian and Ubuntu ship venv separately from the
                    # interpreter
                    probe = subprocess.run(
                        [str(binary), "-c", "import ensurepip"],
                        capture_output=True)
                    if probe.returncode == 0:
                        found.add(binary.name[len("python"):])
        return sorted(found, key=Version)

    def create(self, path, python):
        """Make an empty environment at path for the given interpreter"""
        shutil.rmtree(path, ignore_errors=True)
        if self.uv:
            # --seed puts pip in the environment; the compass wheel is
            # installed with it because only pip can waive requires-python
            run([self.uv, "venv", "--seed", "--python", python, str(path)])
        else:
            run([shutil.which(f"python{python}"), "-m", "venv", str(path)])
        return path / "bin" / "python"

    def install(self, python_binary, specs, wheels_only=False, lowest=False):
        """Install requirement strings into an existing environment

        Args:
            wheels_only: refuse source distributions, so the resolver settles
                on versions that have a wheel for this interpreter instead of
                trying to compile the newest one
            lowest: pick the oldest versions these requirements allow, which
                only uv can do
        """
        binary_only = ["--only-binary", ":all:"] if wheels_only else []
        if self.uv:
            resolution = ["--resolution", "lowest-direct"] if lowest else []
            run([self.uv, "pip", "install", "--python", str(python_binary),
                 *binary_only, *resolution, *specs])
        else:
            run([str(python_binary), "-m", "pip", "install", "--quiet",
                 *binary_only, *specs])

    def conflict(self, python, specs, work_dir):
        """Why the resolver rejects these requirements as wheels here, or
        None if it accepts them. Nothing is installed."""
        env = work_dir / f"resolve-{python}"
        binary = env / "bin" / "python"
        try:
            if not binary.exists():
                self.create(env, python)
            if self.uv:
                run([self.uv, "pip", "install", "--dry-run", "--python",
                     str(binary), "--only-binary", ":all:", *specs])
            else:
                run([str(binary), "-m", "pip", "install", "--dry-run",
                     "--quiet", "--only-binary", ":all:", *specs])
        except RuntimeError as error:
            return str(error)
        return None

    def note(self):
        """One line about what is degraded when uv is missing, or None"""
        if self.uv:
            return None
        return (f"{WARN}uv not found: limited to the interpreters already "
                f"installed on this system, and every environment downloads "
                f"its own wheels.\n"
                f"  For the full Python matrix and a shared cache: "
                f"pip install uv{RESET}")


def run(command, **kwargs):
    """Run a command, raising with its output if it fails

    Keeps the start of the output as well as the end: uv names the package it
    could not build near the top, and the error that stopped it at the bottom.
    """
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        output = f"{result.stdout}\n{result.stderr}".strip()
        if len(output) > 6000:
            output = f"{output[:2000]}\n[...]\n{output[-4000:]}"
        raise RuntimeError(f"{' '.join(str(c) for c in command)}\n{output}")
    return result


def build_wheel(work_dir):
    """Build the compass wheel once, to install into every environment

    compass is pure Python, so one `py3-none-any` wheel works on every
    interpreter and no environment has to run the build backend.
    """
    # Always rebuilt: it is a few seconds once per run, and a stale wheel would
    # silently test an older copy of compass than the working tree holds
    out = work_dir / "wheel"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir",
         str(out), str(REPO)])
    built = sorted(out.glob("mdcompass-*.whl"))
    if not built:
        raise SystemExit("could not build the compass wheel")
    return built[-1]


# ----------------------------------------------------------------------- cache

def fingerprint(options):
    """A digest of everything a cached result depends on besides its versions:
    compass's code, its test, the example and the tolerance"""
    digest = hashlib.sha256(f"tolerance {options.tolerance}".encode())
    for entry in FINGERPRINTED:
        root = REPO / entry
        for path in [root] if root.is_file() else sorted(root.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                digest.update(path.relative_to(REPO).as_posix().encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def load_cache(options):
    """Results of earlier runs, if they were made with the same compass"""
    path = options.work_dir / "results.json"
    if not path.exists():
        return {}
    stored = json.loads(path.read_text())
    if stored.get("fingerprint") == options.fingerprint:
        return stored["points"]
    kept = path.with_name(
        f"results-{(stored.get('fingerprint') or 'old')[:12]}.json")
    path.rename(kept)
    print(f"{WARN}compass, its test or the reference outputs changed since "
          f"the cached results were made: they are set aside in {kept.name} "
          f"and the search starts afresh{RESET}\n")
    return {}


def save_cache(ctx):
    """Persist the results so an interrupted run can resume

    Written to a temporary file first, so stopping the script mid-write cannot
    leave a truncated cache behind.
    """
    path = ctx.options.work_dir / "results.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(
        {"fingerprint": ctx.options.fingerprint, "points": ctx.cache},
        indent=2, sort_keys=True))
    temporary.replace(path)


# -------------------------------------------------------------- running points

@dataclass
class Context:
    """What every run needs, shared by the whole search"""
    options: argparse.Namespace
    installer: Installer
    wheel: Path
    cache: dict
    baseline_s: float = None
    visited: set = field(default_factory=set)
    tracked: set = field(default_factory=set)  # the packages results record


def point_key(python, specs, wheels_only=False, lowest=False):
    """A cache key naming an interpreter and exactly what was asked for"""
    return (f"{python}|" + ",".join(sorted(specs))
            + ("|wheels-only" if wheels_only else "")
            + ("|lowest" if lowest else ""))


def compass_output(pytest_output):
    """compass's own output when it crashed, as the suite reports it

    The suite fails with "compass failed:" followed by compass's stdout and
    stderr, which pytest prints as indented "E" lines and closes with the
    failed `assert returncode == 0`, showing the actual exit status.

    Returns:
        The text, or None if compass did not crash
    """
    lines = pytest_output.splitlines()
    # The "E" line, not the fixture's source, which pytest prints above it and
    # which contains the same words
    start = next((i for i, line in enumerate(lines)
                  if line.startswith("E") and "compass failed:" in line), None)
    if start is None:
        return None
    kept = []
    for line in lines[start + 1:]:
        if not line.startswith("E"):
            break
        content = line[1:]
        if not content.startswith(" " * 9):
            status = re.match(r"\s*assert (-?\d+) == 0", content)
            if status:
                kept.append(f"[compass exited with status {status.group(1)}]")
            break
        kept.append(content[9:])
    return "\n".join(kept).strip()


def failure_reason(text):
    """The line of a failure's output that says the most, shortened"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    conflict = next((line for line in lines if "Because " in line), None)
    if conflict:
        # The resolver explains a conflict in one sentence; its first clause
        # names the packages involved
        clause = conflict.split("Because ", 1)[1]
        return clause.split(", we can conclude")[0][:200]
    errors = [line for line in lines
              if re.match(r"[\w.]*(Error|Exception)\b", line)]
    built = next((line for line in lines if "Failed to build" in line), None)
    if built:
        package = re.search(r"Failed to build `?([^`\s]+)", built)
        return (f"could not compile "
                f"{package.group(1) if package else 'a package'} from source"
                + (f": {errors[-1]}" if errors else ""))[:200]
    # The lines run_point writes per file, which start with the file's path.
    # pytest's FAILED lines say the same further along, so anchor at the start.
    matches = [re.match(r"(\S+): (cannot be compared|differs by )", line)
               for line in lines]
    differing = [m.group(1).rsplit("/", 1)[-1] for m in matches if m]
    if differing:
        count = ("1 output differs" if len(differing) == 1
                 else f"{len(differing)} outputs differ")
        return f"{count}: {', '.join(differing)}"[:200]
    failed = [line for line in lines if line.startswith(("FAILED", "ERROR"))]
    if failed:
        first = failed[0].split(" - ", 1)[-1].removeprefix("AssertionError: ")
        return (f"{len(failed)} checks failed, the first: {first}")[:200]
    if errors:
        return errors[-1][:200]
    return lines[-1][:200] if lines else "no output"


def reason_of(result):
    """Why a result failed, read again from the output it kept, so a cached
    result is explained the same way as a new one"""
    if result.get("detail"):
        return failure_reason(result["detail"])
    return result.get("reason", "no output")


def run_point(python, specs, ctx, fresh=False, wheels_only=False,
              lowest=False):
    """Build one environment, run the suite in it and record the result

    Args:
        python: interpreter as "3.12"
        specs: requirement strings for the dependencies
        ctx: the search Context; its cache is updated in place
        fresh: run even if a cached result exists
        wheels_only: refuse source distributions (see Installer.install)
        lowest: pick the oldest versions allowed (see Installer.install)

    Returns:
        dict with the status, why it failed, the compass run time and the
        versions actually installed; "cached" is set when nothing ran
    """
    key = point_key(python, specs, wheels_only, lowest)
    ctx.visited.add(key)
    cached = ctx.cache.get(key)
    # Failures cached before their reasons were recorded run once more
    unexplained = (cached is not None and cached["status"] == "fail"
                   and "reason" not in cached)
    if cached and not (fresh or ctx.options.no_cache or unexplained):
        return dict(cached, cached=True)

    work_dir = ctx.options.work_dir
    env_dir, summary_file = work_dir / "env", work_dir / "summary.json"
    summary_file.unlink(missing_ok=True)
    result = {"python": python, "specs": sorted(specs),
              "wheels_only": wheels_only}
    started = time.monotonic()
    try:
        binary = ctx.installer.create(env_dir, python)
        ctx.installer.install(binary, specs, wheels_only, lowest)
        ctx.installer.install(binary, ["pytest"])
        # Only pip can install a wheel whose Requires-Python excludes this
        # interpreter, which is the whole point of testing other interpreters
        run([str(env_dir / "bin" / "pip"), "install", "--quiet", "--no-deps",
             "--ignore-requires-python", str(ctx.wheel)])
        environment = dict(
            os.environ,
            MPLBACKEND="Agg",
            COLUMNS="250",
            COMPASS_TEST_TOLERANCE=str(ctx.options.tolerance),
            COMPASS_TEST_SUMMARY=str(summary_file))
        tests = subprocess.run(
            [str(binary), "-m", "pytest", "tests/", "-q",
             "-m", "not version_independent",
             f"--basetemp={work_dir / 'pytest-tmp'}"],
            cwd=REPO, env=environment, capture_output=True, text=True)
        result["returncode"] = tests.returncode
        differing = {}
        if summary_file.exists():
            summary = json.loads(summary_file.read_text())
            result["versions"] = {
                canonicalize_name(name): version
                for name, version in summary["versions"].items()
                if canonicalize_name(name) in ctx.tracked}
            result["duration_s"] = summary.get("duration_s")
            differences = [entry["difference"] for entry in
                           summary["files"].values()
                           if entry.get("difference") is not None]
            result["difference"] = max(differences) if differences else None
            differing = {name: entry for name, entry in
                         summary["files"].items()
                         if entry["status"] == "different"}
            result["worst_files"] = sorted(differing)[:5]
        if tests.returncode == 0:
            result["status"] = "pass"
        else:
            result["status"] = "fail"
            detail = compass_output(tests.stdout)
            if detail is None:
                lines = [f"{name}: " + (
                    "cannot be compared" if entry["difference"] is None
                    else f"differs by {entry['difference']:.3g}")
                    for name, entry in sorted(differing.items())]
                lines += [line for line in tests.stdout.splitlines()
                          if line.startswith(("FAILED", "ERROR"))]
                detail = "\n".join(lines) or f"{tests.stdout}\n{tests.stderr}"
            result["detail"] = detail[-6000:]
            result["reason"] = failure_reason(result["detail"])
    except RuntimeError as error:
        result["status"] = "install-failed"
        result["detail"] = str(error)
        result["reason"] = failure_reason(result["detail"])
    finally:
        shutil.rmtree(env_dir, ignore_errors=True)
        shutil.rmtree(work_dir / "pytest-tmp", ignore_errors=True)
        result.setdefault("duration_s", None)
        result["elapsed_s"] = round(time.monotonic() - started, 1)

    ctx.cache[key] = result
    save_cache(ctx)
    return result


def verdict(result, ctx):
    """A result's status, with its run time judged against this run's baseline

    Kept apart from the cached status, so results from an earlier run are
    re-judged against a baseline measured under the same conditions as now.
    """
    status, duration = result["status"], result.get("duration_s")
    if status != "pass" or not ctx.baseline_s or not duration:
        return status
    ratio = duration / ctx.baseline_s
    if ratio > ctx.options.fail_ratio:
        return "too-slow"
    if ratio > ctx.options.warn_ratio:
        return "slow"
    return "pass"


def passed(result, ctx):
    """Whether a result counts as reproducing the reference"""
    return verdict(result, ctx) in ("pass", "slow")


def describe(result, ctx):
    """The status, with why it failed or how much slower it ran"""
    status = verdict(result, ctx)
    if status in ("slow", "too-slow"):
        ratio = result["duration_s"] / ctx.baseline_s
        status += f" ({ratio:.2f}x the baseline)"
    elif status != "pass":
        status += f": {reason_of(result)}"
    return status + (" (cached)" if result.get("cached") else "")


# ---------------------------------------------------------------------- search

def specs_from(pins, overrides=None, floating=()):
    """Requirement strings pinning everything except the floating packages

    Args:
        pins: {package: version} to pin by default
        overrides: {package: version} replacing some of the pins
        floating: requirement strings ("numba", "numpy>=2") left to the
            resolver; their packages are not pinned
    """
    loose = {requirement_name(spec) for spec in floating}
    specs = []
    for package, version in pins.items():
        if package in loose:
            continue
        specs.append(f"{package}=={(overrides or {}).get(package, version)}")
    specs.extend(floating)
    return specs


def axis_specs(base, package, version, stack=()):
    """Requirements for moving one package away from a regime's reference,
    taking along the partners it cannot move without

    Args:
        stack: requirement strings to leave to the resolver as well
    """
    partners = [p for p in PARTNERS.get(package, []) if p in base]
    floating = partners + [spec for spec in stack if requirement_name(spec)
                           not in (package, *partners)]
    return specs_from(base, {package: str(version)}, floating=floating)


def resolved_pins(pins, result):
    """The pins, updated with the versions a passing run actually installed"""
    resolved = dict(pins)
    resolved.update({name: version for name, version in
                     (result.get("versions") or {}).items() if name in pins})
    return resolved


def nearest_wheels(pins, candidates, python, packages):
    """The packages whose pinned version has no wheel here, moved to the
    closest version that has one: the oldest newer one, or failing that the
    newest older one

    Returns:
        {package: version} to override the pins with
    """
    nearest = {}
    for package in packages:
        pinned, wheels = Version(pins[package]), candidates[(python, package)]
        if pinned in wheels or not wheels:
            continue
        newer = [v for v in wheels if v > pinned]
        nearest[package] = str(newer[0] if newer else wheels[-1])
    return nearest


def closest_resolvable(python, pins, stack, candidates, packages, installer,
                       work_dir):
    """The pins with as little moved as a regime needs, or None

    Starts from nearest_wheels. While the resolver rejects the set, the
    package it names as the cause ("mdtraj==1.10.0 depends on numpy<2") moves
    one wheel newer, until the set resolves.

    Returns:
        {package: version} to override the pins with
    """
    chosen = nearest_wheels(pins, candidates, python, packages)
    movable = set(packages)
    for _ in range(50):
        conflict = installer.conflict(
            python, specs_from(pins, chosen, floating=stack), work_dir)
        if conflict is None:
            return chosen
        causes = re.findall(
            r"([A-Za-z0-9][\w.\-]*)(?:==| )\d[^\s,;]* depends on", conflict)
        culprit = next((canonicalize_name(name) for name in causes
                        if canonicalize_name(name) in movable), None)
        if culprit is None:
            return None
        current = Version(chosen.get(culprit, pins[culprit]))
        newer = [v for v in candidates[(python, culprit)] if v > current]
        if not newer:
            return None
        chosen[culprit] = str(newer[0])
    return None


def reference_attempts(python, pins, stack, candidates, packages, installer,
                       work_dir):
    """The environments to try, in order, as a regime's reference

    The reference versions first. Where they cannot install or run in this
    world, as little moved as it needs, so the regime's reference stays close
    to them and an output that differs can be traced to one package in phase
    2. Only then the newest wheels. Each is worked out only if the one before
    it failed.

    Yields:
        (label, requirement strings, wheels_only)
    """
    yield "reference versions", specs_from(pins, floating=stack), False
    nearest = closest_resolvable(python, pins, stack, candidates, packages,
                                 installer, work_dir)
    if nearest:
        moved = ", ".join(f"{p} {v}" for p, v in sorted(nearest.items()))
        yield (f"nearest wheels ({moved})",
               specs_from(pins, nearest, floating=stack), True)
    yield ("newest wheels",
           specs_from(pins, floating=stack + tuple(packages)), True)


def bisect(start, outward, test):
    """The furthest version along `outward` that passes, walking from `start`

    Compatibility is almost always monotone in the version order, so this
    finds the boundary in about log2(n) runs instead of n.  It finds *a*
    boundary rather than provably the only one, which is enough to state a
    supported range.

    Args:
        start: a version known to pass
        outward: the versions beyond it, nearest first
        test: version -> whether it passes

    Returns:
        (the furthest version that passed, whether the next one out failed)
    """
    best, low, high, blocked = start, 0, len(outward) - 1, False
    while low <= high:
        middle = (low + high) // 2
        if test(outward[middle]):
            best, low = outward[middle], middle + 1
        else:
            high, blocked = middle - 1, True
    return best, blocked


def search_package(python, package, versions, base, stack, ctx, carried=None):
    """The versions of one package that pass on one interpreter in one regime

    Args:
        python: interpreter as "3.12"
        package: the package to move
        versions: its installable versions on this interpreter, oldest first
        base: the regime's reference versions on this interpreter
        stack: the regime's numpy requirement and the packages built for it
        ctx: the search Context
        carried: (interpreter, range) from the previous interpreter of the
            same regime, or None

    Returns:
        {"low", "high": Version, "low_blocked", "high_blocked": bool, "how"};
        a blocked end stopped because the next version out failed, an
        unblocked one because there was no next version to try
    """
    reference = Version(base[package])

    def test(version):
        if version == reference:
            return True  # the regime's reference itself, passed in phase 1
        result = run_point(python, axis_specs(base, package, version), ctx)
        if (result["status"] == "install-failed"
                and "depends on" in result.get("detail", "")):
            # Refused next to the numpy this reference happens to use, which
            # says nothing about the rest of the generation
            result = run_point(python,
                               axis_specs(base, package, version, stack), ctx)
        print(f"      {package}=={version}: {describe(result, ctx)}")
        return passed(result, ctx)

    why_afresh = ""
    if carried:
        source, previous = carried
        inside = [v for v in versions
                  if previous["low"] <= v <= previous["high"]]
        why_afresh = f" (nothing carried from python {source} installs here)"
        if inside:
            # From the carried ends that install here out to this interpreter's
            # reference, which passed in phase 1 even if it has no wheel (a
            # version compiled from source)
            bottom = min(inside[0], reference)
            top = max(inside[-1], reference)
            if all(test(v) for v in sorted({bottom, top})):
                # What lies between them is taken to pass. Past an end the
                # previous interpreter saw fail there are only versions further
                # out than that failure: taken to fail here too and not tried,
                # unless this reference has already passed beyond it
                newer = [v for v in versions if v > top]
                older = [v for v in reversed(versions) if v < bottom]
                if previous["high_blocked"] and top <= previous["high"]:
                    high, high_blocked = top, bool(newer)
                else:
                    high, high_blocked = bisect(top, newer, test)
                if previous["low_blocked"] and bottom >= previous["low"]:
                    low, low_blocked = bottom, bool(older)
                else:
                    low, low_blocked = bisect(bottom, older, test)
                return {"low": low, "high": high, "low_blocked": low_blocked,
                        "high_blocked": high_blocked,
                        "how": f"carried from python {source}"}
            why_afresh = f" (an end carried from python {source} failed)"

    high, high_blocked = bisect(
        reference, [v for v in versions if v > reference], test)
    low, low_blocked = bisect(
        reference, [v for v in reversed(versions) if v < reference], test)
    return {"low": low, "high": high, "low_blocked": low_blocked,
            "high_blocked": high_blocked,
            "how": f"searched from the reference{why_afresh}"}


# ---------------------------------------------------------------------- report

def credit_partners(ranges, regime_specs, candidates, ctx):
    """Raise a ceiling to the newest version that passed as a partner

    A package moves with its partners left to the resolver, so a failure can be
    the partner's fault.  When the partner's own search then pairs the two one
    version older and they pass, the package's version was not the problem.
    """
    for (regime, python, package), found in ranges.items():
        allowed = Requirement(regime_specs[regime]).specifier
        for key in ctx.visited:
            result = ctx.cache.get(key)
            if (not result or result["python"] != python
                    or not passed(result, ctx)):
                continue
            versions = result.get("versions") or {}
            if (package in versions and versions.get("numpy") in allowed
                    and Version(versions[package]) > found["high"]):
                found["high"] = Version(versions[package])
                found["high_blocked"] = any(
                    v > found["high"] for v in candidates[(python, package)])


def format_range(found, wheels):
    """"1.22.0 .. 1.26.4 (older fail, newest available)", * = no wheel"""
    def end(version):
        return f"{version}{'' if version in wheels else '*'}"
    why = (("older fail" if found["low_blocked"] else "oldest available")
           + ", " + ("newer fail" if found["high_blocked"]
                     else "newest available"))
    return f"{end(found['low'])} .. {end(found['high'])}  ({why})"


def floor_of(rows):
    """The lowest version that holds across some ranges

    An end that stopped because the next version failed constrains them all.
    One that ran out of versions does not: the resolver never picks a version
    that has no wheel for the interpreter at hand.
    """
    return max([r["low"] for r in rows if r["low_blocked"]]
               + [min(r["low"] for r in rows)])


def declared(rows):
    """One range that holds on every interpreter of a regime, or None"""
    failed_above = [r["high"] for r in rows if r["high_blocked"]]
    low = floor_of(rows)
    high = min(failed_above + [max(r["high"] for r in rows)])
    if low > high:
        return None
    return {"low": low, "high": high,
            "low_blocked": any(r["low_blocked"] for r in rows),
            "high_blocked": bool(failed_above)}


def join_regimes(windows):
    """One range per package from the ranges of each numpy generation

    A floor is raised by a failure in any generation: a release older than a
    generation cannot say it does not run on it, so the resolver would pair the
    two and compass would break.  The ceiling is the newest that passed in any
    of them: a release that leaves a generation behind does say so, and the
    resolver keeps them apart.  numpy's own ranges do not overlap, so its floor
    is simply the lowest.

    Args:
        windows: {(regime, package): range or None}

    Returns:
        {package: (low, high, capped)}, capped meaning that a version newer
        than high failed
    """
    by_package = {}
    for (_, package), window in sorted(windows.items()):
        if window:
            by_package.setdefault(package, []).append(window)
    joined = {}
    for package, rows in by_package.items():
        high = max(r["high"] for r in rows)
        capped = any(r["high_blocked"] for r in rows if r["high"] == high)
        low = (min(r["low"] for r in rows) if package == "numpy"
               else floor_of(rows))
        joined[package] = (low, high, capped)
    return joined


def report(ranges, regimes, unusable, candidates, pythons, not_searched, ctx):
    """Print the ranges found and the pyproject.toml lines they support

    Returns:
        The dependencies among those lines, as requirement strings
    """
    print("\nresults per interpreter and regime")
    for regime, python, package in sorted(
            ranges, key=lambda k: (k[0], Version(k[1]), k[2])):
        found = ranges[(regime, python, package)]
        print(f"  {regime:4s} py{python:5s} {package:12s} "
              f"{format_range(found, candidates[(python, package)])}")
    print("\n  * no wheel for this platform: installed by compiling from "
          "source")
    together = [f"{package} with {', '.join(others)}"
                for package, others in (
                    (package, [p for p in others if p in ctx.tracked])
                    for package, others in PARTNERS.items())
                if package in ctx.tracked and others]
    print(f"  moved together: {'; '.join(together)};\n  the versions the "
          f"resolver picked for each run are in "
          f"{ctx.options.work_dir / 'results.json'}")

    slow = [ctx.cache[key] for key in sorted(ctx.visited)
            if key in ctx.cache
            and verdict(ctx.cache[key], ctx) in ("slow", "too-slow")]
    if slow:
        print(f"\nslower than {ctx.options.warn_ratio}x the "
              f"{ctx.baseline_s} s baseline:")
        for result in slow:
            print(f"  python {result['python']}: {result['duration_s']} s, "
                  + " ".join(result["specs"]))

    working = sorted({python for python, _ in regimes}, key=Version)
    print(f"\ninterpreters that passed: {', '.join(working)}")
    for python in pythons:
        if python not in working:
            print(f"  python {python} did not: "
                  + "; ".join(unusable.get(python, ["no regime tried"])))
    if not ranges:
        return []

    per_regime = {}
    for (regime, _, package), found in ranges.items():
        per_regime.setdefault((regime, package), []).append(found)
    windows = {key: declared(rows) for key, rows in per_regime.items()}

    # numpy differs by definition: it is what tells the regimes apart
    by_package = {}
    for (regime, package), window in sorted(windows.items()):
        if window and package != "numpy":
            by_package.setdefault(package, {})[regime] = window
    differing = {package: by_regime
                 for package, by_regime in by_package.items()
                 if len({(w["low"], w["high"])
                         for w in by_regime.values()}) > 1}
    if differing:
        print("\nranges that differ between regimes (in the block below, a "
              "floor set by a failure\nin one regime holds for all of them):")
        for package, by_regime in sorted(differing.items()):
            print(f"  {package:12s} " + ", ".join(
                f"{regime} {window['low']} .. {window['high']}"
                for regime, window in sorted(by_regime.items())))

    joined = join_regimes(windows)

    def bounds(package):
        """A floor always, a ceiling only below the first failing version"""
        low, high, capped = joined[package]
        if not capped:
            return f">={low}"
        newer = [v for (_, name), versions in candidates.items()
                 if name == package for v in versions if v > high]
        return f">={low},<{min(newer)}" if newer else f">={low},<={high}"

    # What was tried beyond the newest interpreter that passed did not pass
    newer_pythons = [p for p in pythons if Version(p) > Version(working[-1])]
    python_cap = f",<{newer_pythons[0]}" if newer_pythons else ""
    wheels_anywhere = {}
    for (_, package), versions in candidates.items():
        wheels_anywhere.setdefault(package, set()).update(versions)
    lines = [f'requires-python = ">={working[0]}{python_cap}"',
             "dependencies = ["]
    for package in sorted(joined):
        low = joined[package][0]
        note = ("" if low in wheels_anywhere.get(package, ())
                else f"  # {low}: no wheel for {platform_name()}, "
                     f"compiled from source")
        lines.append(f'    "{package}{bounds(package)}",{note}')
    lines.append("]")
    no_range = sorted({package for _, package in windows} - set(joined))
    if no_range:
        lines.append(f"# no range holds on every interpreter: "
                     f"{', '.join(no_range)}")
    if not_searched:
        lines.append(f"# not searched (--axes): {', '.join(not_searched)}")
    print("\nsupported by these results (a ceiling only where a newer version "
          "failed):\n")
    print("\n".join(lines))
    return [f"{package}{bounds(package)}" for package in sorted(joined)]


def check_block(requirements, regimes, regime_specs, ctx):
    """Install the suggested block as a resolver would and run the suite

    The newest it allows is what `pip install` picks.  The oldest needs uv, and
    takes wheels only: on each interpreter the oldest it can actually install.
    """
    print("\nphase 3: the block above as installed, newest and oldest")
    broken = []
    for python, name in sorted(regimes, key=lambda item: (item[1],
                                                          Version(item[0]))):
        specs = [*requirements, regime_specs[name]]
        for corner, lowest in (("newest", False), ("oldest", True)):
            if lowest and not ctx.installer.uv:
                continue
            result = run_point(python, specs, ctx, wheels_only=lowest,
                               lowest=lowest)
            print(f"  python {python}, regime {name}, {corner}: "
                  f"{describe(result, ctx)}")
            if passed(result, ctx):
                print("      " + ", ".join(
                    f"{package} {version}" for package, version
                    in sorted((result.get("versions") or {}).items())))
            else:
                broken.append(f"python {python} {name} {corner}")
    if broken:
        print(f"\n{WARN}the block above does not hold at: "
              f"{', '.join(broken)}{RESET}")
    else:
        print("\nthe block above holds at every corner")


# ------------------------------------------------------------------------ main

def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.strip().splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path,
                        default=Path.home() / ".cache" / "compass-compat",
                        help="where environments, caches and results live "
                             "(must not be on a tmpfs: each environment is "
                             "hundreds of MB)")
    parser.add_argument("--pythons", default="",
                        help="interpreters to try, comma separated (default: "
                             "every CPython the installer can provide)")
    parser.add_argument("--axes", default="",
                        help="packages to bisect besides numpy, comma "
                             "separated (default: every dependency in "
                             "pyproject.toml)")
    parser.add_argument("--regimes", default="",
                        help="numpy generations to search, comma separated, "
                             "as np1,np2 (default: every one with wheels)")
    parser.add_argument("--tolerance", type=float, default=1e-4,
                        help="largest accepted difference between two saved "
                             "values (default: one rounding step)")
    parser.add_argument("--warn-ratio", type=float, default=1.5,
                        help="report a pass as slow above this times the "
                             "baseline duration")
    parser.add_argument("--fail-ratio", type=float, default=3.0,
                        help="reject a pass above this times the baseline "
                             "duration")
    parser.add_argument("--dry-run", action="store_true",
                        help="phase 0 only: print the candidate versions and "
                             "install nothing")
    parser.add_argument("--smoke", action="store_true",
                        help="only run the timing baseline, to check this "
                             "script works")
    parser.add_argument("--no-cache", action="store_true",
                        help="re-run points that are already in results.json")
    return parser.parse_args(argv)


def search(options, installer):
    """Run the phases and print the report"""
    options.work_dir.mkdir(parents=True, exist_ok=True)
    options.fingerprint = fingerprint(options)

    reference_python, reference = reference_environment()
    dependencies = declared_dependencies()
    unrecorded = [p for p in dependencies if p not in reference]
    if unrecorded:
        raise SystemExit(f"pyproject.toml depends on {', '.join(unrecorded)}, "
                         f"which {REFERENCE_DIR} was not made with: "
                         f"regenerate it with the current compass")
    # A package the reference had and compass no longer declares stays in the
    # baseline, which reproduces that environment, but out of the search
    pins = {package: reference[package] for package in dependencies}
    partners = [p for p in NUMPY_STACK[1:] if p in pins]

    available = installer.pythons()
    if reference_python not in available:
        raise SystemExit(f"the reference outputs were made with python "
                         f"{reference_python}, which is not available here")
    wanted = [p for p in options.pythons.split(",") if p] or available
    missing = [p for p in wanted if p not in available]
    if missing:
        print(f"{WARN}skipping interpreters that are not available: "
              f"{', '.join(missing)}{RESET}\n")
    considered = sorted((p for p in wanted if p in available), key=Version)
    if not considered:
        raise SystemExit("no usable interpreter found")

    # numpy is always searched; --axes chooses among the others
    independent = [p for p in dependencies if p not in NUMPY_STACK]
    others = [p for p in dependencies if p != "numpy"]
    requested = [a for a in options.axes.split(",") if a]
    axes = [a for a in others if not requested or a in requested]
    pypi_dir = options.work_dir / "pypi"
    pypi_dir.mkdir(exist_ok=True)

    # ----------------------------------------------------------- phase 0
    print(f"phase 0: versions with a wheel for {platform_name()}, per "
          f"interpreter (PyPI metadata)")
    candidates = {}
    for python in considered:
        print(f"  python {python}")
        for package in dependencies:
            versions = supported_versions(package, python, pypi_dir)
            candidates[(python, package)] = versions
            if versions:
                print(f"    {package:14s} {len(versions):4d} versions, "
                      f"{versions[0]} .. {versions[-1]}")
            else:
                print(f"    {package:14s} {WARN}none{RESET}")

    # A package that publishes wheels, but none for an interpreter, does not
    # support it yet or any more. One with no wheels anywhere says nothing.
    pythons, unusable = [], {}
    for python in considered:
        lacking = [package for package in dependencies
                   if not candidates[(python, package)]
                   and any(candidates[(other, package)]
                           for other in considered)]
        if lacking:
            reason = f"no wheel for {', '.join(lacking)}"
            print(f"  {WARN}python {python} left out: {reason}{RESET}")
            unusable[python] = [reason]
        else:
            pythons.append(python)

    if options.dry_run:
        print("\ndry run: nothing installed")
        return

    ctx = Context(options, installer, build_wheel(options.work_dir),
                  load_cache(options), tracked=set(reference))
    print(f"\nbuilt {ctx.wheel.name}")

    # ----------------------------------------------------------- phase 1
    print("\nphase 1: timing baseline, then the reference environment per "
          "interpreter and regime")
    # Measured afresh every run, with the same installer as everything else,
    # so the timing comparisons share their conditions
    baseline = run_point(reference_python, specs_from(reference), ctx,
                         fresh=True)
    print(f"  python {reference_python}, reference versions: "
          f"{describe(baseline, ctx)} in {baseline['elapsed_s']} s "
          f"(compass run {baseline.get('duration_s')} s: the timing baseline)")
    if baseline["status"] != "pass":
        print(baseline.get("detail", ""))
        raise SystemExit("the versions that made the reference outputs do not "
                         "reproduce them; fix that before searching outwards")
    ctx.baseline_s = baseline["duration_s"]

    if options.smoke:
        print("\nsmoke test passed: environment creation, wheel install, "
              "tolerant comparison and caching all work")
        return

    regime_specs = numpy_regimes(candidates)
    requested_regimes = [r for r in options.regimes.split(",") if r]
    regimes = {}
    for name, spec in regime_specs.items():
        if requested_regimes and name not in requested_regimes:
            continue
        stack = (spec, *partners)
        for python in pythons:
            if not regime_versions(candidates, python, "numpy", spec):
                print(f"  python {python}, regime {name}: skipped, no "
                      f"{spec} wheel for this interpreter")
                unusable.setdefault(python, []).append(
                    f"{name}: no {spec} wheel")
                continue
            attempts = reference_attempts(python, pins, stack, candidates,
                                          independent, installer,
                                          options.work_dir)
            for label, specs, wheels_only in attempts:
                result = run_point(python, specs, ctx, wheels_only=wheels_only)
                print(f"  python {python}, regime {name}, {label}: "
                      f"{describe(result, ctx)}")
                if passed(result, ctx):
                    base = resolved_pins(pins, result)
                    regimes[(python, name)] = base
                    print("      reference: " + ", ".join(
                        f"{package} {version}"
                        for package, version in sorted(base.items())))
                    break
            else:
                unusable.setdefault(python, []).append(
                    f"{name}: {reason_of(result)}")

    # ----------------------------------------------------------- phase 2
    print("\nphase 2: one package at a time, bisected within each regime")
    ranges, carried = {}, {}
    for python, name in sorted(regimes,
                               key=lambda item: (item[1], Version(item[0]))):
        base = regimes[(python, name)]
        print(f"  python {python}, regime {name}")
        for package in ["numpy", *axes]:
            versions = regime_versions(candidates, python, package,
                                       regime_specs[name])
            if not versions:
                print(f"    {package}: no wheel for python {python}")
                continue
            found = search_package(python, package, versions, base,
                                   (regime_specs[name], *partners), ctx,
                                   carried.get((name, package)))
            ranges[(name, python, package)] = found
            carried[(name, package)] = (python, found)
            print(f"    {package}: "
                  f"{format_range(found, candidates[(python, package)])}, "
                  f"{found['how']}")

    credit_partners(ranges, regime_specs, candidates, ctx)
    requirements = report(ranges, regimes, unusable, candidates, considered,
                          sorted(set(others) - set(axes)), ctx)
    # compass cannot run without what the block leaves out
    left_out = sorted(set(dependencies)
                      - {requirement_name(spec) for spec in requirements})
    if left_out:
        print(f"\nphase 3 skipped: the block leaves out "
              f"{', '.join(left_out)}")
    else:
        check_block(requirements, regimes, regime_specs, ctx)
    print(f"\nfull results: {options.work_dir / 'results.json'}")


def main():
    options = parse_arguments()
    installer = Installer()
    note = installer.note()
    if note:
        print(note + "\n")
    try:
        search(options, installer)
    finally:
        # Repeated at the end, where a long run's output is actually read
        if note:
            print("\n" + note)


if __name__ == "__main__":
    main()
