"""
Helpers shared across the compass subpackages
"""
import hashlib
import json
import platform
import re
import sys
from datetime import datetime
from importlib.metadata import requires, version
from os.path import abspath, getsize

import compass


def derive_seed(master_seed, name):
    """
    Derive a deterministic sub-seed for a named stochastic step

    Each step gets its own seed so that steps never share a random stream,
    while all of them remain fully determined by the master seed. Seeds are
    derived from the step name (not its position), so adding a new step does
    not change the seeds of existing ones.

    Args:
        master_seed: the seed given by the user (or the default one)
        name: stable identifier of the stochastic step (e.g. "leiden")

    Returns:
        seed: a non-negative integer that fits in a signed 32-bit int
    """
    digest = hashlib.sha256(f"{master_seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def hash_file(path, block_size=1 << 20):
    """
    Compute the SHA-256 fingerprint of a file, reading it in blocks

    Args:
        path: path to the file
        block_size: number of bytes read at a time

    Returns:
        digest: hexadecimal SHA-256 digest of the file contents
    """
    sha = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(block_size), b""):
            sha.update(block)
    return sha.hexdigest()


def dependency_versions():
    """
    Installed versions of the runtime dependencies declared by compass

    Returns:
        versions: dict mapping each dependency name to its installed version
    """
    versions = {}
    for requirement in requires(compass.__distribution__) or []:
        if "extra ==" in requirement:
            continue
        name = re.split(r"[<>=!~;\[ ]", requirement, maxsplit=1)[0]
        versions[name] = version(name)
    return versions


def write_provenance(arg, dict_arg, config_path, seeds, out_path):
    """
    Record how a run was made: code and dependency versions, configuration,
    seeds, and fingerprints of every input file

    Args:
        arg: namespace with the parsed arguments
        dict_arg: raw configuration, as read from the config file
        config_path: path to the config file
        seeds: dict mapping each stochastic step to its derived seed
        out_path: path of the JSON file to write
    """
    input_paths = [config_path, arg.topo] + arg.traj.split()
    inputs = [{"path": abspath(path), "size": getsize(path),
               "sha256": hash_file(path)} for path in input_paths]

    provenance = {
        "compass_version": compass.__version__,
        "started": datetime.now().isoformat(timespec="seconds"),
        "command": sys.argv,
        "python": platform.python_version(),
        "dependencies": dependency_versions(),
        "seed": arg.seed,
        "derived_seeds": seeds,
        "config": dict_arg,
        "inputs": inputs,
    }
    with open(out_path, "w") as file:
        json.dump(provenance, file, indent=2)
