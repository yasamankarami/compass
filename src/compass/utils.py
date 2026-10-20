"""
Helpers shared across the compass subpackages
"""
import hashlib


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
