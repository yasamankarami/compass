# Changelog

## Unreleased

- Every run writes `provenance.json` in the output directory: compass and dependency
  versions, command, configuration, seeds, and SHA-256 fingerprints of all input files
- `compass --help` and `compass --version`; wrong arguments now give a usage message (exit code 2)
  instead of a Python traceback
