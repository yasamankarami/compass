# Changelog

## Unreleased

- Every run writes `provenance.json` in the output directory: compass and dependency
  versions, command, configuration, seeds, and SHA-256 fingerprints of all input files
- `compass --help` and `compass --version`; wrong arguments now give a usage message (exit code 2)
  instead of a Python traceback

### Changed outputs

- **Fixed:** CP (COMMPROP), GC and MI were computed on the first *n* atoms of the topology
  (in the 1KX5 example: nucleotides 1–41 of the first DNA strand) instead of each residue's
  CA / C5' atom. All results produced with ≤1.0.0 are affected: COMMPROP, GC, MI, ADJACENCY
  and every network output that depends on edge weights (centralities, edge betweenness,
  hotspots, top paths). Edges themselves, communities and cliques are unchanged.
  Residues without exactly one CA or C5' atom now stop the run with an error.
- **Fixed:** CP subtracted the mean distance divided by the chunk size (100 frames, or 1 for
  a final 1-frame chunk) instead of the mean itself, so it measured roughly the squared mean
  distance instead of the variance of the distance (paper Eq. 4). Affects COMMPROP, ADJACENCY
  and every weight-dependent network output (centralities, edge betweenness, hotspots, top paths).
