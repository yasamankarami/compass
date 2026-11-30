# Changelog

## 1.1.2 (2026-11-30)

- Published on PyPI as `mdcompass` (`pip install mdcompass`), as the name compass was
  already taken there. The command and the Python module are still `compass`.
- numpy 1.23 or newer, the oldest version that mdtraj 1.10.2 accepts.

## 1.1.1 (2026-11-30)

- Console messages no longer start with emoji. Results are unchanged.

## 1.1 (2026-11-27)

Maintenance release. `v1.0+jctc2025` is the code as published with Bheemireddy et al.,
J. Chem. Theory Comput. 2025 (doi:10.1021/acs.jctc.5c00445). Numerical results differ
slightly from 1.0 because of the fixes below.

### Installation and reproducibility

- Installable with pip (`pyproject.toml`); tested dependency ranges.
- `environment.yml` removed: install with pip.
- All random steps are seeded from one configurable seed.
- Each run writes `provenance.json` (versions, configuration, seeds, input checksums).
- Regression test that reruns the example and compares it with the reference output.

### Command line

- `compass --help` and `compass --version`; clearer messages for wrong arguments.
- Options to skip optional outputs: `--no-images` (PNG plots), `--no-pymol` (PyMOL
  scripts) and `--no-shortest-paths` (shortest paths between all residue pairs and the
  top paths taken from them). All other outputs are unchanged.

### Fixes

- Fixed an atom-indexing bug: CP, GC and MI now use each residue's CA / C5' atom.
- Fixed small issues in formulas so they match the paper: CP variance (Eq. 4), GC and MI
  (Eqs. 1–3, as in Alireza Noroozi's fork) and the salt-bridge distance cutoff.
- Removed a 0.3 threshold on PCA distances that is not part of the method.
- Alternative paths: residues are found by number and chain (fixes an off-by-one), and
  each source/target pair gets its own output files.
- Residue labels are read from the topology, so they stay aligned with the network nodes.
- Runs with several trajectories no longer fail when writing the visualisation PDB.

### PyMOL scripts

- Scripts open from any folder, show the topology structure, and handle blank chain IDs;
  `graph_all.pml` shows the structure as cartoon again.
- Top paths: one group per path (`path_1`, `path_2`, …), line thickness from edge
  betweenness; `hide_paths` / `show_paths` help show one path at a time.
- Alternative paths: one coloured group per path.
