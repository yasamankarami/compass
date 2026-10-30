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
- **Fixed:** GC and MI did not implement the paper's Eqs. 1–3: the x/y/z covariances were
  averaged into a single number (which made results depend on the molecule's orientation in
  the simulation box) and MI was computed as ½ ln(1 + r²). Now the Gaussian mutual information
  of the 3-D positions, GC = √(1 − exp(−2I/3)), with GC = 1 on the diagonal. Ported from
  Alireza Noroozi's fork. Affects GC, MI, ADJACENCY and every weight-dependent network output.
- **Fixed:** the salt-bridge distance test compared against k^k instead of k² (0.32^0.32,
  an effective 8.3 Å instead of 3.2 Å), so once two residues touched anywhere, any acidic O
  within 8.3 Å of a basic N counted as a salt bridge (e.g. i/i+4 pairs on the same helix).
  Affects SALTBRIDGES, INTERACTIONS, ADJACENCY and weight-dependent network outputs.
- **Fixed:** edge weights (couplings, high = strong) were used directly as path costs, so
  shortest paths, betweenness and closeness favoured the weakest couplings, and the "top"
  paths were ranked weakest first. Paths now minimise cost = −log(coupling), i.e. maximise
  the product of couplings, and top paths are ranked strongest first. Graph JSONs gain a
  `cost` attribute; `weight` still holds the coupling. Affects centralities, edge
  betweenness, hotspots, top paths and alternative paths.
  **Known limitation:** with the current adjacency, the strongest paths are single edges
  between neighbouring residues (coupling 1.0), so the top-paths file is not informative
  until the ranking criterion is revised; the file and the run log say so.
