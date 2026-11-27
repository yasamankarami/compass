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
- **Fixed:** distances up to 0.3 in the PCA map were set to 0 before building the adjacency,
  which gave those residue pairs a coupling of exactly 1 (664 edges in the 1KX5 example).
  The rule is not in the paper. Affects ADJACENCY, graph JSON weights, centralities, edge
  betweenness, hotspots, top paths and alternative paths. Communities and cliques are
  unchanged.
- **Fixed:** alternative paths between two residues. Residues are now found by number and
  chain; the number used to be taken as the node index, which picked the next residue, or
  one in another chain. Each source and target pair gets its own
  `_alt_paths_<source>_<target>.txt` and `.pml`, where every pair used to overwrite the same
  file, and repeated pairs run once. A residue that is missing or ambiguous stops the run
  with an error.
- **Fixed:** residue labels are read from the topology, not from the PDB written for
  PyMOL. Writing that PDB shortens residue names, and some come back as another residue
  (an NMET read as an NME cap), which shifted every label after them. The run stops with
  an error if the topology and the matrices disagree on the number of residues.
- **Fixed:** runs with several trajectories crashed while writing the PDB for the
  visualisations; it now comes from the first frame of the first trajectory.
- **Fixed (PyMOL scripts):** the scripts load the PDB from their own folder, so they open
  from anywhere (dragged in, File > Open), not only from the results folder. Residues
  with a blank chain are selected correctly. The alternative paths form one coloured
  group per path.
- **New (PyMOL scripts):** the top paths form one closed group, `top_paths`, holding one
  group per path (`path_1`, `path_2`, … in the order of the top-paths file), so each path
  can be shown on its own. A path's steps are drawn as cylinders in one object, each as
  thick as before (following its edge betweenness), and its residues as spheres. A step
  shared by several paths is drawn in each of them. The script adds two PyMOL commands,
  `hide_paths` and `show_paths`, which switch every path group off or on so that paths
  can then be clicked on one at a time; a note in the PyMOL console says so.
- **Fixed (PyMOL scripts):** a PDB topology is shown as it is again, copied into the network
  folder under its own name. The scripts showed a PDB written from the first frame of the
  trajectory (`<topology>_internal.pdb`, saved next to the topology). Where the trajectory
  lists the atoms in another order than the topology, that frame mixes them up within each
  residue, and PyMOL drew the protein as a dashed line without secondary structure. Other
  topology formats still get the first frame.
