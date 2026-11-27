# Created by gonzalezroy at 6/6/24
"""
Run the computation of descriptors
"""

# %%
import argparse
import os
import time
from os.path import join
from resource import getrusage as resource_usage, RUSAGE_SELF
from time import time as timestamp
import mdtraj as md

import compass
import compass.descriptors.config as cfg
import compass.descriptors.geometry as geom
import compass.descriptors.main as mm
import compass.descriptors.pca as pca
import compass.descriptors.topo_traj as tt
import compass.network.generals as gn
from compass.utils import derive_seed, write_provenance


def parse_cli():
    """
    Parse the command line

    Returns:
        cli: namespace with the path to the configuration file
    """
    parser = argparse.ArgumentParser(
        prog="compass",
        description="Communication pathway analysis within protein-nucleic "
                    "acid complexes from MD simulations")
    parser.add_argument("config", help="path to the configuration file")
    parser.add_argument("--version", action="version",
                        version=f"compass {compass.__version__}")
    parser.add_argument("--no-images", action="store_true",
                        help="do not write the PNG plots")
    parser.add_argument("--no-pymol", action="store_true",
                        help="do not write the PyMOL scripts")
    parser.add_argument("--no-shortest-paths", action="store_true",
                        help="do not compute the shortest paths between all "
                             "residue pairs, nor the top paths that come "
                             "from them (the slowest and largest output)")
    return parser.parse_args()


def runner():
    """
    Entry point for running the compass workflow
    """
    # =========================================================================
    # 1. Prelude
    # =========================================================================
    start_time, start_resources = timestamp(), resource_usage(RUSAGE_SELF)
    first_timer = time.time()
    # Parse command line and configuration file
    cli = parse_cli()
    config_path = cli.config
    arg, dict_arg = cfg.parse_params(config_path)
    # Optional outputs, all written unless switched off on the command line
    arg.images = not cli.no_images
    arg.pymol = not cli.no_pymol
    arg.shortest_paths = not cli.no_shortest_paths

    # Derive one seed per stochastic step and record how this run was made
    seeds = {step: derive_seed(arg.seed, step) for step in
             ("pca", "leiden", "pymol_communities", "pymol_cliques")}
    write_provenance(arg, dict_arg, config_path, seeds,
                     join(arg.out_dir, "provenance.json"))

    # Prepare data structures
    (mini_traj, trajs, resids_to_atoms, resids_to_noh, calphas, oxy, nitro,
     donors, hydros, acceptors, corr_indices) = tt.prepare_datastructures(
        arg, first_timer)

    # =========================================================================
    # 2. Compute descriptors
    # =========================================================================
    (ave_min_dist, occ_nb, cp, occ_sb, occ_hb, occ_int, mi,
     gc) = mm.compute_descriptors(mini_traj, trajs, arg, resids_to_atoms,
                                  resids_to_noh, calphas, oxy, nitro, donors,
                                  hydros, acceptors, corr_indices, first_timer)
    # invert CP matrix
    cp = abs(cp - max(cp))

    # =========================================================================
    # 3. Save matrices
    # =========================================================================
    n = len(resids_to_atoms)
    matrices, matrices_names = geom.process_matrices(
        arg, n, ave_min_dist, occ_nb, cp, occ_sb, occ_hb, occ_int, mi,
        gc, first_timer)

    # =========================================================================
    # 4. Perform PCA & generate adjacency matrix from PCA results
    # =========================================================================
    # Select the matrices to be used in the PCA
    adj_name = pca.run_pca(arg, matrices, n, first_timer,
                           seed=seeds["pca"])

    # =========================================================================
    # 5. Perform network analyses
    # =========================================================================
    # Construct graphs
    arg.adjacency_file = adj_name
    arg.min_dist_matrix_file = matrices_names["MINDIST"]
    arg.network_dir = join(arg.out_dir, 'network')
    os.makedirs(arg.network_dir, exist_ok=True)
    dist_cutoffs = [dict_arg["distance cutoffs"]["Graph"],
                    dict_arg["distance cutoffs"]["Cliques"]]

    # The structure for the visualizations: a PDB topology as it is, as in the
    # paper's runs, so its names and atom order are the user's own. A frame of
    # a trajectory that lists the atoms in another order than the topology
    # mixes them up within each residue, and PyMOL then finds no secondary
    # structure. Other topologies get the first frame of the first trajectory.
    # Only the PyMOL scripts use it.
    if not arg.pymol:
        arg.pdb_file_path = None
    elif os.path.splitext(arg.topo)[1].lower() == '.pdb':
        arg.pdb_file_path = arg.topo
    else:
        dirname, filename = os.path.split(arg.topo)
        pdb_name = join(dirname, f'{filename.split(".")[0]}_internal.pdb')
        parsed = md.load_frame(arg.traj.split()[0], 0, top=arg.topo)
        parsed.save_pdb(pdb_name)
        arg.pdb_file_path = pdb_name

    gn.process_graphs(arg, dist_cutoffs)
    graph_time = round(time.time() - first_timer, 2)
    print(f' ⏳  Until graphs construction: {graph_time} s')

    # Compute network parameters
    gn.process_graph_files(arg.network_dir, dist_cutoffs[0],
                           shortest_paths=arg.shortest_paths)
    network_time = round(time.time() - first_timer, 2)
    print(f' ⏳  Until network parameters computed: {network_time} s')

    # Compute communities and cliques
    gn.process_graph_files_for_communities_and_cliques(arg.network_dir,
                                                       dist_cutoffs[0],
                                                       dist_cutoffs[1],
                                                       seed=seeds["leiden"])
    clique_time = round(time.time() - first_timer, 2)
    print(f' ⏳  Until communities and cliques detection: {clique_time} s')

    # =========================================================================
    # 6. Generate PyMOL scripts
    # =========================================================================
    if arg.pymol:
        gn.generate_pymol_scripts(
            arg.network_dir, arg.pdb_file_path, dist_cutoffs[0],
            dist_cutoffs[1], communities_seed=seeds["pymol_communities"],
            cliques_seed=seeds["pymol_cliques"])
    if dict_arg["paths"]["find_path"] == 'True':
        # Every source with every target, each pair once
        source_residues, target_residues = (
            list(dict.fromkeys(residue.strip() for residue in
                               dict_arg["paths"][key].split(",")))
            for key in ("sources", "targets"))

        for source_residue in source_residues:
            for target_residue in target_residues:
                gn.find_paths(arg.pdb_file_path, arg.network_dir,
                              dist_cutoffs[0], source_residue, target_residue)

    end_resources, end_time = resource_usage(RUSAGE_SELF), timestamp()
    real_time = end_time - start_time
    user_time = end_resources.ru_utime - start_resources.ru_utime
    system_time = end_resources.ru_stime - start_resources.ru_stime
    print(f" ⏳  User Time: {user_time:.2f} seconds")
    print(f" ⏳  System Time: {system_time:.2f} seconds")
    print(f" ⏳  Wall Clock Time: {real_time:.2f} seconds")
    print(f"**** -------Normal Termination -------****")
