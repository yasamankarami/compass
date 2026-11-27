import os
import random
import re

from Bio import PDB

from compass.network.read_files import ReadFiles

# Colours given to the paths in turn, distinct from each other and from the
# white background
PATH_COLORS = ["skyblue", "orange", "forest", "magenta", "yelloworange",
               "teal", "salmon", "purple", "olive", "slate", "brown",
               "hotpink"]


# Radius in angstrom of a top-path step per unit of line thickness, which
# runs from 1 to 11 with the step's edge betweenness
TOP_PATH_RADIUS = 0.12

# Draws a top path's steps in PyMOL as dark grey cylinders, in one object:
# _compass_path_steps(name, [(chain1, resi1, chain2, resi2, radius), ...])
TOP_PATHS_PYTHON = """python
from pymol.cgo import CYLINDER
_compass_xyz = {}
cmd.iterate_state(1, '_top_paths_atoms',
                  '_compass_xyz[(chain.strip(), resi)] = (x, y, z)',
                  space={'_compass_xyz': _compass_xyz})
def _compass_path_steps(name, steps):
    cgo = []
    for chain1, resi1, chain2, resi2, radius in steps:
        cgo += [CYLINDER, *_compass_xyz[(chain1, resi1)],
                *_compass_xyz[(chain2, resi2)], radius,
                0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    cmd.load_cgo(cgo, name)
# Switch the path groups themselves off or on, not their members: a group
# remembers which members were on, so `disable path_*` would leave every path
# empty, and switching top_paths off would bring back all paths at the next click
def _compass_switch_paths(on):
    import re
    for name in cmd.get_names('all'):
        if re.fullmatch(r'path_\\d+', name):
            (cmd.enable if on else cmd.disable)(name)
cmd.extend('hide_paths', lambda: _compass_switch_paths(False))
cmd.extend('show_paths', lambda: _compass_switch_paths(True))
python end
"""

# How to look at one top path at a time, printed when the script has run
TOP_PATHS_HELP = (
    "/print('\\nTop paths: one group per path, path_1, path_2, ... in the "
    "order of the top-paths file. To see one path at a time, type: "
    "hide_paths  then click a path in the panel. "
    "To see them all again, type: show_paths\\n')\n")

def residue_selection(res_num, chain_id, atom_name=None):
    """
    PyMOL selection of a residue's representative atom.

    A blank chain is written as chain '': PyMOL reads `resi 1 and chain  and
    name CA` as the CA of every residue, not of residue 1.

    Args:
        res_num: Residue number.
        chain_id (str): Chain identifier, possibly blank.
        atom_name (str): Atom to select; CA or C5' if None.

    Returns:
        str: The selection, in parentheses.
    """
    chain = str(chain_id).strip() or "''"
    atom = f"name {atom_name}" if atom_name else "(name CA or name C5')"
    return f"(chain {chain} and resi {res_num} and {atom})"


def residue_label(res_num, chain_id):
    """A residue in a PyMOL object name: chain and number, e.g. A38"""
    return f"{str(chain_id).strip()}{res_num}"


class PyMOLVisualizer:
    """
    A class for generating PyMOL scripts to visualize molecular structures and graph properties.

    Attributes:
        pdb_file (str): Path to the input PDB file.
        atom_mapping (dict): A dictionary mapping residue indices to their atom information.
        graph (nx.Graph): The graph object containing nodes and edges.
    """

    def __init__(self, pdb_file, atom_mapping, graph):
        """
        Initializes the PyMOLVisualizer with the PDB file, atom mapping, and graph.

        Args:
            pdb_file (str): Path to the input PDB file.
            atom_mapping (dict): A dictionary mapping residue indices to their atom information.
        """
        self.pdb_file = pdb_file
        self.atom_mapping = atom_mapping
        self.graph = graph

    def parse_communities_file(self, communities_file):
        """
        Parses the communities file and returns a dictionary of communities.

        Args:
            communities_file (str): Path to the file containing communities.

        Returns:
            dict: A dictionary where keys are community indices and values are lists of nodes.
        """
        communities = {}
        with open(communities_file, 'r') as f:
            for line in f:
                parts = line.strip().split(':')
                if len(parts) == 2:
                    community_idx = parts[0].split()[1]
                    node_list = parts[1].strip()
                    if community_idx not in communities:
                        communities[community_idx] = []

                    communities[community_idx].append(node_list)

        return communities

    def communities_pml(self, communities_file, output_pml_file, seed=None):
        """
        Generates a PyMOL script to visualize communities.

        Args:
            communities_file (str): Path to the file containing communities.
            output_pml_file (str): Path to the output PyMOL script file.
            seed (int, optional): Seed for the random community colors.
        """
        # Parse the communities file
        communities = self.parse_communities_file(communities_file)

        # Initialize the PDB parser and load the structure
        parser = PDB.PDBParser(QUIET=True)
        structure = parser.get_structure('structure', self.pdb_file)

        # List of standard colors (RGB format) for the top 10 communities
        standard_colors = [
            [1.0, 0.0, 0.0],  # Red
            [0.0, 1.0, 0.0],  # Green
            [0.0, 0.0, 1.0],  # Blue
            [1.0, 1.0, 0.0],  # Yellow
            [0.0, 1.0, 1.0],  # Cyan
            [1.0, 0.0, 1.0],  # Magenta
            [0.5, 0.5, 0.5],  # Gray
            [1.0, 0.5, 0.0],  # Orange
            [0.5, 0.0, 0.5],  # Purple
            [0.5, 0.5, 0.0],  # Olive
        ]

        rng = random.Random(seed)

        def generate_random_color():
            """Generate a random color in RGB format."""
            return [rng.random(), rng.random(), rng.random()]

        # Assign colors to communities
        community_colors = {}
        for i, community in enumerate(communities):
            if i < len(standard_colors):
                community_colors[community] = standard_colors[i]
            else:
                community_colors[community] = generate_random_color()

        with open(output_pml_file, 'w') as f:
            # Write the command to load the structure
            f.write(self._load_command())

            # Define colors for each community
            for community, color in community_colors.items():
                f.write(
                    f"set_color color{community}, [{', '.join(map(str, color))}]\n")
            # Apply colors to residues based on community assignment
            for i, (community, nodes) in enumerate(communities.items()):
                community_residues = []
                color = f"color{community}"
                nodes = [num for num in nodes[0].split(',')]
                for node in nodes:
                    chain_id, res_num = node.split('_')[:2]  # Splitting on '_' and assuming chain_id and res_num are in this format
                    if chain_id:  # If chain_id is not empty
                        f.write(f"color {color}, chain {chain_id} and resi {res_num}\n")
                        community_residues.append(f"chain {chain_id} and resi {res_num}")
                    else:  # If there's no chain_id (for standalone residues?)
                        f.write(f"color {color}, resi {res_num}\n")
                        community_residues.append(f"resi {res_num}")
                        # Show the structure as cartoon
                if community_residues:
                    f.write(f"select community_{i}, {' + '.join(community_residues)}\n")

            f.write("show cartoon\n")
            f.write("bg_color white\n")

        print(f" 🧊  PyMOL script for communities saved to {output_pml_file}")

    def parse_cliques_file(self, cliques_file):
        """
        Parses the cliques file and returns a dictionary of cliques.

        Args:
            cliques_file (str): Path to the file containing cliques.

        Returns:
            dict: A dictionary where keys are clique indices and values are lists of nodes.
        """
        cliques = {}
        with open(cliques_file, 'r') as f:
            for line in f:
                parts = line.strip().split(':')
                if len(parts) != 2:
                    continue  # Skip invalid lines
                clique_idx = int(parts[0].split()[1])  # Extract clique index
                nodes_list = parts[1].split()  # Clean and convert nodes
                cliques[clique_idx] = nodes_list

        return cliques

    def cliques_pml(self, cliques_file, output_pml, seed=None):
        """
        Generates a PyMOL script to visualize cliques.

        Args:
            atom_mapping (str): Path to the PDB atom mapping file.
            cliques_file (str): A file mapping nodes to their clique index.
            edge_betweenness_file (str): Path to the file containing edge betweenness values.
            output_pml (str): Path to the output PyMOL script file.
            seed (int, optional): Seed for the random clique colors.
        """
        # Parse the cliques file
        cliques = self.parse_cliques_file(cliques_file)
        parser = PDB.PDBParser(QUIET=True)
        structure = parser.get_structure('structure', self.pdb_file)

        # Assign a unique color to each clique and generate PyMOL commands
        rng = random.Random(seed)
        with open(output_pml, 'w') as f:
            f.write(self._load_command())
            f.write("show cartoon\n")
            f.write("set cartoon_color, grey90\n")

            for i, (clique, nodes) in enumerate(cliques.items(), start=1):
                color = [rng.random(), rng.random(), rng.random()]
                f.write(
                    f"set_color clique_{i}, [{', '.join(map(str, color))}]\n")
                # Create a selection for this clique
                selection_residues = []
                for node in nodes:
                    chain_id, res_num = node.split('_')[:2]
                    res_num = int(res_num.strip().replace(',', ''))
                    selection_residues.append(f"chain {chain_id} and resi {res_num}")
                    f.write(f"color clique_{i}, chain {chain_id} and resi {res_num}\n")
                    f.write(f"show spheres, chain {chain_id} and resi {res_num} and (name CA or name C5')\n")
                # Combine all residue selections into one command
                if selection_residues:
                    f.write(
                        f"select clique_{i}, {' + '.join(selection_residues)}\n")
            f.write("set dash_gap, 0\n")
            f.write("set dash_color, grey10\n")
            f.write("hide labels\n")
            f.write("set sphere_scale, 0.7\n")
            f.write("bg_color white\n")

        print(f" 🧊  PyMOL script for cliques saved to {output_pml}")

    def graph_pml(self, centrality_file, edge_betweenness_file, output_pml):
        """
        Generates PyMOL scripts to visualize the graph with centrality and edge betweenness.

        Args:
            atom_mapping (str): Path to the PDB atom mapping file.
            centrality_file (str): Path to the file containing centrality values.
            edge_betweenness_file (str): Path to the file containing edge betweenness values.
            output_pml (str): Prefix for the output PyMOL script files.
        """

        # Read centrality and edge betweenness from files
        centrality_df = ReadFiles.read_centrality_from_file(centrality_file)
        betweenness_df = ReadFiles.read_edge_betweenness_from_file(
            edge_betweenness_file)
        output_files = {
            "all": open(f"{output_pml}_all.pml", 'w'),
        }

        # Write initial structure loading and visualization commands
        for file in output_files.values():
            file.write(self._load_command())
            file.write(f"show_as cartoon, {self._structure_name()}\n")
            file.write(f"set cartoon_transparency, 0.6\n")

        # Set sphere size based on centrality
        max_centrality = centrality_df[
            'Betweenness'].max()  # Avoid division by zero
        for _, row in centrality_df.iterrows():
            res_num = row['Node_Res_Num']
            chain_id = row['Chain_ID']
            centrality_value = row['Betweenness']
            norm_centrality = centrality_value / max_centrality
            sphere_scale = 0.3 + 1 * norm_centrality  # Simplified sphere scale calculation
            for file in output_files.values():
                file.write(
                    f"show spheres, chain {chain_id} and resi {res_num} and (name CA or name C5')\n")
                file.write(
                    f"set sphere_scale, {sphere_scale:.2f}, chain {chain_id} and resi {res_num} and (name CA or name C5')\n")

        # Draw edges with thickness based on edge betweenness
        max_betweenness = betweenness_df[
            'Betweenness'].max()  # Avoid division by zero
        for _, row in betweenness_df.iterrows():
            # print(row.keys())
            res1 = int(row['Res1'])
            res2 = int(row['Res2'])
            chain1 = str(row['Chain1'])
            chain2 = str(row['Chain2'])
            betweenness_value = row['Betweenness']

            norm_betweenness = betweenness_value / max_betweenness
            thickness = 0.5 + 10 * norm_betweenness

            output_files["all"].write(
                f"distance edge_{res1}_{res2}, chain {chain1} and resi {res1} and (name CA or name C5'), chain {chain2} and resi {res2} and (name CA or name C5')\n"
            )
            output_files["all"].write(
                f"set dash_width, {thickness:.2f}, edge_{res1}_{res2}\n"
            )

        # Final settings for PyMOL visualization
        for file in output_files.values():
            file.write("hide labels\n")
            file.write("set dash_gap, 0\n")
            file.write("set dash_color, black\n")
            file.write("bg_color white\n")
            file.close()

        print(
            f" 🧊  PyMOL script for graph attributes saved with prefix {output_pml}")

    def highlight_top_nodes_pml(self, pdb_file, atom_mapping, nodes_file,
                                output_pml_file):
        """
        Generates a PyMOL script to highlight residues corresponding to nodes from a file.

        Args:
            pdb_file (str): Path to the PDB file.
            atom_mapping (str): Path to the PDB atom mapping file.
            nodes_file (str): Path to the file containing node indices or names.
            output_pml_file (str): Path to the output PyMOL script file.
        """
        # Parse the PDB file to get the structure
        parser = PDB.PDBParser(QUIET=True)
        structure = parser.get_structure('structure', pdb_file)

        try:
            # Read node information from the file
            residue_info = []
            with open(nodes_file, 'r') as f:
                for line in f:
                    if line.strip().startswith("Node"):
                        # Extract residue number and chain ID
                        node_data = line.split("Node (")[1].split(")")[
                            0].split(",")
                        res_num = int(node_data[0].strip())
                        chain_id = node_data[1].strip()
                        residue_info.append((res_num, chain_id))

            # Generate the PyMOL script
            with open(output_pml_file, 'w') as f:
                f.write(self._load_command(pdb_file))
                f.write("set cartoon_color, grey90\n")

                # Define a color for the spheres
                f.write("set_color highlight_color, [1.0, 0.0, 0.0]\n")
                residue_selections = []
                #selection_string = "sele hotspot_residues, "

                # Highlight residues as spheres
                for res_num, chain_id in residue_info:
                    selection = f"(chain {chain_id} and resi {res_num} and (name CA or name C5'))"
                    residue_selections.append(selection)
                    # Show spheres and color each residue
                    f.write(f"show spheres, {selection}\n")
                    f.write(f"color highlight_color, {selection}\n")

                selection_string = f"sele hotspot_residues, {' or '.join(residue_selections)}\n"
                f.write(selection_string)
                # Set sphere scale and background color
                f.write("set sphere_scale, 0.7\n")
                f.write("bg_color white\n")

            print(
                f" 🧊 PyMOL script to highlight top nodes saved to {output_pml_file}")

        except FileNotFoundError as e:
            print(f"Error: File not found - {e}")

    def write_pml_script_for_residue_paths(self, residue_list,
                                           output_pml_file):
        """
        Generates a PyMOL script to draw lines connecting consecutive residues.

        Args:
            residue_list (list): A list of residue numbers in the order to connect.
            output_pml_file (str): Path to the output PyMOL script file.
        """
        with open(output_pml_file, 'w') as f:
            f.write(self._load_command())
            f.write("set cartoon_color, grey90\n")
            # Define color and background
            f.write("set_color black, [0.0, 0.0, 0.0]\n")
            f.write("bg_color white\n")

            # Draw lines between consecutive residues
            for i in range(len(residue_list) - 1):
                res1 = residue_list[i]
                res2 = residue_list[i + 1]
                # Create selection for residues
                f.write(f"select resi {res1}, resi {res2}\n")
                # Draw distance and hide label
                f.write(
                    f"distance path_{res1}_{res2}, resi {res1}, resi {res2}\n")
                f.write(f"set gap_width, 0, path_{res1}_{res2}\n")
                f.write(f"color black, path_{res1}_{res2}\n")
                f.write(f"hide labels, path_{res1}_{res2}\n")

        print(f" 🧊  PyMOL script for residue paths saved to {output_pml_file}")

    # def read_edge_betweenness_file(edge_betweenness_file):

    def _structure_name(self, pdb_file=None):
        """Name of the PyMOL object the structure is loaded into"""
        name = os.path.splitext(os.path.basename(pdb_file or self.pdb_file))[0]
        return re.sub(r"\W", "_", name)

    def _load_command(self, pdb_file=None):
        """
        PyMOL command loading the structure from the script's own folder.

        The scripts are written next to a copy of the PDB, but PyMOL resolves a
        relative path against its current folder, so a script opened from
        anywhere else (dragged in, File > Open) loaded nothing. While a script
        runs, PyMOL keeps its path in cmd._pymol.__script__; without it this
        falls back to the current folder.
        """
        pdb_file = pdb_file or self.pdb_file
        return ("/import os; cmd.load(os.path.join(os.path.dirname("
                "getattr(cmd._pymol, '__script__', '')), "
                f"'{os.path.basename(pdb_file)}'), "
                f"'{self._structure_name(pdb_file)}')\n")

    def _write_path_groups(self, f, paths, parent=None):
        """
        Writes each path as one PyMOL group, path_1, path_2, ...: its residues
        as spheres in one object and its steps as dashes in another, both in
        the path's own colour.

        Args:
            f: The open PyMOL script.
            paths (list): Paths as lists of (res_num, chain_id, atom_name)
                tuples, atom_name None for CA or C5'.
            parent (str): Group to gather the paths in, if any.
        """
        structure = self._structure_name()
        for i, path in enumerate(paths, start=1):
            name = f"path_{i}"
            color = PATH_COLORS[(i - 1) % len(PATH_COLORS)]
            residues = " or ".join(residue_selection(*node) for node in path)
            # Only from the loaded structure: the objects of earlier paths
            # hold copies of the same atoms
            f.write(f"create {name}_residues, {structure} and ({residues})\n")
            f.write(f"hide everything, {name}_residues\n")
            f.write(f"show spheres, {name}_residues\n")
            f.write(f"color {color}, {name}_residues\n")
            # Distances given the same name all go into the same object
            for node1, node2 in zip(path, path[1:]):
                f.write(f"distance {name}_edges, "
                        f"{structure} and {residue_selection(*node1)}, "
                        f"{structure} and {residue_selection(*node2)}\n")
            f.write(f"set dash_color, {color}, {name}_edges\n")
            f.write(f"group {name}, {name}_residues {name}_edges\n")
            if parent:
                f.write(f"group {parent}, {name}\n")
        if parent:
            f.write(f"group {parent}, action=close\n")

    def write_pml_script_for_top_shortest_paths(self, top_50_file,
                                                edge_betweenness_file,
                                                output_pml_file):
        """
        Generates a PyMOL script showing the top shortest paths as one closed
        group, top_paths, holding one group per path, path_1, path_2, ... in
        the order of the paths file, so each path can be shown on its own:
        each step of the path a line whose thickness follows its edge
        betweenness, and the path's residues as spheres.

        Args:
            top_50_file (str): The top shortest paths, as written by
                NetworkParameters.write_top_50_shortest_paths_with_mapping.
            edge_betweenness_file (str): The edges and their betweenness, as
                written by NetworkParameters.save_edge_betweenness.
            output_pml_file (str): Path to the output PyMOL script file.
        """
        try:
            betweenness_df = ReadFiles.read_edge_betweenness_from_file(
                edge_betweenness_file)
            max_betweenness = betweenness_df['Betweenness'].max()
        except Exception as e:
            print(f"Error reading edge betweenness file: {e}")
            return
        # Betweenness of each edge, by residue number and chain, either way
        # round; matching on numbers alone mixes up chains that repeat them
        betweenness = {}
        for row in betweenness_df.itertuples():
            node1 = (row.Res1, str(row.Chain1).strip())
            node2 = (row.Res2, str(row.Chain2).strip())
            betweenness[(node1, node2)] = row.Betweenness
            betweenness[(node2, node1)] = row.Betweenness

        # Parse paths from the input file
        paths = []
        try:
            with open(top_50_file, 'r') as f:
                for line in f:
                    match = re.search(r'Path = \[(.*?)\]', line)
                    if match:
                        paths.append([int(node) for node in
                                      match.group(1).split('->')])
        except Exception as e:
            print(f"Error reading top shortest paths file: {e}")
            return

        # Each path as its residues and its steps, with each step's radius
        top_paths = []
        for path in paths:
            try:
                residues = [(int(self.atom_mapping[str(node)][2]),
                             str(self.atom_mapping[str(node)][3]).strip())
                            for node in path]
            except KeyError as e:
                print(f"Warning: Node {e} not found in atom mappings.")
                continue
            steps = []
            for end1, end2 in zip(residues, residues[1:]):
                if (end1, end2) not in betweenness:
                    print(f"Warning: No betweenness data for edge "
                          f"({residue_label(*end1)}, {residue_label(*end2)}).")
                    continue
                thickness = (1 + 10 * betweenness[(end1, end2)]
                             / (max_betweenness or 1))
                steps.append((end1[1], str(end1[0]), end2[1], str(end2[0]),
                              round(float(TOP_PATH_RADIUS * thickness), 3)))
            top_paths.append((residues, steps))

        try:
            with open(output_pml_file, 'w') as f:
                structure = self._structure_name()
                f.write(self._load_command())
                residues = list(dict.fromkeys(
                    residue for path, _ in top_paths for residue in path))
                if residues:
                    # The paths' atoms copied once into a small hidden object:
                    # every selection below then searches a few hundred atoms
                    # instead of the whole structure
                    for i in range(0, len(residues), 50):
                        chunk = " or ".join(residue_selection(*residue)
                                            for residue in residues[i:i + 50])
                        previous = "_top_paths_sel or " if i else ""
                        f.write(f"select _top_paths_sel, "
                                f"{previous}({chunk})\n")
                    f.write(f"create _top_paths_atoms, "
                            f"{structure} and _top_paths_sel\n")
                    f.write("delete _top_paths_sel\n")
                    f.write("disable _top_paths_atoms\n")
                    # The steps are drawn as cylinders, one object per path:
                    # a distance object has one width only, and one distance
                    # object per step took minutes to open for long paths
                    f.write(TOP_PATHS_PYTHON)
                for i, (path, steps) in enumerate(top_paths, start=1):
                    name = f"path_{i}"
                    f.write(f"/_compass_path_steps('{name}_edges', "
                            f"{steps!r})\n")
                    selection = " or ".join(residue_selection(*residue)
                                            for residue in path)
                    f.write(f"create {name}_residues, "
                            f"_top_paths_atoms and ({selection})\n")
                    f.write(f"hide everything, {name}_residues\n")
                    f.write(f"show spheres, {name}_residues\n")
                    f.write(f"group {name}, {name}_*\n")
                    f.write(f"group {name}, action=close\n")
                    f.write(f"group top_paths, {name}\n")
                if residues:
                    f.write("delete _top_paths_atoms\n")
                f.write("group top_paths, action=close\n")

                # Finalize script
                f.write("bg_color white\n")
                f.write("set sphere_transparency, 0.3\n")
                f.write("set sphere_scale, 0.5\n")
                # Last, so it stays in view below the commands PyMOL echoes.
                # A disabled group remembers which members were on, so
                # switching top_paths off and one path on shows them all again
                f.write(TOP_PATHS_HELP)

            print(f"🧊 PyMOL script for top shortest paths saved to {output_pml_file}")
        except Exception as e:
            print(f"Error writing PyMOL script to file: {e}")

    def write_pml_script_for_alternative_paths(self, alternative_paths_file,
                                               output_pml_file):
        """
        Generates a PyMOL script showing the paths found between two residues
        as one coloured group each: path_1 the cheapest, path_2 the next.

        Args:
            alternative_paths_file (str): The paths, one per line, as written
                by NetworkParameters.find_alternative_paths.
            output_pml_file (str): Path to the output PyMOL script file.
        """
        # Each line holds a path whose steps are written "number, chain", or
        # "number" when the chain is blank
        paths = []
        try:
            with open(alternative_paths_file, 'r') as f:
                for line in f:
                    if ':' not in line:
                        continue
                    steps = line.split(':', 1)[1].split('->')
                    paths.append(
                        [tuple(part.strip()
                               for part in (step + ',').split(',')[:2])
                         + (None,) for step in steps])
        except Exception as e:
            print(f"Error reading alternative paths file: {e}")
            return

        try:
            with open(output_pml_file, 'w') as f:
                f.write(self._load_command())
                self._write_path_groups(f, paths)
                # Finalize the PyMOL script
                f.write("hide labels\n")
                f.write("set dash_gap, 0\n")
                f.write("bg_color white\n")
                f.write("set sphere_transparency, 0.3\n")
        except Exception as e:
            print(f"Error writing PyMOL script to file: {e}")
