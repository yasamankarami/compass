import itertools
import time

import networkx as nx

# Percentage of the edges reported as the top pathways, and of the residues
# reported as allosteric hotspots, as in the paper
TOP_EDGES_PERCENT = 10
HOTSPOTS_PERCENT = 5


class NetworkParameters:
    """
    A class to compute and analyze network parameters, focusing on shortest paths
    and their visualization through path mapping.

    This implementation uses an efficient sequential algorithm to compute shortest
    paths between nodes in the network, with special handling for atom/residue mapping
    in molecular networks.

    Attributes:
        G (nx.Graph): The network graph object.
        atom_mapping (dict): Maps node indices to atom information (residue name,
                           atom name, residue number, chain).
    """

    def __init__(self, G, atom_mapping=None):
        """
        Initialize the NetworkParameters class.

        Args:
            G (nx.Graph): Network graph with weighted edges.
            atom_mapping (dict, optional): Dictionary mapping node indices to atom information.
                Expected format: {node_id: (residue_name, atom_name, residue_number, chain)}
        """
        self.G = G
        self.atom_mapping = atom_mapping if atom_mapping else {}

    def compute_shortest_paths(self, all_paths_file):
        """
        Compute the shortest path between every pair of nodes and save them.

        Args:
            all_paths_file (str): Path to save all computed shortest paths

        Returns:
            dict: Dictionary of path lengths between node pairs
        """
        nodes = sorted(
            list(self.G.nodes()))  # Sort nodes for consistent results
        shortest_paths, path_lengths = self._compute_all_shortest_paths(nodes)
        self._save_paths(all_paths_file, shortest_paths)
        return path_lengths

    def _compute_all_shortest_paths(self, nodes):
        """
        Compute shortest paths between all node pairs efficiently.

        Uses single_source_dijkstra to compute paths from each source node
        to all possible targets in one pass, improving performance.

        Args:
            nodes (list): Sorted list of node indices

        Returns:
            tuple: (shortest_paths, path_lengths) dictionaries
        """
        start_time = time.time()
        shortest_paths = {}
        path_lengths = {}

        for source in nodes:
            try:
                # Compute all shortest paths from source in one call
                distances, paths = nx.single_source_dijkstra(self.G, source,
                                                             weight='cost')
                # This avoids redundant path storage
                for target in (n for n in nodes if n > source):
                    if target in paths:
                        shortest_paths[(source, target)] = paths[target]
                        path_lengths[(source, target)] = distances[target]
            except nx.NetworkXNoPath:
                continue

        end_time = time.time()
        print(
            f" 📐  Shortest paths computation completed in {end_time - start_time:.2f} seconds")
        return shortest_paths, path_lengths

    def _save_paths(self, all_paths_file, shortest_paths):
        """
        Save every shortest path, by node and by residue.

        Args:
            all_paths_file (str): File to save the paths to
            shortest_paths (dict): Dictionary of shortest paths
        """
        # Write all collected paths
        with open(all_paths_file, 'w') as file:
            for (source, target), path in shortest_paths.items():
                if not path:
                    continue  # Skip if there is no valid path

                # Write the source and target information
                path_str = " -> ".join(map(str, path))
                file.write(f"{source} -> {target}: Path = [{path_str}]\n")

                # Write residue and chain information along the path
                formatted_path = []
                file.write(f"Mapped_path: ")
                for node in path:
                    res_name, atom_name, res_num, chain_id = self.atom_mapping.get(
                        str(node), ("Unknown", "Unknown", "Unknown", "Unknown")
                    )
                    formatted_path.append(f"{res_num}_{chain_id}")

                # Join and write the formatted path
                file.write(" -> ".join(formatted_path) + "\n\n")

    def _node_of(self, residue):
        """Graph node of a residue written as `number:chain` or `number:`"""
        number, chain = residue.split(":")
        nodes = [int(node) for node, values in self.atom_mapping.items()
                 if values[-2] == int(number)
                 and str(values[-1]).strip() == chain.strip()]
        if len(nodes) != 1:
            raise ValueError(
                f"Residue {residue}: {len(nodes)} residues in the topology "
                f"have this number and chain, expected one")
        return nodes[0]

    def find_alternative_paths(self, source_residue, target_residue,
                               alt_paths_file, k=2):
        """
        Finds the k lowest-cost paths using Yen's algorithm.

        Args:
            source_residue (str): The source residue, as `number:chain`.
            target_residue (str): The target residue, as `number:chain`.
            alt_paths_file (str): File to store alternative paths.
            k (int): Number of paths to find, the shortest one included.

        Returns:
            list: The paths, cheapest first.
        """
        node1 = self._node_of(source_residue)
        node2 = self._node_of(target_residue)

        # Yen's algorithm as networkx implements it: simple paths in order of
        # increasing total cost
        try:
            paths = list(itertools.islice(
                nx.shortest_simple_paths(self.G, node1, node2, weight='cost'),
                k))
        except nx.NetworkXNoPath:
            paths = []

        # Write paths to the specified file
        with open(alt_paths_file, 'w') as f:
            # Write the shortest path
            f.write("Shortest Path:")
            new_path = []  # Initialize a list to hold the shortest path
            for node in paths[0]:
                # Map the node to its corresponding residue and chain information
                res_name0, atom_name0, res_num0, chain_id0 = self.atom_mapping.get(
                    str(node), ("Unknown", "Unknown", "Unknown", "Unknown"))
                # Format the node with residue number and chain ID
                node_new = (res_num0, chain_id0)
                new_path.append(
                    node_new)  # Append the formatted node to the new path

            # Write the shortest path to the file
            f.write(" -> ".join(
                [f"{res_num}{f', {chain_id}' if chain_id else ''}" for
                 res_num, chain_id in new_path]) + "\n")

            # Write alternative paths
            for i, path in enumerate(paths[1:k + 1], start=1):
                alt_path = []
                for node in path:
                    res_name, atom_name, res_num, chain_id = self.atom_mapping.get(
                        str(node),
                        ("Unknown", "Unknown", "Unknown", "Unknown"))
                    alt_path.append((res_num,
                                     chain_id))  # Append the formatted node to the alternative path

                # Write the alternative path to the file
                f.write(f"Alternative Path {i}: ")
                f.write(" -> ".join(
                    [f"{res_num}{f', {chain_id}' if chain_id else ''}" for
                     res_num, chain_id in alt_path]) + "\n")

        return paths

    def calculate_centralities(self):
        """
        Calculates various centrality measures for the graph.

        Returns:
            tuple: A tuple containing dictionaries for betweenness, closeness, and degree centralities.
        """
        start_time = time.time()
        betweenness = nx.betweenness_centrality(self.G, weight='cost')
        closeness = nx.closeness_centrality(self.G, distance='cost')
        degree = dict(self.G.degree())
        end_time = time.time()
        return betweenness, closeness, degree

    def save_centrality_measures(self, centralities, output_file):
        """
        Saves centrality measures to a file.

        Args:
            centralities (tuple): A tuple containing dictionaries for betweenness, closeness, and degree centralities.
            output_file (str): Path to the file where centrality measures will be saved.
        """
        start_time = time.time()
        betweenness, closeness, degree = centralities
        with open(output_file, 'w') as f:
            f.write("Node Res_num Chain_ID\tBetweenness\tCloseness\tDegree\n")
            for node in betweenness.keys():
                res_name0, atom_name0, res_num0, chain_id0 = self.atom_mapping.get(
                    str(node), ("Unknown", "Unknown", "Unknown", "Unknown"))
                f.write(
                    f"Node ({res_num0},{chain_id0})\t{betweenness[node]:.4f}\t{closeness[node]:.4f}\t{degree[node]}\n")
        end_time = time.time()

    def calculate_edge_betweenness(self):
        """
        Calculates edge betweenness centrality for the graph.

        Returns:
            dict: A dictionary mapping edges to their betweenness centrality value.
        """
        start_time = time.time()
        edge_betweenness = nx.edge_betweenness_centrality(self.G,
                                                          weight='cost')
        end_time = time.time()
        return edge_betweenness

    def _edge_label(self, edge):
        """An edge as `(res_num,chain)-(res_num,chain)`"""
        labels = []
        for node in edge:
            _, _, res_num, chain_id = self.atom_mapping.get(
                str(node), ("Unknown", "Unknown", "Unknown", "Unknown"))
            labels.append(f"({res_num},{chain_id})")
        return "-".join(labels)

    def save_edge_betweenness(self, edge_betweenness, output_file):
        """
        Saves edge betweenness centrality measures to a file.

        Args:
            edge_betweenness (dict): A dictionary mapping edges to their betweenness centrality value.
            output_file (str): Path to the file where edge betweenness centralities will be saved.
        """
        with open(output_file, 'w') as f:
            f.write("Edge\tBetweenness\n")
            for edge, centrality in edge_betweenness.items():
                if self.G.has_edge(
                        *edge):  # Ensure that only edges in the graph are saved
                    f.write(f"{self._edge_label(edge)}\t{centrality:.4f}\n")

    def save_top_edges(self, edge_betweenness, output_file):
        """
        Saves the top pathways: the TOP_EDGES_PERCENT% of edges with the
        highest edge betweenness, i.e. the share of all shortest paths
        (cost -log(coupling)) that cross each edge, busiest first.

        Args:
            edge_betweenness (dict): A dictionary mapping edges to their betweenness centrality value.
            output_file (str): Path to the file where the top edges will be saved.
        """
        edges = [(edge, value) for edge, value in edge_betweenness.items()
                 if self.G.has_edge(*edge)]
        top_n = max(1, len(edges) * TOP_EDGES_PERCENT // 100)
        # Busiest first; ties in node order, so the selection is reproducible
        edges.sort(key=lambda item: (-item[1], sorted(item[0])))
        with open(output_file, 'w') as f:
            # Same layout as the edge betweenness file, so it reads the same way
            f.write("Edge\tBetweenness\n")
            for edge, value in edges[:top_n]:
                f.write(f"{self._edge_label(edge)}\t{value:.4f}\n")
        print(f" 📥  Top {TOP_EDGES_PERCENT}% edges by edge betweenness "
              f"({top_n} of {len(edges)}) saved to {output_file}")

    def identify_top_5_percent_nodes(self, centralities, output_file):
        """
        Identifies the allosteric hotspots: the HOTSPOTS_PERCENT% of nodes
        with the highest betweenness centrality (the share of all shortest
        paths that pass through each node), busiest first.

        Args:
            centralities (tuple): A tuple containing dictionaries for betweenness, closeness, and degree centralities.
            output_file (str): Path to the file where top nodes will be saved.
        """
        betweenness = centralities[0]
        top_n = max(1, len(betweenness) * HOTSPOTS_PERCENT // 100)
        # Busiest first; ties in node order, so the selection is reproducible
        top_nodes = sorted(betweenness, key=lambda node: (-betweenness[node],
                                                          node))[:top_n]

        with open(output_file, 'w') as f:
            f.write(f"Top {HOTSPOTS_PERCENT}% Nodes by betweenness "
                    f"(Allosteric Hotspots):\n")
            for node in top_nodes:
                res_name0, atom_name0, res_num0, chain_id0 = self.atom_mapping.get(
                    str(node), ("Unknown", "Unknown", "Unknown", "Unknown"))
                f.write(f"Node ({res_num0}, {chain_id0})\n")

        print(
            f" 📥  Top {HOTSPOTS_PERCENT}% nodes by betweenness ({top_n}) "
            f"saved as allosteric hotspots to {output_file} ")
