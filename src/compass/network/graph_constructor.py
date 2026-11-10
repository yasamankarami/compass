import json

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from compass.network import read_files as rf


class GraphConstructor:
    """
    A class to analyze molecular structures, build graphs from distance and adjacency matrices, and manage data.

    Attributes:
        distance_file (str): Path to the file containing the distance matrix.
        adjacency_file (str): Path to the file containing the adjacency matrix.
        distance_cutoffs (list): List of distance cutoffs for graph generation.
        reader (ReadFiles): Instance of ReadFiles class for reading matrices.
    """

    def __init__(self, distance_file, adjacency_file, distance_cutoffs):
        """
        Initializes the GraphConstructor with file paths and distance cutoffs.

        Args:
            distance_file (str): Path to the distance matrix file.
            adjacency_file (str): Path to the adjacency matrix file.
            distance_cutoffs (list): List of distance cutoffs for graph generation.
        """
        self.distance_file = distance_file
        self.adjacency_file = adjacency_file
        self.distance_cutoffs = distance_cutoffs
        self.reader = rf.ReadFiles()  # Create an instance of ReadFiles

    def build_graph_from_matrices(self, distance_file, adjacency_file,
                                  distance_cutoff, atom_mapping):
        """
        Builds a graph using distance and adjacency matrices with a specified distance cutoff.

        Args:
            distance_file (str): Path to the file containing the distance matrix.
            adjacency_file (str): Path to the file containing the adjacency matrix.
            distance_cutoff (float): Distance cutoff for edge inclusion.

        Returns:
            nx.Graph: The constructed graph.
        """
        # Use the ReadFiles instance to read the matrices
        min_dist_matrix = self.reader.read_matrix(distance_file)
        adjacency_matrix = self.reader.read_matrix(adjacency_file)

        G = nx.Graph()
        num_nodes = len(min_dist_matrix)
        # Node i is labelled with the i-th representative atom, so a missing
        # or extra one would shift every label after it without any error
        if len(atom_mapping) != num_nodes:
            raise ValueError(
                f"The matrices have {num_nodes} residues but the topology has "
                f"{len(atom_mapping)} representative atoms (CA or C5'), so "
                f"the residue labels would not match the nodes")

        for i in range(num_nodes):
            G.add_node(i)

        # Add edges based on the distance and adjacency matrices. The weight is
        # the coupling (high = strong); networkx path algorithms minimise the
        # attribute they are given, so paths and centralities use the cost
        # -log(coupling) instead: the shortest path then maximises the product
        # of couplings. The floor avoids zero-cost edges for couplings of 1.
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                coupling = adjacency_matrix[i, j]
                if min_dist_matrix[i, j] < int(distance_cutoff) and \
                        coupling > 0:
                    G.add_edge(i, j, weight=coupling,
                               cost=max(-np.log(coupling), 1e-6))
        return G

    def save_graph_and_mapping(self, G, atom_mapping, output_file):
        """
        Saves the graph and atom mapping to a JSON file.

        Args:
            G (nx.Graph): The graph to save.
            atom_mapping (dict): The atom mapping to save.
            output_file (str): Path to the output JSON file.
        """
        # Keep the edges under "links" whatever the networkx version: 3.6 made
        # "edges" the default, and before 3.4 there is no argument to choose
        try:
            graph = nx.readwrite.json_graph.node_link_data(G, edges="links")
        except TypeError:
            graph = nx.readwrite.json_graph.node_link_data(G)
        data = {
            'graph': graph,
            'atom_mapping': atom_mapping
        }
        with open(output_file, 'w') as f:
            json.dump(data, f)
        print(f" 📥  Graph and atom mapping saved to {output_file}")

    def plot_and_save_histogram(self, G, output_file_prefix):
        """
        Plots and saves a histogram of the graph's edge weights.

        Args:
            G (nx.Graph): The graph whose edge weights are to be plotted.
            output_file_prefix (str): Prefix for the output histogram file.
        """
        #weights = [data['weight'] for u, v, data in G.edges(data=True)]
        weights = []
        for u, v, data in G.edges(data=True):
            try:
                weights.append(data['weight'])
            except KeyError:
                weights.append(0)

        plt.figure(figsize=(10, 6))
        plt.hist(weights, bins=10, edgecolor='black', alpha=0.7)
        plt.title('Histogram of Edge Weights')
        plt.xlabel('Weight')
        plt.ylabel('Frequency')

        histogram_file = f"{output_file_prefix}_histogram.png"
        plt.savefig(histogram_file)
        plt.close()
        print(f" 📈  Histogram of edge weights saved to {histogram_file}")

    def ensure_graph_connectivity(self, G):
        """
        Ensure the graph is connected by checking and connecting components.

        Args:
            G (nx.Graph): The graph to ensure connectivity.

        Returns:
            nx.Graph: The connected graph.
        """
        if not nx.is_connected(G):
            # print("Graph is not connected. Attempting to connect components.")
            components = list(nx.connected_components(G))
            largest_component = max(components, key=len)
            subgraphs = [G.subgraph(component) for component in components]

            # Connect all components to the largest component
            for component in components:
                if component != largest_component:
                    G.add_edges_from(
                        [(list(largest_component)[0], list(component)[0])]
                    )
        return G
