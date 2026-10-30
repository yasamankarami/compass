import heapq
import time

import networkx as nx

# The top-path ranking follows the paper (strongest paths first), but the
# selection criterion is pending a method decision: with the current adjacency,
# the strongest paths are often single edges between neighbouring residues
TOP_PATHS_NOTE = ("NOTE: paths are ranked strongest first (lowest cost "
                  "-log(coupling)); the ranking criterion is pending a method "
                  "decision, and with the current adjacency the strongest "
                  "paths are often single edges between neighbouring residues")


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

    def compute_shortest_paths(self, all_paths_file, top_file):
        """
        Compute shortest paths between nodes until reaching 20% of total residues.

        The method uses an optimized sequential approach that:
        1. Computes shortest paths between all node pairs
        2. Sorts paths by length
        3. Collects paths until reaching the residue threshold
        4. Saves results to specified files

        Args:
            all_paths_file (str): Path to save all computed shortest paths
            top_file (str): Path to save detailed top paths with residue mapping

        Returns:
            dict: Dictionary of path lengths between node pairs
        """
        # print("Starting shortest path computations...")
        nodes = sorted(
            list(self.G.nodes()))  # Sort nodes for consistent results

        # Compute all shortest paths
        shortest_paths, path_lengths = self._compute_all_shortest_paths(nodes)

        # Process paths and apply residue threshold
        collected_paths = self._collect_paths_until_threshold(
            nodes, shortest_paths, path_lengths
        )
        # Save results to files
        self._save_paths(all_paths_file, top_file, collected_paths,
                         shortest_paths)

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

    def _collect_paths_until_threshold(self, nodes, shortest_paths,
                                       path_lengths):
        """
        Collect paths until reaching the residue threshold (20% of total residues).

        Args:
            nodes (list): List of all nodes
            shortest_paths (dict): Dictionary of shortest paths
            path_lengths (dict): Dictionary of path lengths

        Returns:
            list: Collected paths that meet the threshold criterion
        """
        total_residues = len(nodes)
        residue_threshold = 0.2 * total_residues

        # Create and sort path list by cost (ascending: strongest paths first)
        path_list = [
            (source, target, length)
            for (source, target), length in path_lengths.items()
        ]
        path_list.sort(key=lambda x: x[2])

        # Collect paths until reaching threshold
        collected_paths = []
        unique_residues = set()

        for source, target, length in path_list:
            path = shortest_paths.get((source, target))
            if path is None:
                continue

            collected_paths.append((source, target, length))
            unique_residues.update(path)

            if len(unique_residues) >= residue_threshold:
                break

        return collected_paths

    def _save_paths(self, all_paths_file, top_file, collected_paths,
                    shortest_paths):
        """
        Save computed paths to output files.

        Args:
            all_paths_file (str): File to save all collected paths
            top_file (str): File to save detailed top paths with residue mapping
            collected_paths (list): List of collected path information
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

        # Write detailed top paths with residue mapping
        self.write_top_50_shortest_paths_with_mapping(collected_paths,
                                                      shortest_paths, top_file)

    def write_top_50_shortest_paths_with_mapping(self, top_paths,
                                                 shortest_paths, top_file):
        """
        Write detailed path information including residue mapping.

        Args:
            top_paths (list): List of (source, target, length) tuples
            shortest_paths (dict): Dictionary of shortest paths
            top_file (str): Output file path
        """
        with open(top_file, 'w') as file:
            file.write("Top 50 Shortest Paths:\n")
            file.write(f"{TOP_PATHS_NOTE}\n")
            unique_top_paths = set()

            for source, target, length in top_paths:
                # Normalize path order to avoid duplicates
                if source > target:
                    source, target = target, source

                if (source, target) not in unique_top_paths:
                    try:
                        path = shortest_paths.get((source, target))
                        if not path:
                            continue

                        # Write path with node indices
                        path_str = " -> ".join(map(str, path))
                        file.write(
                            f"{source} -> {target}: Length = {length:.2f}, Path = [{path_str}]\n")
                        # Write path with residue mapping
                        mapped_path = []
                        for node in path:
                            atom_info = self.atom_mapping.get(str(node), (
                            'Unknown', 'Unknown', -1, 'Unknown'))
                            mapped_path.append(
                                f"Residue {atom_info[2]} {atom_info[1]} {atom_info[3]}")

                        mapped_path_str = " -> ".join(mapped_path)
                        file.write(f"Path_mapped = [{mapped_path_str}]\n\n")
                        unique_top_paths.add((source, target))

                    except Exception as e:
                        print(
                            f"Error processing path {source} -> {target}: {str(e)}")

        print(
            f" 📥  Top 50 shortest paths with node and residue mapping written to {top_file}")
        print(f" ⚠️  {TOP_PATHS_NOTE}")

    def find_alternative_paths(self, source_residue, target_residue,
                               alt_paths_file, k=2):
        """
        Finds the top k alternative paths using Yen's algorithm.

        Args:
            source_residue (str): The residue identifier for the source node.
            target_residue (str): The residue identifier for the target node.
            alt_paths_file (str): File to store alternative paths.
            k (int): Number of alternative paths to find.

        Returns:
            list: A list of alternative paths.
        """
        source_res_num, source_chain_id = source_residue.split(":")
        target_res_num, target_chain_id = target_residue.split(":")

        node1 = None
        node2 = None
        for key, values in self.atom_mapping.items():
            # print (key, values)
            if values[-2] == int(source_res_num) and values[
                -1] == source_chain_id:
                node1 = key
            if values[-2] == int(target_res_num) and values[
                -1] == target_chain_id:
                node2 = key
            if node1 is not None and node2 is not None:
                break
        node1, node2 = int(source_res_num), int(target_res_num)

        def find_yen_k_paths():
            """Implementation of Yen's k shortest paths algorithm."""
            A = []  # List of found paths
            B = []  # Candidate paths heap

            # Find the initial shortest path
            try:
                path = nx.shortest_path(self.G, node1, node2, weight='cost')
                A.append(path)
            except nx.NetworkXNoPath:
                return []

            # Find k-1 more paths
            for _ in range(1, k):
                prev_path = A[-1]

                # Examine each node in the previous path
                for i in range(len(prev_path) - 1):
                    spur_node = prev_path[i]
                    root_path = prev_path[:i + 1]

                    # Store removed edges to restore later
                    removed_edges = []

                    # Remove edges that were part of previous paths
                    for path in A:
                        if len(path) > i and path[:i + 1] == root_path:
                            u, v = path[i], path[i + 1]
                            if self.G.has_edge(u, v):
                                removed_edges.append(
                                    (u, v, self.G[u][v].copy()))
                                self.G.remove_edge(u, v)

                    try:
                        # Find new path from spur node to target
                        spur_path = nx.shortest_path(self.G, spur_node, node2,
                                                     weight='cost')
                        total_path = root_path[:-1] + spur_path
                        if total_path not in B:
                            heapq.heappush(B, total_path)
                    except nx.NetworkXNoPath:
                        pass

                    # Restore removed edges
                    for u, v, data in removed_edges:
                        self.G.add_edge(u, v, **data)

                if not B:
                    break

                # Add the best candidate to solution
                new_path = heapq.heappop(B)
                A.append(new_path)

            return A

        # Find paths using Yen's algorithm
        paths = find_yen_k_paths()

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

        return paths[:k + 1]  # Return the shortest path and top k alternatives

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

    def save_edge_betweenness(self, edge_betweenness, output_file):
        """
        Saves edge betweenness centrality measures to a file.

        Args:
            edge_betweenness (dict): A dictionary mapping edges to their betweenness centrality value.
            output_file (str): Path to the file where edge betweenness centralities will be saved.
        """
        start_time = time.time()
        with open(output_file, 'w') as f:
            f.write("Edge\tBetweenness\n")
            for edge, centrality in edge_betweenness.items():
                if self.G.has_edge(
                        *edge):  # Ensure that only edges in the graph are saved
                    res_name0, atom_name0, res_num0, chain_id0 = self.atom_mapping.get(
                        str(edge[0]),
                        ("Unknown", "Unknown", "Unknown", "Unknown"))
                    res_name1, atom_name1, res_num1, chain_id1 = self.atom_mapping.get(
                        str(edge[1]),
                        ("Unknown", "Unknown", "Unknown", "Unknown"))
                    edge_str = f"({res_num0},{chain_id0})-({res_num1},{chain_id1})"
                    f.write(f"{edge_str}\t{centrality:.4f}\n")
        end_time = time.time()

    def identify_top_10_percent_nodes(self, centralities, output_file):
        """
        Identifies the top 5% nodes based on centrality measures and saves them as allosteric hotspots.

        Args:
            centralities (tuple): A tuple containing dictionaries for betweenness, closeness, and degree centralities.
            output_file (str): Path to the file where top nodes will be saved.
        """
        betweenness, closeness, degree = centralities
        num_nodes = len(betweenness)
        top_n = max(1, num_nodes // 20)
        # Sorting nodes based on centrality measures
        sorted_betweenness = sorted(betweenness.items(), key=lambda x: x[1],
                                    reverse=True)[:top_n]
        sorted_closeness = sorted(closeness.items(), key=lambda x: x[1],
                                  reverse=True)[:top_n]
        sorted_degree = sorted(degree.items(), key=lambda x: x[1],
                               reverse=True)[:top_n]
        # Merging all top nodes
        top_nodes = set([node for node, _ in sorted_betweenness] +
                        [node for node, _ in sorted_closeness] +
                        [node for node, _ in sorted_degree])

        with open(output_file, 'w') as f:
            f.write("Top 5% Nodes (Allosteric Hotspots):\n")
            for node in top_nodes:
                res_name0, atom_name0, res_num0, chain_id0 = self.atom_mapping.get(
                    str(node), ("Unknown", "Unknown", "Unknown", "Unknown"))
                f.write(f"Node ({res_num0}, {chain_id0})\n")

        print(
            f" 📥  Top 5% nodes identified and saved as allosteric hotspots to {output_file} ")
