import argparse
import pathlib
import pickle
from typing import Optional, Sequence
import networkx as nx
import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, List, Union


import argparse
import pathlib
import pickle
from typing import Optional, Sequence

import numpy as np

from graph_utils import read_sndlib_topology, read_txt_file

from optical_rl_gym.utils import (
    Span,
    Link,
    Path,
    Modulation,
    get_best_modulation_format,
    get_k_shortest_paths,
    get_path_weight,
)


# Constants
max_span_length = 80  # km
default_attenuation = 0.2  # dB/km
default_noise_figure = 4.5  # dB

# Target SNR values for SD-FEC
target_SNR_dB_vec = (3.71925646843142, 6.72955642507124, 10.8453935345953, 
                     13.2406469649752, 16.1608982942870, 19.0134649345090)








def read_txt_to_digraph(file_path: str) -> nx.DiGraph:
    """
    Read topology file and create a directed graph directly.
    """
    topology = nx.DiGraph()
    
    with open(file_path, 'r') as f:
        # Read number of nodes and links
        num_nodes = int(f.readline().strip())
        num_links = int(f.readline().strip())
        
        # Add nodes
        topology.add_nodes_from(range(1, num_nodes + 1))
        
        # Initialize edge index
        edge_index = 0
        
        # Read each link
        for _ in range(num_links):
            source, dest, length = map(int, f.readline().strip().split())
            length = float(length)
            
            # Add forward edge
            topology.add_edge(source, dest, 
                            index=edge_index,
                            length=length)
            edge_index += 1
            
            # Add reverse edge
            topology.add_edge(dest, source, 
                            index=edge_index,
                            length=length)
            edge_index += 1
    
    return topology

def get_k_shortest_paths(topology: nx.DiGraph, source: int, target: int, k: int, weight: str = 'length') -> List:
    """Get k-shortest paths using networkx"""
    return list(nx.shortest_simple_paths(topology, source, target, weight=weight))[:k]

def get_path_weight(topology: nx.DiGraph, path: List, weight: str = 'length') -> float:
    """Calculate total path weight"""
    return sum(topology[path[i]][path[i+1]][weight] for i in range(len(path)-1))

def get_topology(file_name: str, topology_name: str, modulations: Sequence[Modulation], k_paths: int = 5) -> nx.DiGraph:
    """
    Create topology with k-shortest paths and physical parameters.
    """
    k_shortest_paths = {}
    max_length = 0
    min_length = 1e12

    # Create DiGraph directly
    topology = read_txt_to_digraph("examples/topologies/" + file_name)

    # Add spans and links
    for node1, node2 in topology.edges():
        length = topology[node1][node2]["length"]
        #num_spans = int(length // max_span_length) + 1
        num_spans = int(length // 80) + (1 if length % 80 != 0 else 0)
        # Create spans
        spans = []
        remaining_length = length

        # Add full 80-length spans
        for i in range(num_spans - 1):
            spans.append(Span(length=80))
            remaining_length -= 80

        # Add the last span with remaining length
        if remaining_length > 0:
            spans.append(Span(length=remaining_length))

        print(spans)

        link = Link(
            id=topology[node1][node2]["index"],
            length=length,
            node1=node1,
            node2=node2,
            spans=tuple(spans)
        )
        print(link)
        topology[node1][node2]["link"] = link

    # Calculate k-shortest paths
    idp = 0
    for idn1, n1 in enumerate(topology.nodes()):
        for idn2, n2 in enumerate(topology.nodes()):
            if idn1 < idn2:
                paths = get_k_shortest_paths(topology, n1, n2, k_paths)
                lengths = [get_path_weight(topology, path) for path in paths]
                objs = []

                for path, length in zip(paths, lengths):
                    links = []
                    node_links = []
                    for i in range(len(path) - 1):
                        link = topology[path[i]][path[i+1]]["link"]
                        link_index = topology[path[i]][path[i+1]]["index"]
                        links.append(link)
                        node_links.append(link_index)
                    
                    obj = Path(
                        path_id=idp,
                        hops=len(path) - 1,
                        length=length,
                        node_list=tuple(path),
                        links=tuple(links),
                        node_links=node_links
                    )
                    objs.append(obj)
                    print(f"\t{obj}")
                    
                    idp += 1
                    max_length = max(max_length, length)
                    min_length = min(min_length, length)
                    
                k_shortest_paths[n1, n2] = objs
                k_shortest_paths[n2, n1] = objs

    # Add graph attributes
    topology.graph["name"] = topology_name
    topology.graph["ksp"] = k_shortest_paths
    topology.graph["modulations"] = modulations
    topology.graph["k_paths"] = k_paths
    topology.graph["node_indices"] = []
    
    # Add node indices
    for idx, node in enumerate(topology.nodes()):
        topology.graph["node_indices"].append(node)
        topology.nodes[node]["index"] = idx

    

    print(f"Max length: {max_length}")
    print(f"Min length: {min_length}")
    return topology

if __name__ == "__main__":

     # default values
    k_paths = 3
    topology_file = "test_topo.txt"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-k",
        "--k_paths",
        type=int,
        default=5,
        help="Number of k-shortest-paths to consider"
    )
    parser.add_argument(
        "-t",
        "--topology",
        default="test_topo.txt",
        help="Network topology file"
    )

    args = parser.parse_args()
    topology_path = pathlib.Path(args.topology)

    # Create topology
    topology = get_topology(
        args.topology, 
        topology_path.stem.upper(), 
        args.k_paths
    )

    # Save topology
    file_name = f"{topology_path.stem}_{args.k_paths}-paths_new.h5"
    output_path = topology_path.parent.resolve().joinpath("examples/topologies").joinpath(file_name)
    
    with open(output_path, "wb") as f:
        pickle.dump(topology, f)

    print(f"Topology saved to {output_path}")