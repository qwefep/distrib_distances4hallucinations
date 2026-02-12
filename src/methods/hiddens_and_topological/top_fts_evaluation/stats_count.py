"""Module provides functions to calculate various topological invariants for
graphs using NetworkX. The invariants include the number of simple
cycles, Betti numbers, average vertex degree, and the number of connected components.
"""  # noqa: D205

import networkx as nx
import numpy as np


def count_simple_cycles(g: nx.Graph, cap: int = 500) -> int:
    """Count simple cycles."""
    cycle_generator = nx.simple_cycles(g)
    cycle_count = 0
    for _ in cycle_generator:
        cycle_count += 1
        if cycle_count >= cap:
            break

    return cycle_count


def b0_b1(g: nx.Graph) -> tuple[int, int]:
    """Calculate first two Betti numbers for graph.

    Args:
    ----
        g: graph

    Returns:
    -------
        (b0, b1): first two Betti numbers

    """
    cc = nx.number_connected_components(g)
    e = g.number_of_edges()
    v = g.number_of_nodes()
    b0 = cc
    b1 = e - v + cc

    return b0, b1


def avg_vertex_degree(g: nx.Graph) -> float:
    """Calculate average vertex degree."""
    return 2 * g.number_of_edges() / g.number_of_nodes()


def count_top_stats(
    g: nx.Graph, stats_to_count: str = "secvb0b1", stats_cap: int = 500
) -> np.ndarray[float]:
    """Calculate topological invariants of a given graph.

    Args:
    ----
        g: undirected graph
        stats_to_count: string with topological stats to calculate. c - number of connectivity components,
        e - number of edges, v - average vertex degree, s - number of simple cycles,
        b0b1 - first two Betti numbers
        stats_cap : feature = max(feature, stats_cap)

    Returns:
    -------
        stats_tuple_lists_array: Layers amount x Heads amount x Features amount x Batch Size x Thresholds amount

    """
    # logger.info(f'Type: {type(g)}')
    feat_list = []
    # logger.info('calculating connected components')
    if "c" in stats_to_count:
        feat_list.append(nx.number_connected_components(g))
    # logger.info('calculating simplе cycles')
    if "s" in stats_to_count:
        feat_list.append(count_simple_cycles(g))
    # logger.info('calculating number of edges')
    if "e" in stats_to_count:
        feat_list.append(g.number_of_edges())
    # logger.info('calculating avg vertex degree')
    if "v" in stats_to_count:
        feat_list.append(avg_vertex_degree(g))
    # logger.info('calculating betti numbers')
    if "b0b1" in stats_to_count:
        b0, b1 = b0_b1(g)
        feat_list.append(b0)
        feat_list.append(b1)

    features = np.asarray(feat_list, dtype=np.float32)
    return features
