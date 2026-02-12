"""Module provides functions for correct type casting from attention matrix to graph."""

import warnings

import networkx as nx
import numpy as np

from .nested_structures_utils import apply_to_nested

warnings.filterwarnings(
    "ignore", category=FutureWarning, module="cugraph.structure.symmetrize"
)


def crop_and_normalize(
    matrix: np.ndarray[float, float],
    n_tokens: list[float] = None,
    normalize: bool = False,
) -> np.ndarray[float, float]:
    """Return submatrix of first n_tokens."""
    if n_tokens:
        matrix = matrix[:n_tokens, :n_tokens]
    if normalize:
        matrix /= matrix.sum(axis=1, keepdims=True)
    return matrix


def cast_to_adjascency(
    matrix: np.ndarray[float, float],
) -> np.ndarray[float, float]:
    """Matrix symmetrization and nullification of the diagonal elements.

    Args:
    ----
        matrix: n_tokens x n_tokens

    Returns:
    -------
        matrix: adjascency matrix

    """
    matrix = (matrix + matrix.T) / 2
    np.fill_diagonal(matrix, 0)

    return matrix


def apply_thresholds(
    adj_matrix: np.ndarray, thresholds: list[float]
) -> list[np.ndarray]:
    """Apply multiple thresholds from list to adjascency matrix."""
    return [np.where(adj_matrix >= threshold, 1, 0) for threshold in thresholds]


def cast_to_graph(graph_matrix: np.ndarray[int, int]) -> nx.Graph:
    """Cast matrix representations of undirected graph to nx.Graph."""
    return nx.from_numpy_array(graph_matrix)


def compute_thresholds(
    adjascency_matrix: np.ndarray[float, float], num_thresholds: int
) -> list[float]:
    """Compute thresholds for matrix via evaluating the quantiles."""
    flattened_matrix = adjascency_matrix.flatten()

    quantile_values = np.linspace(0, 1, num_thresholds + 1)

    thresholds = np.quantile(flattened_matrix, quantile_values)

    return thresholds.tolist()


def process_matrix(
    attention_matrix: np.ndarray[float, float], thresholds: list[float] | int = 4
) -> list[nx.Graph]:
    """Process attention matrix to undirected graph.

    Args:
    ----
        attention_matrix: unprocessed attention_matrix
        thresholds: if int is passed than this amount of thresholds will be computed
        if list of floats is passed than they will by used for thresholding

    """
    normalized_attention_matrix = crop_and_normalize(attention_matrix)
    adj_matrix = cast_to_adjascency(normalized_attention_matrix)

    if isinstance(thresholds, int):
        thresholds = compute_thresholds(adj_matrix, thresholds)

    graph_matrices = apply_thresholds(adj_matrix, thresholds)
    graphs = apply_to_nested(cast_to_graph, graph_matrices)

    return graphs
