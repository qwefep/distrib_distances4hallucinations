"""Functions for evaluation of topological features."""

import multiprocessing as mp
from functools import partial
from typing import Optional

import numpy as np
import torch
from loguru import logger
from tqdm import tqdm

from ...caching_utils import cache_result
from .nested_structures_utils import apply_to_nested
from .stats_count import count_top_stats
from .barcodes_count import BarcodeDict, compute_barcodes, generate_feature_function
from .cast_to_graphs import cast_to_adjascency, process_matrix

# TODO: pass arguments of computed features in count top_stats.


def process_and_extract(attention_matrix: np.ndarray[float, float]) -> np.ndarray:
    """Return topological features for attention matrix."""
    topological_features: list[np.ndarray] = apply_to_nested(
        count_top_stats, process_matrix(attention_matrix)
    )  # features for each threshold
    return np.concatenate(topological_features)  # num_top_features * num_thresholds


def process_head_features(head: list[np.ndarray[float, float]]):
    """Process each head's features."""
    return [process_and_extract(attention_matrix) for attention_matrix in head]


@cache_result(cache_dir="cache/graph_features", message="Processing graphs")
def extract_topological_features(
    attn_matrices: list[torch.Tensor],
    num_workers: int = 4,
    batch_size=None,
    hash: Optional[str] = None,
    cache_name: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> list[torch.Tensor]:
    """Extract topological features from attention matrices using multiprocessing."""
    # Processing tensor to nested lists of attention maps

    if batch_size is None:
        batch_size = len(attn_matrices) // num_workers

    transformed_list = []  # sample x head x attention matrix
    for tensor in attn_matrices:
        split_tensors = [t.numpy() for t in tensor]
        transformed_list.append(split_tensors)

    results = []

    # Function to handle processing in batches
    def process_batch(batch):
        with mp.Pool(processes=num_workers) as pool:
            return pool.map(process_head_features, batch)

    for i in range(0, len(transformed_list), batch_size):
        batch = transformed_list[i : i + batch_size]
        logger.info(
            f"Processing batch {i // batch_size + 1}/{len(transformed_list) // batch_size + 1}"
        )
        batch_results = process_batch(batch)
        results.extend(batch_results)

        # Clear memory after processing each batch
        del batch_results

    concatenated_features = [
        torch.from_numpy(np.concatenate(head_features)) for head_features in results
    ]

    return concatenated_features


# def get_barcodes_from_attention_matrix(attn_matrix: np.ndarray[float, float], feature_function, max_dim):
#     '''Cast matrix to adjascency matrix and compute ripserplusplus features.'''
#     return feature_function(compute_barcodes(cast_to_adjascency(attn_matrix), max_dim))

# def process_heads_get_barcodes(args):
#     head, feature_function, max_dim = args
#     return [
#         get_barcodes_from_attention_matrix(attention_matrix, feature_function, max_dim)
#         for attention_matrix in head
#     ]


# feature_function = generate_feature_function()

# # process_heads = partial(process_heads_get_barcodes, feature_function=feature_function)


# @cache_result(cache_dir="cache/barcodes", message="Evaluating barcode features")
# def extract_barcodes_features(
#     attn_matrices: list[torch.Tensor],
#     num_workers: int = 1,
#     max_dim: int = 1,
#     batch_size=None,
#     hash: Optional[str] = None,
#     cache_name: Optional[str] = None,
#     cache_dir: Optional[str] = None,
# ) -> list[torch.Tensor]:
#     """Extract topological features from attention matrices using multiprocessing."""
#     # Processing tensor to nested lists of attention maps

#     if batch_size is None:
#         batch_size = len(attn_matrices) // num_workers

#     transformed_list = []
#     for tensor in attn_matrices:
#         split_tensors = [t.numpy() for t in tensor]
#         transformed_list.append(split_tensors)

#     results = []

#     # Function to handle processing in batches
#     def process_batch(batch):
#         args = [(head, feature_function, max_dim) for head in batch]
#         total_tasks = len(args)
#         with mp.Pool(processes=num_workers) as pool:
#             # Use imap_unordered to get an iterator over results as they complete
#             results = list(
#                 tqdm(
#                     pool.imap(process_heads_get_barcodes, args),
#                     total=total_tasks,
#                     desc="Processing",
#                 )
#             )
#             return results

#     for i in range(0, len(transformed_list), batch_size):
#         batch = transformed_list[i : i + batch_size]
#         logger.info(
#             f"Processing batch {i // batch_size + 1}/{len(transformed_list) // batch_size + 1}"
#         )
#         batch_results = process_batch(batch)
#         results.extend(batch_results)

#         # Clear memory after processing each batch
#         del batch_results

#     concatenated_features = [
#         torch.from_numpy(np.concatenate(head_features)) for head_features in results
#     ]

#     return concatenated_features


def get_barcodes_from_attention_matrix(
    attn_matrix: np.ndarray, feature_function, max_dim
):
    """Cast matrix to adjacency matrix and compute ripser++ features."""
    # logger.info('Computing barcodes')
    barcodes = compute_barcodes(cast_to_adjascency(attn_matrix), max_dim)
    # logger.info('Computing features')
    features = feature_function(barcodes)
    # logger.info('Features are successfuly evaluated')
    return features


def process_heads_get_barcodes(args):
    head, feature_function, max_dim = args
    return [
        get_barcodes_from_attention_matrix(attention_matrix, feature_function, max_dim)
        for attention_matrix in tqdm(head)
    ]


feature_function = generate_feature_function()


@cache_result(cache_dir="cache/barcodes", message="Evaluating barcode features")
def extract_barcodes_features(
    attn_matrices: list[torch.Tensor],
    num_workers: int = 1,  # Not used anymore
    max_dim: int = 1,
    batch_size: Optional[int] = None,
    hash: Optional[str] = None,
    cache_name: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> list[torch.Tensor]:
    """Extract topological features from attention matrices without multiprocessing."""
    # Convert tensors to nested lists of attention maps
    if batch_size is None or batch_size == 0:
        batch_size = len(attn_matrices)

    transformed_list = []
    for tensor in attn_matrices:
        split_tensors = [t.numpy() for t in tensor]
        transformed_list.append(split_tensors)

    results = []

    # Function to handle processing in batches
    def process_batch(batch):
        args = [(head, feature_function, max_dim) for head in batch]
        total_tasks = len(args)
        results = []
        for arg in tqdm(args, total=total_tasks, desc="Processing"):
            result = process_heads_get_barcodes(arg)
            results.append(result)
        return results

    total_batches = (len(transformed_list) + batch_size - 1) // batch_size

    for idx, i in enumerate(range(0, len(transformed_list), batch_size)):
        batch = transformed_list[i : i + batch_size]
        logger.info(f"Processing batch {idx + 1}/{total_batches}")
        batch_results = process_batch(batch)
        results.extend(batch_results)

        # Clear memory after processing each batch
        del batch_results

    concatenated_features = [
        torch.from_numpy(np.concatenate(head_features)) for head_features in results
    ]

    return concatenated_features
