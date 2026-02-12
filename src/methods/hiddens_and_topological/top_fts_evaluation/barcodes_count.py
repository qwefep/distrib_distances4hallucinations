from functools import partial
from typing import Callable, Literal, NamedTuple

import numpy as np
import ripserplusplus as rpp


class Barcode(NamedTuple):
    """Type for correct type hints."""

    birth: np.float32
    death: np.float32


BarcodeDict = dict[int, np.ndarray[Barcode]]

RIPSER_FEATURES = [
    "h0_s",
    "h0_e",
    "h0_t_d",
    "h0_n_d_m_t0.75",
    "h0_n_d_m_t0.5",
    "h0_n_d_l_t0.25",
    "h1_t_b",
    "h1_n_b_m_t0.25",
    "h1_n_b_l_t0.95",
    "h1_n_b_l_t0.70",
    "h1_s",
    "h1_e",
    "h1_v",
    "h1_nb",
]

def compute_barcodes(adjascency_matrix: np.ndarray, dim: int) -> BarcodeDict:
    """Compute barcodes of the given adjascency matrix.

    Args:
    ----
        adjascency_matrix: symmetrical matrix with zero diagonal where all elements are non negative
        dim: specifies the dimension of persistence we compute up to

    """
    barcodes_dict: BarcodeDict = rpp.run(
        f"--dim {dim} --format distance", adjascency_matrix
    )

    return barcodes_dict


def barcode_pop_inf(barcodes_dict: BarcodeDict) -> BarcodeDict:
    """Delete all infinite barcodes and preserve dtype."""
    for dim in barcodes_dict:
        barcodes = barcodes_dict[dim]
        if len(barcodes):
            barcodes = barcodes[barcodes["death"] != np.inf]
            # if len(barcodes) == 0:
            #     barcodes_dict[dim] = np.zeros(1, dtype=dtypes)
            # else:
            barcodes_dict[dim] = barcodes
        else:
            # Ensure that even empty arrays have the correct dtype
            dtypes = [('birth', np.float32), ('death', np.float32)]
            barcodes_dict[dim] = np.empty(1, dtype=dtypes)
    return barcodes_dict



def barcode_number(
    barcodes_dict: BarcodeDict,
    dim: int = 0,
    birth_or_death: Literal["birth", "death"] = "death",
    more_or_less: Literal["m", "l"] = "m",
    threshold: float = 0.5,
) -> np.integer:
    """Calculate number of barcodes in h{dim} with time of birth/death more/less then threshold.

    Args:
    ----
        barcodes_dict: dictionary with barcodes, where keys specify persistent homology dimensions
            and values are arrays with barcodes.
        dim: selected persistent homology dimension
        birth_or_death: compare birth or death with threshold
        more_or_less: compute whether the birth/death moment is more or less than threshold
        threshold: ...

    """
    barcodes = barcodes_dict[dim]
    if len(barcodes):
        if more_or_less == "m":
            return np.sum(barcodes[birth_or_death] >= threshold)
        elif more_or_less == "l":
            return np.sum(barcodes[birth_or_death] <= threshold)
        else:
            raise Exception("Wrong more/less type in barcode_number calculation")
    else:
        return 0


def barcode_time(
    barcodes_dict: BarcodeDict,
    dim: int = 0,
    birth_or_death: Literal["birth", "death"] = "birth",
) -> np.float32:
    """Calculate time of birth/death in h{dim} of longest barcode."""
    barcodes = barcodes_dict[dim]
    if len(barcodes):
        max_len_idx = np.argmax(barcodes["death"] - barcodes["birth"])
        return barcodes[birth_or_death][max_len_idx]
    else:
        return 0.0


def barcode_number_of_barcodes(
    barcodes_dict: BarcodeDict,
    dim: int = 0,
) -> int:
    """Compute number of barcodes for given dimension."""
    return len(barcodes_dict[dim])


def barcode_entropy(
    barcodes_dict: BarcodeDict,
    dim: int = 0,
) -> np.float32:
    "Compute entropy if barcodes for given dimension."
    barcodes = barcodes_dict[dim]
    if len(barcodes):
        lengths = barcodes["death"] - barcodes["birth"]
        lengths /= np.sum(lengths)
        return -np.sum(lengths * np.log(lengths))
    else:
        return 0.0


def barcode_sum(
    barcodes_dict: BarcodeDict,
    dim: int = 0,
) -> np.float32:
    """Calculate sum of lengths of barcodes in h{dim}."""
    barcodes = barcodes_dict[dim]
    if len(barcodes):
        return np.sum(barcodes["death"] - barcodes["birth"])
    else:
        return 0.0


def barcode_mean(
    barcodes_dict: BarcodeDict,
    dim: int = 0,
) -> np.float32:
    """Calculate mean of lengths of barcodes in h{dim}."""
    barcodes = barcodes_dict[dim]
    if len(barcodes):
        return np.mean(barcodes["death"] - barcodes["birth"])
    else:
        return 0.0


def barcode_std(
    barcodes_dict: BarcodeDict,
    dim: int = 0,
) -> np.float32:
    """Calculate standard deviation of lengths of barcodes in h{dim}."""
    barcodes = barcodes_dict[dim]
    if len(barcodes):
        return np.std(barcodes["death"] - barcodes["birth"])
    else:
        return 0.0

class ComputeFeatures:
    def __init__(self, feature_functions, dims: list[int] = 0):
        self.feature_functions = feature_functions
        self.dims = dims

    def __call__(self, barcodes_dict: BarcodeDict) -> np.ndarray[float]:
        barcodes_dict = barcode_pop_inf(barcodes_dict)  # Remove infinities once
        features = [fn(barcodes_dict) for fn in self.feature_functions]
        return np.array(features)


def generate_feature_function(
    feature_list: list[str] = RIPSER_FEATURES,
) -> ComputeFeatures:
    """Generate a function that computes specified features for a single barcode matrix.

    The generated function will compute a set of features (like sum, mean, etc.)
    on barcodes across different homological dimensions (h0, h1, etc.). The feature
    type is specified by a string in `feature_list` that follows the format:
    "h{dimension}_{feature_type}".

    The available feature types are:
    - "s": Sum of barcode lengths
    - "m": Mean of barcode lengths
    - "v": Standard deviation of barcode lengths
    - "n": Number of barcodes, filtered by birth or death time, with optional threshold
    - "t": Total time of barcodes' existence (birth or death)
    - "nb": Number of barcodes
    - "e": Entropy of barcode lengths

    Parameters
    ----------
    feature_list : List[str]
        A list of strings defining the features to compute. Each string must follow
        the format "h{dimension}_{feature_type}" (e.g., "h0_m" for the mean of h0).
        For type "n", additional filtering parameters must be specified (e.g., "h1_n_b_5_t1.0").

    # Returns:
    -------
    Callable[[np.ndarray], np.ndarray]
        A function that accepts a single barcode (2D numpy array) as input and returns
        a 1D numpy array of computed features.

    Example usage:
    --------------
    feature_list = ["h0_m", "h1_s", "h1_v"]
    compute_features = generate_feature_function(feature_list)

    # Now you can call `compute_features(barcode)` where barcode is a 2D numpy array.

    """
    feature_functions = []
    dims = []

    for feature in feature_list:
        feature_parts = feature.split("_")
        dim, ftype, fargs = (
            int(feature_parts[0][1:]),
            feature_parts[1],
            feature_parts[2:],
        )
        dims.append(dim)
        # Use partial to prefill functions with required arguments
        if ftype == "s":
            feature_fn = partial(barcode_sum, dim=dim)
        elif ftype == "m":
            feature_fn = partial(barcode_mean, dim=dim)
        elif ftype == "v":
            feature_fn = partial(barcode_std, dim=dim)
        elif ftype == "n":
            bd, ml, t = fargs[0], fargs[1], float(fargs[2][1:])
            bd = "birth" if bd == "b" else "death"
            feature_fn = partial(
                barcode_number,
                dim=dim,
                birth_or_death=bd,
                more_or_less=ml,
                threshold=t,
            )
        elif ftype == "t":
            bd = "birth" if fargs[0] == "b" else "death"
            feature_fn = partial(barcode_time, dim=dim, birth_or_death=bd)
        elif ftype == "nb":
            feature_fn = partial(barcode_number_of_barcodes, dim=dim)
        elif ftype == "e":
            feature_fn = partial(barcode_entropy, dim=dim)

        feature_functions.append(feature_fn)

    return ComputeFeatures(feature_functions)




