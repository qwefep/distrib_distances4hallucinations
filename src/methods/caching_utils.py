"""Simple wrapper for caching intermediate results."""

import hashlib
import os
import pickle
from functools import wraps
import warnings
from joblib import dump, load
from typing import List
import pandas as pd
from loguru import logger


def get_dataframe_hash(X: pd.DataFrame) -> str:
    """Compute a hash for the DataFrame to check if cached hiddens match.

    Parameters
    ----------
    X : pd.DataFrame
        Input DataFrame to compute the hash.

    Returns
    -------
    str : Hash value representing the contents of the DataFrame.

    """
    X_bytes = X.to_string().encode()
    return hashlib.md5(X_bytes).hexdigest()

def get_prompt_response_hash(prompt: str, response: str) -> str:
    """Generate unique hash for (prompt, response) pair"""
    pair_name = f"{prompt}|||{response}"
    return hashlib.md5(pair_name.encode()).hexdigest()

def get_analysis_sites_hash(analysis_sites: list[tuple[int, int]] | list[int]):
    analysis_sites_name = "-".join(
        f"{layer_idx}_{head_idx}" for layer_idx, head_idx in sorted(analysis_sites)
    )
    return hashlib.md5(analysis_sites_name.encode()).hexdigest()

def get_sample_cache_name(
    prompt: str,
    response: str,
    model_name: str,
    analysis_sites: list[int] | list[tuple[int, int]]
) -> str:
    pair_name = f"{prompt}|||{response}"
    if isinstance(analysis_sites[0], int):
        analysis_sites_name = "-".join(str(item) for item in sorted(analysis_sites))
    else:
        analysis_sites_name = "-".join(
            f"{layer_idx}_{head_idx}" for layer_idx, head_idx in sorted(analysis_sites)
        )
    cachefile_general_name = pair_name + analysis_sites_name
    cachefile_general_name = hashlib.md5(cachefile_general_name.encode()).hexdigest()
    sample_head_hiddens_cache_name = f"{model_name}_{cachefile_general_name}_hiddens.joblib"
    return sample_head_hiddens_cache_name



def cache_result(cache_dir: str, message: str = "Processing"):
    """Cache the result of a function call.

    Note that you need to pass argument "hash" or "cache_name" as keyword argument whenever you call wrapped function.

    Args:
    ----
        default_cache_dir: The directory where the cache will be stored.
        If cache_dir keyword argument is passed in wrapped function call,
        then it will supersede value specified in decorator
        message: A message to log when processing.

    Returns:
    -------
        The wrapped function with caching enabled.

    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            hash = kwargs.pop("hash", None)
            cache_name = kwargs.pop("cache_name", None)
            cache_dir_from_func_call = kwargs.pop("cache_dir", None)
            verbose = kwargs.pop("verbose", True)
            do_caching_process = kwargs.pop("do_caching_process", True)

            used_cache_dir = (
                cache_dir_from_func_call
                if cache_dir_from_func_call is not None
                else cache_dir
            )
            if (hash is None) and (cache_name is None):
                raise ValueError(
                    "You need to pass hash as keyword argument or pass cachefile name"
                )

            if cache_name is None:
                cache_file = os.path.join(used_cache_dir, f"{func.__name__}_{hash}.pkl")
            else:
                cache_file = os.path.join(used_cache_dir, cache_name)
            
            if do_caching_process:
                os.makedirs(used_cache_dir, exist_ok=True)
                if os.path.exists(cache_file):
                    if verbose:
                        logger.info(f"Loading cached result from {cache_file}.")
                    try:
                        with open(cache_file, "rb") as f:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", FutureWarning)
                                data = load(f)
                        if verbose:
                            logger.info(f"Successfully loaded cached result from {cache_file}")
                        return data
                    except Exception as e:
                        if verbose:
                            logger.info(f"Cache file {cache_file} is corrupted ({e}). Removing and recomputing...")
                        os.remove(cache_file)
                if verbose:
                    logger.info(
                        f"{message}: No cache found, for {cache_file} running {func.__name__}."
                    )
            else:
                if verbose:
                    logger.info(f"do_caching_process is set to False. Running {func.__name__} is performed.")
            result = func(*args, **kwargs)
            if do_caching_process:
                if verbose:
                    logger.info(f"Saving result to {cache_file}")
                with open(cache_file, "wb") as f:
                    dump(result, f)
                if verbose:
                    logger.info(f"{message}: Saved result to {cache_file}.")

            return result

        return wrapper

    return decorator
