"""Utility functions for applying a function to all elements of nested list."""

from typing import Any, Callable, TypeVar, Union

# from loguru import logger
from tqdm import tqdm

T = TypeVar("T")


def count_elements(container: Any) -> int:
    """Recursively counts the number of elementary elements in a nested structure."""
    if isinstance(container, (list, tuple)):
        return sum(count_elements(item) for item in container)
    else:
        return 1


def apply_to_nested(
    func: Callable[..., T],
    *containers: Union[list[Any], Any],
    progress_bar: bool = False,
    **kwargs: Any,
) -> Union[list[Any], T]:
    """Apply specified function to all elements of nested list.

    Args:
    ----
        func: function to apply to nested list elements.
        Number of positional arguments must be equal to number of passed containers.
        containers: basic element of the first container must not be a list.
        If multiple containers are passed, their structure must be same.
        progress_bar: whether to show tqdm progress bar
        kwargs: kwargs to pass to apllied function

    """
    total_elements = count_elements(containers[0])

    if progress_bar:
        # Create a tqdm progress bar object
        pbar = tqdm(
            total=total_elements, desc=f"Processing {func.__name__}", leave=True
        )

        def wrapped_func(*args, **kwargs):
            result = func(*args, **kwargs)
            pbar.update(1)
            return result

        result = _apply_to_nested_internal(wrapped_func, *containers, **kwargs)

        pbar.close()
        return result
    else:
        return _apply_to_nested_internal(func, *containers, **kwargs)


def _apply_to_nested_internal(
    func: Callable[..., T], *containers: Union[list[Any], Any], **kwargs: Any
) -> Union[list[Any], T]:
    """Apply specified function to all elements of nested list."""
    if isinstance(containers[0], list):
        return [apply_to_nested(func, *items, **kwargs) for items in zip(*containers)]

    else:
        return func(*containers, **kwargs)
