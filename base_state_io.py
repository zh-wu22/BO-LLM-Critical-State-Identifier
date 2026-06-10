import os
import json
from typing import Optional, Tuple
import numpy as np


def save_base_state(path: str, base_state, param_names: Optional[list[str]] = None) -> str:
    """
    Save a base operating point to disk.

    - If `base_state` has a `to_vector()` method it will be used to obtain
      the numeric representation. Otherwise `base_state` is assumed to be
      already a numeric vector-like object.
    - The file is saved using `numpy.savez` and contains `vector` and
      `param_names` (possibly empty).

    Args:
        path: output path (recommended extension: .npz)
        base_state: PowerGridState instance or numeric vector
        param_names: optional ordered list of parameter names

    Returns:
        The path where the file was written.
    """
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)

    try:
        vec = base_state.to_vector()
    except Exception:
        vec = np.asarray(base_state)

    if param_names is None:
        param_names = getattr(base_state, 'param_names', None)
    
    # Save vector and param names (as array of strings)
    if param_names is None:
        np.savez(path, vector=vec)
    else:
        np.savez(path, vector=vec, param_names=np.array(param_names, dtype=object))

    return path


def load_base_vector(path: str) -> Tuple[np.ndarray, Optional[list]]:
    """Load base vector and optional param_names from a .npz file."""
    data = np.load(path, allow_pickle=True)
    vec = data['vector']
    param_names = None
    if 'param_names' in data.files:
        arr = data['param_names']
        try:
            param_names = arr.tolist()
        except Exception:
            param_names = [str(x) for x in arr]
    return vec, param_names


def load_base_state(path: str, template_state):
    """
    Load a base vector from `path`, reconstruct a `PowerGridState` by
    deepcopying `template_state` and calling `from_vector`.

    Returns the reconstructed `PowerGridState` and the `param_names` list
    (or None if not present).
    """
    import copy

    vec, param_names = load_base_vector(path)
    state = copy.deepcopy(template_state)
    state.from_vector_base(vec)
    return state, param_names
