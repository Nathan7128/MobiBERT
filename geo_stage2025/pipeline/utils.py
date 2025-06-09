"""
This Python module contains variables, functions, and other elements that may be useful for all modules of this library.
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import os

from types import ModuleType

import inspect

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

_current_file = os.path.dirname(__file__)
"""Directory containing the current file."""

library_data_dir = os.path.join(_current_file, "data")
"""Directory containing this library's data."""

library_datasets_dir = os.path.join(library_data_dir, "datasets")
"""Directory containing the datasets."""

mlfow_data_dir = os.path.join(library_data_dir, "mlflow_data")
"""Directory containing the MLflow tracking data."""

# --------------------------------------------------------- FUNCTION IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

def get_module_classes(module : ModuleType):
    all_classes = inspect.getmembers(module, inspect.isclass)
    local_classes = {name : cls for name, cls in all_classes if cls.__module__ == module.__name__}
    return local_classes