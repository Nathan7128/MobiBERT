"""
This Python module contains variables, functions, and other elements that may be useful for all modules of this library.
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import os

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

_current_file = os.path.dirname(__file__)
"""Path to the current file."""

library_data_path = os.path.join(_current_file, "data")
"""Path to this library's data storage directory."""

library_datasets_path = os.path.join(library_data_path, "datasets")
"""Path to the datasets storage directory."""

mlfow_data_path = os.path.join(library_data_path, "mlflow_data")
"""Path to the MLflow tracking data storage directory."""