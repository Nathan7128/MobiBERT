import os



_current_file = os.path.dirname(__file__)
"""Path to the current file."""

library_data_path = os.path.join(_current_file, "data")
"""Path to this library's data storage directory."""

mlfow_data_path = os.path.join(library_data_path, "mlflow_data")
"""Path to the MLflow tracking data storage directory."""