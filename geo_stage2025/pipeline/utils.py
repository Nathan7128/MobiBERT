import os



_current_file = os.path.dirname(__file__)
"""Path to the current file."""

library_data_path = os.path.join(os.path.dirname(_current_file), "data")
"""Path to this library's data storage directory."""