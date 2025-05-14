"""
This Python module contains the implementation all MLflow elements associated with the training of our models :
    - Generic MLflow functions
    - Custom MLflow elements
    - etc.
"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

import mlflow

import torch

import packaging.version

import json

import os, platform

import subprocess, socket

from transformers.integrations.integration_utils import MLflowCallback
from transformers.utils import logging, flatten_dict, ENV_VARS_TRUE_VALUES
from transformers.trainer import Trainer

# --------------------------------------------------------- FUNCTION IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

def _is_port_available(host = "127.0.0.1", port = 8080):
    """Check whether a specified port is available.

    Args:
        host (str, optional): Host address to launch the MLflow UI. Defaults to "127.0.0.1".
        port (int, optional): Port number to launch the MLflow UI. Defaults to 8080.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) != 0



def kill_mlflow_ui(host = "127.0.0.1", port = "8080") :
    """Close all local servers associated with an MLflow UI based on a host adress and a port number.

    Args:
        host (str, optional): Host address to launch the MLflow UI. Defaults to "127.0.0.1".
        port (str, optional): Port number to launch the MLflow UI. Defaults to "8080".
    """
    # Attempt to run netstat to list active network connections and find the process ID (PID) bound to the target port
    if _is_port_available(host = host, port = int(port)):
        print("Error : this port is available and don't host an MLflow UI.\n")
        return
    
    result = subprocess.check_output(f'netstat -ano | findstr :{port}', shell=True)
    lines = result.decode().splitlines()

    # Iterate over each matching line to find a PID bound to the correct port
    for line in lines:
        parts = line.strip().split()
        # Ensure the line contains enough elements and matches the expected port
        if len(parts) >= 5 and (parts[1] == f"{host}:{port}" or parts[2] == f"{host}:{port}"):
            pid = int(parts[-1]) # PID is the last column
            try :
                system = platform.system()
                if system == "Windows":
                    subprocess.run(["taskkill", "/PID", str(pid), "/F"], check=True)
                else:  # macOS ou Linux
                    subprocess.run(["kill", "-9", str(pid)], check=True)
            except :
                pass

    print("MLflow UI has been stopped.\n")



def run_mlflow_ui(tracking_data_path : str = None, host = "127.0.0.1", port = "8080"):
    """Launch the MLflow UI on a local adress.

    Args:
        tracking_data_path (str, optional): Local MLflow data directory where tracking data is stored. Defaults to None.
        host (str, optional): Host address to launch the MLflow UI. Defaults to "127.0.0.1".
        port (str, optional): Port number to launch the MLflow UI. Defaults to "8080".
    """
    print("\nLAUNCHING THE MLFLOW UI...\n")
    
    if not _is_port_available(host = host, port = int(port)):
        print(f"Error : this port {port} is already in use.\n" +
            "Terminating the server currently running at this adress...\n")
        kill_mlflow_ui(host = host, port = port)
    
    subprocess.Popen([
        "mlflow", "server",
        "--host", host,
        "--port", port,
        "--backend-store-uri", f"file:/{tracking_data_path}"
    ])
    print(f"PLEASE ACCESS THE MLFLOW UI AT: http://{host}:{port}\n")

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

class CustomMLflowCallbacks(MLflowCallback) :

    def __init__(self, model_params : list[str], tracking_metrics = list[str]):
        """Customized version of Hugging Face MLflow Callback, allowing modification of the tracking of the model parameters and metrics.

        Args:
            model_params (list[str]): List of model parameters to track.
            tracking_metrics (_type_, optional): List of model evaluation metrics to track. Defaults to list[str].
        """
        super().__init__()
        self._logger = logging.get_logger(__name__)
        self._model_params = model_params
        self._tracking_metrics = tracking_metrics

    def setup(self, args, state, model):
        self._log_artifacts = os.getenv("HF_MLFLOW_LOG_ARTIFACTS", "FALSE").upper() in ENV_VARS_TRUE_VALUES
        self._nested_run = os.getenv("MLFLOW_NESTED_RUN", "FALSE").upper() in ENV_VARS_TRUE_VALUES
        self._tracking_uri = os.getenv("MLFLOW_TRACKING_URI", None)
        self._experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", None)
        self._flatten_params = os.getenv("MLFLOW_FLATTEN_PARAMS", "FALSE").upper() in ENV_VARS_TRUE_VALUES
        self._run_id = os.getenv("MLFLOW_RUN_ID", None)
        self._max_log_params = os.getenv("MLFLOW_MAX_LOG_PARAMS", None)

        self._async_log = packaging.version.parse(self._ml_flow.__version__) >= packaging.version.parse("2.8.0")

        self._logger.debug(
            f"MLflow experiment_name={self._experiment_name}, run_name={args.run_name}, nested={self._nested_run},"
            f" tracking_uri={self._tracking_uri}"
        )
        if state.is_world_process_zero:
            if not self._ml_flow.is_tracking_uri_set():
                if self._tracking_uri:
                    self._ml_flow.set_tracking_uri(self._tracking_uri)
                    self._logger.debug(f"MLflow tracking URI is set to {self._tracking_uri}")
                else:
                    self._logger.debug(
                        "Environment variable `MLFLOW_TRACKING_URI` is not provided and therefore will not be"
                        " explicitly set."
                    )
            else:
                self._logger.debug(f"MLflow tracking URI is set to {self._ml_flow.get_tracking_uri()}")

            if self._ml_flow.active_run() is None or self._nested_run or self._run_id:
                if self._experiment_name:
                    # Use of set_experiment() ensure that Experiment is created if not exists
                    self._ml_flow.set_experiment(self._experiment_name)
                self._ml_flow.start_run(run_name=args.run_name, nested=self._nested_run)
                self._logger.debug(f"MLflow run started with run_id={self._ml_flow.active_run().info.run_id}")
                self._auto_end_run = True
            combined_dict = args.to_dict()
            if hasattr(model, "config") and model.config is not None:
                model_config = model.config.to_dict()
                combined_dict = {**model_config, **combined_dict}
            combined_dict = flatten_dict(combined_dict) if self._flatten_params else combined_dict
            # remove params that are too long for MLflow
            for name, value in list(combined_dict.items()):
                # internally, all values are converted to str in MLflow
                if len(str(value)) > self._MAX_PARAM_VAL_LENGTH:
                    self._logger.warning(
                        f'Trainer is attempting to log a value of "{value}" for key "{name}" as a parameter. MLflow\'s'
                        " log_param() only accepts values no longer than 250 characters so we dropped this attribute."
                        " You can use `MLFLOW_FLATTEN_PARAMS` environment variable to flatten the parameters and"
                        " avoid this message."
                    )
                    del combined_dict[name]
            # MLflow cannot log more than 100 values in one go, so we have to split it
            combined_dict_items = list(combined_dict.items())
            if self._max_log_params and self._max_log_params.isdigit():
                max_log_params = int(self._max_log_params)
                if max_log_params < len(combined_dict_items):
                    self._logger.debug(
                        f"Reducing the number of parameters to log from {len(combined_dict_items)} to {max_log_params}."
                    )
                    combined_dict_items = combined_dict_items[:max_log_params]
            for i in range(0, len(combined_dict_items), self._MAX_PARAMS_TAGS_PER_BATCH):
                dict_all_items = dict(combined_dict_items[i : i + self._MAX_PARAMS_TAGS_PER_BATCH])
                dict_items = {k: v for k, v in dict_all_items.items() if k in self._model_params}
                if self._async_log:
                    self._ml_flow.log_params(
                        dict_items, synchronous=False
                    )
                else:
                    self._ml_flow.log_params(dict_items)
            mlflow_tags = os.getenv("MLFLOW_TAGS", None)
            if mlflow_tags:
                mlflow_tags = json.loads(mlflow_tags)
                self._ml_flow.set_tags(mlflow_tags)
        self._initialized = True



    def on_log(self, args, state, control, logs, model=None, **kwargs):
        if not self._initialized:
            self.setup(args, state, model)
        if state.is_world_process_zero:
            metrics = {}
            for k, v in logs.items():
                if isinstance(v, (int, float)):
                    metrics[k] = v
                elif isinstance(v, torch.Tensor) and v.numel() == 1:
                    metrics[k] = v.item()
                else:
                    self._logger.warning(
                        f'Trainer is attempting to log a value of "{v}" of type {type(v)} for key "{k}" as a metric. '
                        "MLflow's log_metric() only accepts float and int types so we dropped this attribute."
                    )

            metrics = {k: v for k, v in metrics.items() if k in self._tracking_metrics}

            if self._async_log:
                self._ml_flow.log_metrics(metrics=metrics, step=state.global_step, synchronous=False)
            else:
                self._ml_flow.log_metrics(metrics=metrics, step=state.global_step)



class MLflowTracker() :

    def __init__(self, trainer : Trainer, model_params : list[str], tracking_metrics : list[str],
                 system_metrics = True, tracking_name : str = None):
        """Class that allows tracking of model training with the MLflow UI.

        Each MLflowTracker instance is associated with a Hugging Face Trainer (for a PreTrainedModel), and must be set up
        before starting the model training.  
        The MLflow tracking data is stored in a local folder, which must be specified using the "setup" method.

        Args:
            trainer (Trainer): Hugging Face model Trainer.
            model_params (list[str]): List of model parameters to log (track) in MLflow for this tracking.
            tracking_metrics (list[str]): List of evaluation metrics used to track model training.
            system_metrics (bool, optional): Whether to log system metrics. Defaults to True.
            tracking_name (str, optional): Name of the run as displayed in the MLflow experiment. Defaults to None.
        """
        self._trainer = trainer
        self._model_params = model_params
        self._tracking_metrics = tracking_metrics
        self._callback = CustomMLflowCallbacks(model_params = model_params, tracking_metrics = tracking_metrics)
        self._system_metrics = system_metrics
        self._tracking_name = tracking_name
        # Path to the directory containing the MLflow tracking data
        self._tracking_data_path = None
        # Host address to launch the MLflow UI
        self._host = None
        # Port number to launch the MLflow UI
        self._port = None


    def setup(self, experiment_name : str, tracking_data_path : str, host = "127.0.0.1", port = "8080") :
        """Set up the MLflowTracker by specifying the local MLflow tracking data directory, the host and port used
        to serve the local tracking server, and by defining the experiment associated with this run.

        Args:
            experiment_name (str): Name of the experiment associated with this run.
            tracking_data_path (str): Directory where the local MLflow tracking data is stored.
        """
        self._tracking_data_path = tracking_data_path
        self._host = host
        self._port = port

        self._trainer.remove_callback(MLflowCallback)
        self._trainer.add_callback(self._callback)

        mlflow.set_tracking_uri(uri = f"file:/{self._tracking_data_path}")

        mlflow.set_experiment(experiment_name = experiment_name)


    def train(self) :
        """Train the model while tracking it with the MLflow UI.

        This function automatically runs the MLflow UI before starting the model training.
        """
        if (self._tracking_data_path is None) or (self._port is None) or (self._host is None):
            raise ValueError('Error : MLflow tracking is not set up, please call the "setup" method !')
    
        run_mlflow_ui(tracking_data_path = self._tracking_data_path, host = self._host, port = self._port)

        with mlflow.start_run(run_name = self._tracking_name, log_system_metrics = self._system_metrics) :
            training = self._trainer.train()

            if self._system_metrics :
                mlflow.log_metrics({
                    "train_runtime" : training.metrics["train_runtime"],
                    "epoch_runtime" : training.metrics["train_runtime"]/training.metrics["epoch"],
                })