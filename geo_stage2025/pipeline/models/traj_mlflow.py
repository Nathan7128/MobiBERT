from transformers.integrations.integration_utils import MLflowCallback
from transformers.utils import logging, flatten_dict, ENV_VARS_TRUE_VALUES
from transformers.trainer import Trainer

import mlflow

import torch

import packaging.version

import json

import os

import subprocess, signal


class CustomMLflowCallbacks(MLflowCallback) :
    def __init__(self, model_params : list[str], tracking_metrics = list[str]):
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
        self._trainer = trainer
        self._model_params = model_params
        self._tracking_metrics = tracking_metrics
        self._callback = CustomMLflowCallbacks(model_params = model_params, tracking_metrics = tracking_metrics)
        self._system_metrics = system_metrics
        self._tracking_name = tracking_name
        self._port = None


    def setup(self, experiment_name : str, tracking_data_path : str, port : str = "8080") :
        self._tracking_data_path = tracking_data_path
        self._port = port

        self._trainer.remove_callback(MLflowCallback)
        self._trainer.add_callback(self._callback)

        mlflow.set_tracking_uri(uri = tracking_data_path)

        mlflow.set_experiment(experiment_name = experiment_name)


    def _run_ui(self) :
        if (self._tracking_data_path is None) or (self._port is None) :
            raise ValueError('Error : MLflow tracking is not set up, please call the "setup" method !')

        print("\nLAUNCHING THE MLFLOW UI...\n")
        subprocess.Popen([
            "mlflow", "server",
            "--host", "127.0.0.1",
            "--port", self._port,
            "--backend-store-uri", self._tracking_data_path
        ])
        print(f"\nPLEASE ACCESS THE MLFLOW UI AT: http://127.0.0.1:{self._port}\n")


    def train(self) :
        self._run_ui()

        with mlflow.start_run(run_name = self._tracking_name, log_system_metrics = self._system_metrics) :
            training = self._trainer.train()

            if self._system_metrics :
                mlflow.log_metrics({
                    "train_runtime" : training.metrics["train_runtime"],
                    "epoch_runtime" : training.metrics["train_runtime"]/training.metrics["epoch"],
                })

    
    def _kill_ui(self) :
        # Attempt to run netstat to list active network connections and find the process ID (PID) bound to the target port
        try:
            result = subprocess.check_output(f'netstat -ano | findstr :{self._port}', shell=True)
            lines = result.decode().splitlines()

        # Iterate over each matching line to find a PID bound to the correct port
            for line in lines:
                parts = line.strip().split()
                # Ensure the line contains enough elements and matches the expected port
                if len(parts) >= 5 and parts[3].endswith(f':{self._port}'):
                    pid = int(parts[-1]) # PID is the last column
                    print(f"MLflow UI found on port {self._port} (PID: {pid}), stopping...")

                    # Send SIGTERM to gracefully stop the process
                    os.kill(pid, signal.SIGTERM)
                    print("MLflow UI has been stopped.")
                    return

            # If no matching process is found
            print(f"No process found on port {self._port}.")

        # Handle case where netstat returns nothing (e.g., no connection on that port)
        except subprocess.CalledProcessError:
            print(f"No active connection found on port {self._port}.")