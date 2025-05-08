import subprocess
import os


mlflow_path = os.path.dirname(__file__)
mlflow_path = os.path.join(mlflow_path, "mflow_test")

def test() :
    subprocess.Popen([
        "mlflow", "server",
        "--host", "127.0.0.1",
        "--port", "8080",
        "--backend-store-uri", f"{mlflow_path}"
    ])

test()