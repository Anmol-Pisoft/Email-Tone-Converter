import mlflow
import yaml
import os

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
mlflow.set_experiment(config["mlflow"]["experiment_name"])

def log_email_conversion(original_email: str, rewritten_email: str, tone: str):
    """Logs conversion details to MLflow."""
    with mlflow.start_run():
        mlflow.log_param("tone", tone)
        mlflow.log_param("prompt_template", f"Rewrite in {tone} tone")
        mlflow.log_text(original_email, "original_email.txt")
        mlflow.log_text(rewritten_email, "rewritten_email.txt")
