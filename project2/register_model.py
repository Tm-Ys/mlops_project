import argparse
import mlflow
from mlflow.tracking import MlflowClient


def list_experiments(tracking_uri="./mlruns"):
    client = MlflowClient(tracking_uri=tracking_uri)
    experiments = client.search_experiments()
    print("=== MLflow Experiments ===")
    for exp in experiments:
        print(f"  [{exp.experiment_id}] {exp.name} (lifecycle: {exp.lifecycle_stage})")
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["metrics.train_loss ASC"],
        )
        for run in runs:
            name = run.data.tags.get("experiment_name", run.info.run_id[:8])
            loss = run.data.metrics.get("train_loss", "N/A")
            ppl = run.data.metrics.get("perplexity", "N/A")
            print(f"    Run: {name} | loss={loss:.4f} | ppl={ppl} | "
                  f"run_id={run.info.run_id[:12]}...")
    return client


def register_best_model(tracking_uri="./mlruns", experiment_name="MiniMind-SFT",
                        model_name="MiniMind-SFT", stage="Staging"):
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        print(f"Experiment '{experiment_name}' not found.")
        return

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.train_loss ASC"],
        max_results=1,
    )
    if not runs:
        print("No runs found.")
        return

    best_run = runs[0]
    run_id = best_run.info.run_id
    exp_name = best_run.data.tags.get("experiment_name", run_id[:8])
    loss = best_run.data.metrics.get("train_loss", "N/A")
    print(f"Best run: {exp_name} (run_id={run_id}) | loss={loss:.4f}")

    model_uri = f"runs:/{run_id}/pytorch_model"
    result = mlflow.register_model(model_uri, model_name)
    print(f"Registered model: {result.name} v{result.version}")

    client.transition_model_version_stage(
        name=model_name, version=result.version, stage=stage
    )
    print(f"Transitioned to {stage}")


def main():
    parser = argparse.ArgumentParser(description="MLflow Model Registry")
    parser.add_argument("--action", type=str, default="list",
                        choices=["list", "register"])
    parser.add_argument("--tracking_uri", type=str, default="./mlruns")
    parser.add_argument("--model_name", type=str, default="MiniMind-SFT")
    parser.add_argument("--stage", type=str, default="Staging",
                        choices=["Staging", "Production", "Archived"])
    args = parser.parse_args()

    if args.action == "list":
        list_experiments(tracking_uri=args.tracking_uri)
    elif args.action == "register":
        register_best_model(
            tracking_uri=args.tracking_uri,
            model_name=args.model_name,
            stage=args.stage,
        )


if __name__ == "__main__":
    main()
