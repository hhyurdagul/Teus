from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from teus.experiments import (
    ArtifactConfig,
    TorchTrainingConfig,
    run_ml_experiment,
    run_torch_experiment,
)
from teus.forecasting import DatasetRegistry, TorchModelRegistry


def main() -> None:
    datasets = DatasetRegistry("data/overprocessed")
    torch_models = TorchModelRegistry()

    for dataset_label in ["E13A031", "D22A082", "D22A114", "D13A074"]:
        data = datasets.load(dataset_label)
        artifacts = ArtifactConfig(dataset_label=dataset_label)

        covariate_cols = ()
        for model in (
            LinearRegression(),
            XGBRegressor(),
            HistGradientBoostingRegressor(),
        ):
            try:
                print(f"\n{dataset_label} | {type(model).__name__} | 72h | univariate")
                run_ml_experiment(
                    model=model,
                    data=data,
                    history=168,
                    horizon=72,
                    backtest_count=2,
                    covariate_cols=covariate_cols,
                    progress=True,
                    artifacts=artifacts,
                )
            except Exception as error:
                print(f"Failed: {error}")

        for model_name in ("mlp", "lstm", "attention_seq2seq"):
            try:
                print(f"\n{dataset_label} | {model_name} | 72h | univariate")
                run_torch_experiment(
                    model=torch_models.create(model_name),
                    training=TorchTrainingConfig(
                        device="auto",
                        progress=True,
                        epochs=50 if model_name.startswith("att") else 100,
                        batch_size=(
                            1024
                            if model_name == "mlp"
                            else 512
                            if model_name == "lstm"
                            else 256
                        ),
                    ),
                    data=data,
                    history=168,
                    horizon=72,
                    backtest_count=2,
                    covariate_cols=covariate_cols,
                    artifacts=artifacts,
                )
            except Exception as error:
                print(f"Failed: {error}")


if __name__ == "__main__":
    main()
