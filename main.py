from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from teus.experiments import (
    ArtifactConfig,
    TorchTrainingConfig,
    run_ml_experiment,
    run_pretrained_experiment,
    run_torch_experiment,
)
from teus.forecasting import (
    DatasetRegistry,
    PretrainedModelRegistry,
    TorchModelRegistry,
)


def main() -> None:
    datasets = DatasetRegistry("data/overprocessed")
    torch_models = TorchModelRegistry()

    for dataset_label in ["E13A031", "D22A082", "D22A114", "D13A074"]:
        data = datasets.load(dataset_label)
        artifacts = ArtifactConfig(dataset_label=dataset_label)

        covariate_cols = ("Yagis",)
        for model in (
            LinearRegression(),
            XGBRegressor(),
            HistGradientBoostingRegressor(),
        ):
            try:
                print(f"\n{dataset_label} | {type(model).__name__} | 72h | yagis")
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
            training = TorchTrainingConfig(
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
            )
            try:
                print(f"\n{dataset_label} | {model_name} | 72h | yagis")
                run_torch_experiment(
                    model=torch_models.create(model_name),
                    training=training,
                    data=data,
                    history=168,
                    horizon=72,
                    backtest_count=2,
                    covariate_cols=covariate_cols,
                    artifacts=artifacts,
                )
            except Exception as error:
                print(f"Failed: {error}")


def run_pretrained(backtest_count: int = 3) -> None:
    """Run both zero-shot TimesFM input contracts for each intended dataset."""

    datasets = DatasetRegistry("data/overprocessed")
    pretrained_models = PretrainedModelRegistry()

    for dataset_label in datasets.list():
        data = datasets.load(dataset_label)
        for model_name in pretrained_models.list():
            model = pretrained_models.create(model_name)
            input_mode = "rainfall XReg" if model.is_xreg else "univariate"
            try:
                print(f"\n{dataset_label} | {model_name} | 72h | {input_mode}")
                run_pretrained_experiment(
                    model=model,
                    data=data,
                    history=model.default_history,
                    horizon=72,
                    backtest_count=backtest_count,
                    covariate_cols=model.required_covariates,
                    progress=True,
                    artifacts=ArtifactConfig(dataset_label=dataset_label),
                )
            except Exception as error:
                print(f"Failed: {error}")


if __name__ == "__main__":
    run_pretrained()
