from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from teus.experiments import (
    ArtifactConfig,
    PoolingConfig,
    TorchTrainingConfig,
    run_ml_experiment,
    run_torch_experiment,
)
from teus.forecasting import DatasetRegistry, TorchModelRegistry


def main() -> None:
    datasets = DatasetRegistry("data/overprocessed")
    torch_models = TorchModelRegistry()
    frames = {name: datasets.load(name) for name in datasets.list()}
    pooling = PoolingConfig(frames=frames, train_stride=2)

    for dataset_label in ["E13A031", "D22A082", "D22A114", "D13A074"]:
        data = frames[dataset_label]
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

        try:
            print(
                f"\n{dataset_label} | attention_seq2seq_pool | 72h | yagis"
            )
            run_torch_experiment(
                model=torch_models.create("attention_seq2seq"),
                training=TorchTrainingConfig(
                    device="auto",
                    progress=True,
                    epochs=50,
                    batch_size=256,
                ),
                data=data,
                history=168,
                horizon=72,
                backtest_count=2,
                covariate_cols=covariate_cols,
                artifacts=artifacts,
                pooling=pooling,
                station_label=dataset_label,
            )
        except Exception as error:
            print(f"Failed: {error}")


def run_pooled(
    model_name: str = "attention_seq2seq",
    *,
    train_stride: int = 4,
    epochs: int = 50,
    backtest_count: int = 2,
) -> None:
    """Run only the improved configuration: pooled multi-station + Yagis."""

    datasets = DatasetRegistry("data/overprocessed")
    torch_models = TorchModelRegistry()
    frames = {name: datasets.load(name) for name in datasets.list()}
    pooling = PoolingConfig(frames=frames, train_stride=train_stride)

    for dataset_label in ["E13A031", "D22A082", "D22A114", "D13A074"]:
        try:
            print(f"\n{dataset_label} | {model_name}_pool | 72h | yagis")
            run_torch_experiment(
                model=torch_models.create(model_name),
                training=TorchTrainingConfig(
                    patience=5,
                    device="auto",
                    progress=True,
                    epochs=epochs,
                    batch_size=256,
                ),
                data=frames[dataset_label],
                history=168,
                horizon=72,
                backtest_count=backtest_count,
                covariate_cols=("Yagis",),
                artifacts=ArtifactConfig(dataset_label=dataset_label),
                pooling=pooling,
                station_label=dataset_label,
            )
        except Exception as error:
            print(f"Failed: {error}")


if __name__ == "__main__":
    run_pooled()
