from pathlib import Path

import swanlab


def init_run(log_path: Path, config: dict | None):
    return swanlab.init(
        project="Qflex",
        workspace="wuzhe49",
        experiment_name=log_path.name,
        config=config,
        logdir=str(log_path / "swanlab"),
        mode="online",
        on_online_error="raise",
    )
