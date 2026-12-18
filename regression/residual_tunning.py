"""Compatibility entry point. Prefer python -m regression.residual_tuning."""

if __package__:
    from .residual_tuning import (
        DEFAULT_RESIDUAL_RF_TRIALS,
        main,
        suggest_random_forest_hyperparameters,
        tune_residual_random_forest,
    )
else:
    from residual_tuning import main


if __name__ == "__main__":
    main()
