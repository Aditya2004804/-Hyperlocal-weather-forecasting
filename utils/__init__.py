# Lazy imports so the package can be imported even before torch is installed.
# The heavy modules (dataset, metrics) are only loaded when actually used.

from .data_generator import generate_all

def _lazy_import():
    from .dataset import make_splits, WeatherPreprocessor
    from .metrics import (
        regression_metrics, classification_metrics, print_metrics,
        plot_training_curves, plot_predictions, plot_confusion_matrix,
        plot_feature_importance_bar,
    )
    return make_splits, WeatherPreprocessor

# Convenience re-exports (resolved at first use)
try:
    from .dataset import make_splits, WeatherPreprocessor
    from .metrics import (
        regression_metrics, classification_metrics, print_metrics,
        plot_training_curves, plot_predictions, plot_confusion_matrix,
        plot_feature_importance_bar,
    )
except ImportError:
    pass  # torch not yet installed – individual modules still importable directly
