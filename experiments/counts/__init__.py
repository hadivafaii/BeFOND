"""Count-latent sparse coding with dense or spatially shared dictionaries."""

from .model import CountModel, CountPosterior, train_tbptt

__all__ = ["CountModel", "CountPosterior", "train_tbptt"]
