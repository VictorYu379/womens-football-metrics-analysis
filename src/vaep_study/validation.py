import numpy as np
from sklearn.model_selection import train_test_split

from .hgb import training_split


def match_splitter(game_ids):
    def split(model, labels, indices):
        old_training, old_validation, stopping = training_split(model, labels, indices)
        if not stopping:
            raise ValueError("Whole-match validation requires early stopping")
        _, validation_games = train_test_split(
            np.unique(game_ids[indices]), test_size=model.validation_fraction,
            random_state=model._random_seed)
        ordered = np.concatenate([old_training, old_validation])
        mask = np.isin(game_ids[ordered], validation_games)
        return ordered[~mask], ordered[mask], True
    return split
