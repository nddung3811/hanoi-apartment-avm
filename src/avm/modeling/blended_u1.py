"""Positive convex combinations of unit-price models with explicit input schemas."""

import numpy as np


class BlendedU1Predictor:
    def __init__(self, models, weights, columns):
        if (
            not models
            or len(models) != len(weights)
            or len(models) != len(columns)
            or not np.isfinite(weights).all()
            or (np.asarray(weights) < 0).any()
            or not np.isclose(sum(weights), 1.0)
        ):
            raise ValueError(
                "Blend requires matching models, schemas and convex weights"
            )
        self.models = models
        self.weights = weights
        self.columns = columns

    def predict(self, features):
        predictions = [
            model.predict(features.loc[:, list(columns)])
            for model, columns in zip(self.models, self.columns, strict=True)
        ]
        result = sum(
            weight * prediction
            for weight, prediction in zip(self.weights, predictions, strict=True)
        )
        if not np.isfinite(result).all() or (result <= 0).any():
            raise ValueError("Blend produced invalid unit prices")
        return result
