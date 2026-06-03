"""
Advanced ensemble models for stock prediction.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


class AdvancedModel:
    """Advanced ensemble models for stock price prediction."""

    def __init__(self, models=None):
        """
        Initialize advanced models.

        Args:
            models (list): List of model names to use
        """
        self.requested = models or ["Random Forest", "XGBoost"]
        self.trained_models = {}

    def _build_models(self):
        """
        Build all requested models.

        Returns:
            dict: Instantiated models
        """
        models = {}

        if "Random Forest" in self.requested:
            models["Random Forest"] = RandomForestRegressor(
                n_estimators=100, max_depth=8, random_state=42, n_jobs=-1
            )

        if "XGBoost" in self.requested:
            if HAS_XGBOOST:
                models["XGBoost"] = XGBRegressor(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.1,
                    random_state=42,
                    verbosity=0,
                )
            else:
                models["XGBoost"] = GradientBoostingRegressor(
                    n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
                )

        return models

    def train_and_predict(self, X_train, X_test, y_train, y_test, scaler):
        """
        Train all models and predict.

        Args:
            X_train, X_test, y_train, y_test: Training and test data
            scaler: MinMaxScaler object

        Returns:
            dict: Predictions and metrics
        """
        try:
            self.trained_models = self._build_models()

            all_predictions = {}
            metrics = {}

            for model_name, model in self.trained_models.items():
                # Train model
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                all_predictions[model_name] = preds

                # Calculate metrics
                metrics[model_name] = {
                    "MAE": float(mean_absolute_error(y_test, preds)),
                    "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
                    "R2": float(r2_score(y_test, preds)),
                    "MAPE": float(np.mean(np.abs((y_test - preds) / y_test)) * 100),
                }

            # Ensemble average
            if all_predictions:
                ensemble_preds = np.mean(
                    [preds for preds in all_predictions.values()], axis=0
                )
            else:
                ensemble_preds = y_test.copy()

            # Ensemble metrics
            metrics["Ensemble"] = {
                "MAE": float(mean_absolute_error(y_test, ensemble_preds)),
                "RMSE": float(np.sqrt(mean_squared_error(y_test, ensemble_preds))),
                "R2": float(r2_score(y_test, ensemble_preds)),
                "MAPE": float(
                    np.mean(np.abs((y_test - ensemble_preds) / y_test)) * 100
                ),
            }

            return {
                "predictions": ensemble_preds,
                "actuals": y_test,
                "model_predictions": all_predictions,
                "metrics": metrics,
            }

        except Exception as e:
            raise Exception(f"Error in train_and_predict: {str(e)}")

    def forecast(self, last_features, days, scaler):
        """
        Forecast future prices iteratively.

        Args:
            last_features: Last row of scaled features
            days (int): Number of days to forecast
            scaler: MinMaxScaler object

        Returns:
            list: Forecasted prices
        """
        try:
            if not self.trained_models:
                raise ValueError("Models not trained yet")

            forecasts = []
            current_features = last_features.copy()

            for _ in range(days):
                # Predict next price from all models
                predictions = []
                for model in self.trained_models.values():
                    pred = model.predict(current_features.reshape(1, -1))[0]
                    predictions.append(pred)

                # Ensemble average
                ensemble_price = np.mean(predictions)
                forecasts.append(ensemble_price)

                # Update Close price in features (index 3)
                current_features[3] = ensemble_price

            return forecasts

        except Exception as e:
            raise Exception(f"Error in forecast: {str(e)}")
