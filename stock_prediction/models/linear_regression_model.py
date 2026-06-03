"""
Linear Regression based stock prediction model.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class LinearRegressionModel:
    """Linear Regression model for stock price prediction."""

    def __init__(self):
        """Initialize linear and ridge regression models."""
        self.lr_model = LinearRegression()
        self.ridge_model = Ridge(alpha=1.0)
        self._lr_trained = False
        self._ridge_trained = False

    def train_and_predict(self, X_train, X_test, y_train, y_test, scaler):
        """
        Train both LR and Ridge models and predict.

        Args:
            X_train, X_test, y_train, y_test: Training and test data
            scaler: MinMaxScaler object

        Returns:
            dict: Predictions and metrics
        """
        try:
            # Train Linear Regression
            self.lr_model.fit(X_train, y_train)
            self._lr_trained = True
            lr_preds = self.lr_model.predict(X_test)

            # Train Ridge Regression
            self.ridge_model.fit(X_train, y_train)
            self._ridge_trained = True
            ridge_preds = self.ridge_model.predict(X_test)

            # Ensemble average
            ensemble_preds = (lr_preds + ridge_preds) / 2

            # Calculate metrics
            metrics = {}

            # Linear Regression metrics
            metrics["Linear Regression"] = {
                "MAE": float(mean_absolute_error(y_test, lr_preds)),
                "RMSE": float(np.sqrt(mean_squared_error(y_test, lr_preds))),
                "R2": float(r2_score(y_test, lr_preds)),
                "MAPE": float(np.mean(np.abs((y_test - lr_preds) / y_test)) * 100),
            }

            # Ridge Regression metrics
            metrics["Ridge Regression"] = {
                "MAE": float(mean_absolute_error(y_test, ridge_preds)),
                "RMSE": float(np.sqrt(mean_squared_error(y_test, ridge_preds))),
                "R2": float(r2_score(y_test, ridge_preds)),
                "MAPE": float(np.mean(np.abs((y_test - ridge_preds) / y_test)) * 100),
            }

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
                "lr_preds": lr_preds,
                "ridge_preds": ridge_preds,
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
            if not self._lr_trained or not self._ridge_trained:
                raise ValueError("Models not trained yet")

            forecasts = []
            current_features = last_features.copy()

            for _ in range(days):
                # Predict next price
                lr_price = self.lr_model.predict(current_features.reshape(1, -1))[0]
                ridge_price = self.ridge_model.predict(current_features.reshape(1, -1))[
                    0
                ]
                ensemble_price = (lr_price + ridge_price) / 2

                forecasts.append(ensemble_price)

                # Update Close price in features (index 3)
                current_features[3] = ensemble_price

            return forecasts

        except Exception as e:
            raise Exception(f"Error in forecast: {str(e)}")

    def get_coefficients(self, feature_names):
        """
        Get feature coefficients from Linear Regression.

        Args:
            feature_names (list): List of feature names

        Returns:
            dict: Feature names mapped to coefficients
        """
        try:
            if not self._lr_trained:
                return {}

            coef_dict = {}
            for name, coef in zip(feature_names, self.lr_model.coef_):
                coef_dict[name] = float(coef)

            return coef_dict

        except Exception as e:
            return {}
