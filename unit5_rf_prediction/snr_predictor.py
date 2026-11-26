"""
Unit 5: SNR Prediction using Machine Learning Regressors
Applies Linear Regression, Random Forest, SVR, and Gradient Boosting / XGBoost.
Evaluates using RMSE, MAE, and R^2 score.
"""

import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from .channel_models import generate_rf_dataset

class MLRFPredictor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.models = {
            "Linear_Regression": LinearRegression(),
            "Random_Forest": RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42),
            "SVR": SVR(kernel='rbf', C=10.0, epsilon=0.2),
            "Gradient_Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
        }
        self.best_model_name = None
        self.best_model = None
        self.evaluation_results = {}
        self.feature_names = None

    def train_and_evaluate(self, num_samples=3000, test_size=0.2, random_state=42):
        print(f"[Unit 5] Generating RF Channel Dataset ({num_samples} samples)...")
        X, y, self.feature_names = generate_rf_dataset(num_samples=num_samples, random_seed=random_state)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        best_r2 = -float("inf")
        print("\n--- Model Evaluation for RF SNR Prediction ---")
        for name, model in self.models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            self.evaluation_results[name] = {
                "RMSE": rmse,
                "MAE": mae,
                "R2_Score": r2
            }
            print(f"[{name}] RMSE: {rmse:.3f} dB | MAE: {mae:.3f} dB | R²: {r2:.4f}")
            
            if r2 > best_r2:
                best_r2 = r2
                self.best_model_name = name
                self.best_model = model
                
        print(f"\n[Unit 5 Champion Model]: {self.best_model_name} with R² = {best_r2:.4f}")
        return self.evaluation_results

    def predict_snr(self, features_dict):
        """
        Accepts a dictionary of channel attributes and returns predicted SNR in dB.
        Features required: distance_m, tx_power_dbm, path_loss_exponent,
                           humidity_pct, temperature_c, tx_antenna_gain_dbi,
                           rx_antenna_gain_dbi, is_los
        """
        if self.best_model is None:
            raise ValueError("Predictor is not trained yet. Call train_and_evaluate() first.")
            
        feature_vector = np.array([[
            features_dict.get("distance_m", 50.0),
            features_dict.get("tx_power_dbm", 20.0),
            features_dict.get("path_loss_exponent", 3.0),
            features_dict.get("humidity_pct", 50.0),
            features_dict.get("temperature_c", 25.0),
            features_dict.get("tx_antenna_gain_dbi", 3.0),
            features_dict.get("rx_antenna_gain_dbi", 2.15),
            features_dict.get("is_los", 1)
        ]])
        
        scaled_feat = self.scaler.transform(feature_vector)
        pred_snr = self.best_model.predict(scaled_feat)[0]
        return float(pred_snr)

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                "scaler": self.scaler,
                "best_model_name": self.best_model_name,
                "model": self.best_model,
                "results": self.evaluation_results,
                "feature_names": self.feature_names
            }, f)
        print(f"[Unit 5] RF Predictor model successfully saved to: {filepath}")

    def load_model(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.scaler = data["scaler"]
            self.best_model_name = data["best_model_name"]
            self.best_model = data["model"]
            self.evaluation_results = data["results"]
            self.feature_names = data["feature_names"]
        print(f"[Unit 5] Loaded {self.best_model_name} from {filepath}")
