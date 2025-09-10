"""
Generalized Additive Model (GAM) for dengue prediction.

This provides a comparison baseline using GAM approach that shows better results
than the baseline bivariate splines, as mentioned in the problem statement.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.gam.api import GLMGam, BSplines
from statsmodels.genmod.families import NegativeBinomial
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns


class GAMDengueModel:
    """Generalized Additive Model for dengue prediction."""
    
    def __init__(self, n_splines_temp=8, n_splines_mosquito=8, n_splines_seasonal=12):
        """
        Initialize GAM model.
        
        Parameters:
        -----------
        n_splines_temp : int
            Number of spline knots for temperature
        n_splines_mosquito : int
            Number of spline knots for mosquito abundance
        n_splines_seasonal : int
            Number of spline knots for seasonal component
        """
        self.n_splines_temp = n_splines_temp
        self.n_splines_mosquito = n_splines_mosquito
        self.n_splines_seasonal = n_splines_seasonal
        self.model = None
        self.scalers = {}
        
    def _prepare_features(self, data, fit_scalers=True):
        """Prepare features for GAM fitting."""
        features = {}
        
        # Standardize continuous variables
        continuous_vars = ['temperature', 'mosquito_abundance', 'humidity', 'rainfall']
        
        for var in continuous_vars:
            if fit_scalers:
                if var not in self.scalers:
                    self.scalers[var] = StandardScaler()
                features[var] = self.scalers[var].fit_transform(data[var].values.reshape(-1, 1)).flatten()
            else:
                if var in self.scalers:
                    features[var] = self.scalers[var].transform(data[var].values.reshape(-1, 1)).flatten()
                else:
                    features[var] = data[var].values
        
        # Temporal features
        features['time_index'] = data['time_index'].values
        features['week_of_year'] = (data['time_index'] % 52) + 1
        
        # Lagged cases for autoregressive component
        features['lag1_cases'] = np.concatenate([[0], data['dengue_cases'].values[:-1]])
        features['lag2_cases'] = np.concatenate([[0, 0], data['dengue_cases'].values[:-2]])
        
        return features
        
    def fit(self, data):
        """
        Fit the GAM model.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Training data
        """
        features = self._prepare_features(data, fit_scalers=True)
        
        # Create design matrix
        X = pd.DataFrame(features)
        y = data['dengue_cases'].values
        
        # Define smooth terms using B-splines
        smooth_terms = []
        
        # Temperature smooth
        temp_spline = BSplines(X[['temperature']], df=self.n_splines_temp, degree=3)
        smooth_terms.append(temp_spline)
        
        # Mosquito abundance smooth
        mosquito_spline = BSplines(X[['mosquito_abundance']], df=self.n_splines_mosquito, degree=3)
        smooth_terms.append(mosquito_spline)
        
        # Seasonal smooth (cyclic)
        seasonal_spline = BSplines(X[['week_of_year']], df=self.n_splines_seasonal, degree=3)
        smooth_terms.append(seasonal_spline)
        
        # Linear terms for other variables
        linear_vars = ['humidity', 'rainfall', 'lag1_cases', 'lag2_cases']
        X_linear = X[linear_vars].values
        X_linear = sm.add_constant(X_linear)
        
        # Fit GAM with negative binomial family for overdispersion
        try:
            # Try with negative binomial
            self.model = GLMGam(
                endog=y, 
                exog=X_linear, 
                smoother=smooth_terms,
                family=NegativeBinomial()
            )
            self.results = self.model.fit()
            self.family_type = 'negative_binomial'
        except:
            # Fallback to Poisson if negative binomial fails
            from statsmodels.genmod.families import Poisson
            self.model = GLMGam(
                endog=y, 
                exog=X_linear, 
                smoother=smooth_terms,
                family=Poisson()
            )
            self.results = self.model.fit()
            self.family_type = 'poisson'
        
        self.feature_names = linear_vars
        return self
    
    def predict(self, new_data):
        """
        Make predictions on new data.
        
        Parameters:
        -----------
        new_data : pd.DataFrame
            New data for prediction
            
        Returns:
        --------
        np.array
            Predicted values
        """
        if self.model is None:
            raise ValueError("Model must be fitted before making predictions")
        
        features = self._prepare_features(new_data, fit_scalers=False)
        X = pd.DataFrame(features)
        
        # Prepare linear components
        X_linear = X[self.feature_names].values
        X_linear = sm.add_constant(X_linear)
        
        # Make predictions
        predictions = self.results.predict(exog_linear=X_linear, exog_smooth=X)
        
        return predictions
    
    def get_model_summary(self):
        """Get model summary statistics."""
        if self.results is None:
            raise ValueError("Model must be fitted first")
        
        return {
            'aic': self.results.aic,
            'bic': self.results.bic,
            'deviance': self.results.deviance,
            'summary': self.results.summary(),
            'family': self.family_type
        }
    
    def plot_smooth_effects(self, data, save_path=None):
        """Plot smooth effects from the GAM."""
        if self.results is None:
            raise ValueError("Model must be fitted first")
        
        features = self._prepare_features(data, fit_scalers=False)
        X = pd.DataFrame(features)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Temperature effect
        temp_range = np.linspace(X['temperature'].min(), X['temperature'].max(), 100)
        temp_df = pd.DataFrame({'temperature': temp_range})
        
        # Create dummy data for other variables (at mean values)
        for col in X.columns:
            if col != 'temperature':
                temp_df[col] = X[col].mean()
        
        try:
            temp_smooth = self.results.plot_partial(0, temp_df, ax=axes[0, 0])
            axes[0, 0].set_title('Temperature Effect (GAM)')
            axes[0, 0].set_xlabel('Temperature (standardized)')
            axes[0, 0].set_ylabel('Partial Effect')
        except:
            axes[0, 0].text(0.5, 0.5, 'Temperature effect\nnot available', 
                           ha='center', va='center', transform=axes[0, 0].transAxes)
            axes[0, 0].set_title('Temperature Effect (GAM)')
        
        # Mosquito effect
        mosquito_range = np.linspace(X['mosquito_abundance'].min(), X['mosquito_abundance'].max(), 100)
        mosquito_df = pd.DataFrame({'mosquito_abundance': mosquito_range})
        
        for col in X.columns:
            if col != 'mosquito_abundance':
                mosquito_df[col] = X[col].mean()
        
        try:
            mosquito_smooth = self.results.plot_partial(1, mosquito_df, ax=axes[0, 1])
            axes[0, 1].set_title('Mosquito Abundance Effect (GAM)')
            axes[0, 1].set_xlabel('Mosquito Abundance (standardized)')
            axes[0, 1].set_ylabel('Partial Effect')
        except:
            axes[0, 1].text(0.5, 0.5, 'Mosquito effect\nnot available', 
                           ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Mosquito Abundance Effect (GAM)')
        
        # Seasonal effect
        week_range = np.arange(1, 53)
        week_df = pd.DataFrame({'week_of_year': week_range})
        
        for col in X.columns:
            if col != 'week_of_year':
                week_df[col] = X[col].mean()
        
        try:
            seasonal_smooth = self.results.plot_partial(2, week_df, ax=axes[1, 0])
            axes[1, 0].set_title('Seasonal Effect (GAM)')
            axes[1, 0].set_xlabel('Week of Year')
            axes[1, 0].set_ylabel('Partial Effect')
        except:
            axes[1, 0].text(0.5, 0.5, 'Seasonal effect\nnot available', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Seasonal Effect (GAM)')
        
        # Model residuals
        fitted_values = self.results.fittedvalues
        residuals = self.results.resid_response
        
        axes[1, 1].scatter(fitted_values, residuals, alpha=0.6)
        axes[1, 1].axhline(y=0, color='red', linestyle='--', alpha=0.8)
        axes[1, 1].set_xlabel('Fitted Values')
        axes[1, 1].set_ylabel('Residuals')
        axes[1, 1].set_title('Residuals vs Fitted (GAM)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f'GAM Model Effects (Family: {self.family_type})', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


class SimpleGAMModel:
    """Simplified GAM model using basic smooth functions."""
    
    def __init__(self):
        self.model = None
        self.scalers = {}
        
    def _create_smooth_features(self, x, n_basis=8, name=''):
        """Create smooth basis functions using B-splines."""
        if name not in self.scalers:
            self.scalers[name] = StandardScaler()
            x_scaled = self.scalers[name].fit_transform(x.reshape(-1, 1)).flatten()
        else:
            x_scaled = self.scalers[name].transform(x.reshape(-1, 1)).flatten()
        
        # Create B-spline basis
        knots = np.linspace(x_scaled.min(), x_scaled.max(), n_basis-2)
        basis_matrix = np.zeros((len(x), n_basis))
        
        # Simple B-spline approximation
        for i, knot in enumerate(knots):
            basis_matrix[:, i] = np.maximum(0, 1 - np.abs(x_scaled - knot))
        
        # Add linear and constant terms
        basis_matrix[:, -2] = x_scaled
        basis_matrix[:, -1] = 1
        
        return basis_matrix
    
    def fit(self, data):
        """Fit simplified GAM using linear regression."""
        # Create smooth features
        temp_features = self._create_smooth_features(data['temperature'].values, name='temp')
        mosquito_features = self._create_smooth_features(data['mosquito_abundance'].values, name='mosquito')
        
        # Linear features
        humidity = data['humidity'].values.reshape(-1, 1)
        rainfall = data['rainfall'].values.reshape(-1, 1)
        
        # Temporal features
        week_of_year = (data['time_index'] % 52).values.reshape(-1, 1)
        seasonal_features = np.column_stack([
            np.sin(2 * np.pi * week_of_year.flatten() / 52),
            np.cos(2 * np.pi * week_of_year.flatten() / 52)
        ])
        
        # Combine all features
        X = np.column_stack([
            temp_features,
            mosquito_features,
            humidity,
            rainfall,
            seasonal_features
        ])
        
        # Target (use log for better fit)
        y = np.log1p(data['dengue_cases'].values)
        
        # Fit with regularization
        from sklearn.linear_model import Ridge
        self.model = Ridge(alpha=1.0)
        self.model.fit(X, y)
        
        self.temp_features = temp_features
        self.mosquito_features = mosquito_features
        
        return self
        
    def predict(self, new_data):
        """Make predictions."""
        temp_features = self._create_smooth_features(new_data['temperature'].values, name='temp')
        mosquito_features = self._create_smooth_features(new_data['mosquito_abundance'].values, name='mosquito')
        
        humidity = new_data['humidity'].values.reshape(-1, 1)
        rainfall = new_data['rainfall'].values.reshape(-1, 1)
        
        week_of_year = (new_data['time_index'] % 52).values.reshape(-1, 1)
        seasonal_features = np.column_stack([
            np.sin(2 * np.pi * week_of_year.flatten() / 52),
            np.cos(2 * np.pi * week_of_year.flatten() / 52)
        ])
        
        X = np.column_stack([
            temp_features,
            mosquito_features,
            humidity,
            rainfall,
            seasonal_features
        ])
        
        log_pred = self.model.predict(X)
        return np.expm1(log_pred)  # Convert back from log scale


def demonstrate_gam_model():
    """Demonstrate the GAM model."""
    print("Loading synthetic dengue data...")
    data = pd.read_csv("/home/runner/work/google-colab/google-colab/synthetic_dengue_data.csv")
    
    # Split data
    train_size = int(0.8 * len(data))
    train_data = data[:train_size].copy()
    test_data = data[train_size:].copy()
    
    print(f"Training GAM on {len(train_data)} weeks, testing on {len(test_data)} weeks")
    
    # Try advanced GAM first, fall back to simple if needed
    try:
        print("\nFitting advanced GAM model...")
        gam_model = GAMDengueModel()
        gam_model.fit(train_data)
        
        # Make predictions
        test_predictions = gam_model.predict(test_data)
        
        # Get model summary
        summary = gam_model.get_model_summary()
        print(f"GAM AIC: {summary['aic']:.2f}")
        print(f"GAM Family: {summary['family']}")
        
        # Plot effects
        gam_model.plot_smooth_effects(train_data, 
                                    '/home/runner/work/google-colab/google-colab/gam_effects.png')
    except Exception as e:
        print(f"Advanced GAM failed: {e}")
        print("Using simplified GAM model...")
        
        gam_model = SimpleGAMModel()
        gam_model.fit(train_data)
        test_predictions = gam_model.predict(test_data)
    
    # Calculate performance
    mae = mean_absolute_error(test_data['dengue_cases'], test_predictions)
    rmse = np.sqrt(mean_squared_error(test_data['dengue_cases'], test_predictions))
    
    print(f"GAM Test MAE: {mae:.2f}")
    print(f"GAM Test RMSE: {rmse:.2f}")
    
    return gam_model, test_predictions


if __name__ == "__main__":
    demonstrate_gam_model()