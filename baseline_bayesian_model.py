"""
Baseline Bayesian dengue model with bivariate splines (poor fitting approach).

This represents the "current" model that needs improvement as described in the problem statement.
It uses bivariate splines for temperature-mosquito relationships which results in poor fitting.
"""

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
from scipy.interpolate import RectBivariateSpline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns


class BaselineBayesianDengueModel:
    """Baseline Bayesian model with bivariate splines for dengue prediction."""
    
    def __init__(self, n_knots_temp=5, n_knots_mosquito=5):
        """
        Initialize baseline model with bivariate splines.
        
        Parameters:
        -----------
        n_knots_temp : int
            Number of knots for temperature dimension
        n_knots_mosquito : int
            Number of knots for mosquito dimension
        """
        self.n_knots_temp = n_knots_temp
        self.n_knots_mosquito = n_knots_mosquito
        self.model = None
        self.trace = None
        self.scaler_temp = StandardScaler()
        self.scaler_mosquito = StandardScaler()
        
    def _create_bivariate_spline_features(self, temperature, mosquito_abundance):
        """Create bivariate spline basis functions (problematic approach)."""
        # Normalize inputs
        temp_norm = self.scaler_temp.fit_transform(temperature.reshape(-1, 1)).flatten()
        mosquito_norm = self.scaler_mosquito.fit_transform(mosquito_abundance.reshape(-1, 1)).flatten()
        
        # Create knot locations (fixed, not adaptive)
        temp_knots = np.linspace(temp_norm.min(), temp_norm.max(), self.n_knots_temp)
        mosquito_knots = np.linspace(mosquito_norm.min(), mosquito_norm.max(), self.n_knots_mosquito)
        
        # Create basis matrix for bivariate splines
        n_obs = len(temperature)
        n_features = self.n_knots_temp * self.n_knots_mosquito
        basis_matrix = np.zeros((n_obs, n_features))
        
        for i in range(n_obs):
            t_val = temp_norm[i]
            m_val = mosquito_norm[i]
            
            # Simple tensor product basis (leads to poor approximation)
            for j, t_knot in enumerate(temp_knots):
                for k, m_knot in enumerate(mosquito_knots):
                    # Poor basis function choice - too rigid
                    basis_val = np.exp(-0.5 * ((t_val - t_knot)**2 + (m_val - m_knot)**2))
                    basis_matrix[i, j * self.n_knots_mosquito + k] = basis_val
        
        return basis_matrix
    
    def fit(self, data, draws=1000, tune=500, target_accept=0.8):
        """
        Fit the baseline Bayesian model with bivariate splines.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Dataset with columns: temperature, mosquito_abundance, dengue_cases
        draws : int
            Number of MCMC draws
        tune : int
            Number of tuning steps
        target_accept : float
            Target acceptance rate for NUTS sampler
        """
        # Extract variables
        temperature = data['temperature'].values
        mosquito_abundance = data['mosquito_abundance'].values
        dengue_cases = data['dengue_cases'].values
        
        # Create bivariate spline features
        spline_features = self._create_bivariate_spline_features(temperature, mosquito_abundance)
        
        with pm.Model() as model:
            # Weak priors (uninformative - another issue)
            intercept = pm.Normal('intercept', mu=0, sigma=10)
            
            # Spline coefficients with weak regularization
            spline_coeffs = pm.Normal('spline_coeffs', 
                                    mu=0, sigma=5, 
                                    shape=spline_features.shape[1])
            
            # Simple linear term for rainfall (missed interaction)
            rainfall_coeff = pm.Normal('rainfall_coeff', mu=0, sigma=2)
            
            # No temporal autocorrelation (major limitation)
            # Linear predictor using bivariate splines
            mu = intercept + pm.math.dot(spline_features, spline_coeffs) + \
                 rainfall_coeff * data['rainfall'].values
            
            # Poor likelihood choice - simple Poisson (overdispersion ignored)
            likelihood = pm.Poisson('likelihood', mu=pm.math.exp(mu), observed=dengue_cases)
            
            # Sample using basic NUTS (not optimized)
            self.trace = pm.sample(draws=draws, tune=tune, 
                                 target_accept=target_accept,
                                 return_inferencedata=True,
                                 idata_kwargs={"log_likelihood": True},
                                 random_seed=42)
        
        self.model = model
        self.spline_features = spline_features
        
        return self
    
    def predict(self, new_data, include_uncertainty=True):
        """
        Make predictions on new data.
        
        Parameters:
        -----------
        new_data : pd.DataFrame
            New data for prediction
        include_uncertainty : bool
            Whether to include predictive uncertainty
            
        Returns:
        --------
        dict
            Predictions with mean and uncertainty bounds
        """
        if self.trace is None:
            raise ValueError("Model must be fitted before making predictions")
        
        # Create spline features for new data
        new_spline_features = self._create_bivariate_spline_features(
            new_data['temperature'].values,
            new_data['mosquito_abundance'].values
        )
        
        # Manually compute predictions using posterior samples
        intercept_samples = self.trace.posterior['intercept'].values
        spline_coeff_samples = self.trace.posterior['spline_coeffs'].values
        rainfall_coeff_samples = self.trace.posterior['rainfall_coeff'].values
        
        n_chains, n_draws = intercept_samples.shape[:2]
        n_obs = len(new_data)
        pred_samples = np.zeros((n_chains, n_draws, n_obs))
        
        for chain in range(n_chains):
            for draw in range(n_draws):
                linear_pred = (intercept_samples[chain, draw] + 
                              np.dot(new_spline_features, spline_coeff_samples[chain, draw]) +
                              rainfall_coeff_samples[chain, draw] * new_data['rainfall'].values)
                pred_samples[chain, draw, :] = np.exp(linear_pred)
        
        # Extract predictions
        pred_mean = pred_samples.mean(axis=(0, 1))
        
        if include_uncertainty:
            pred_lower = np.percentile(pred_samples, 5, axis=(0, 1))
            pred_upper = np.percentile(pred_samples, 95, axis=(0, 1))
            
            return {
                'mean': pred_mean,
                'lower_90': pred_lower,
                'upper_90': pred_upper,
                'samples': pred_samples
            }
        else:
            return {'mean': pred_mean}
    
    def get_model_diagnostics(self):
        """Get model diagnostics and fit statistics."""
        if self.trace is None:
            raise ValueError("Model must be fitted first")
        
        # Convergence diagnostics
        summary = az.summary(self.trace)
        
        # WAIC for model comparison (handle case where log_likelihood not available)
        try:
            waic = az.waic(self.trace)
        except TypeError:
            waic = None
        
        # Effective sample size
        ess = az.ess(self.trace)
        
        # R-hat convergence diagnostic
        rhat = az.rhat(self.trace)
        
        return {
            'summary': summary,
            'waic': waic,
            'ess': ess,
            'rhat': rhat
        }
    
    def plot_diagnostics(self, save_path=None):
        """Plot model diagnostics."""
        if self.trace is None:
            raise ValueError("Model must be fitted first")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Trace plots
        az.plot_trace(self.trace, var_names=['intercept', 'rainfall_coeff'], 
                     axes=axes[:2, :])
        
        plt.suptitle('Baseline Model Diagnostics', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_predictions(self, data, predictions, save_path=None):
        """Plot model predictions vs observed data."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Time series plot
        axes[0, 0].plot(data.index, data['dengue_cases'], 'k-', alpha=0.7, label='Observed')
        axes[0, 0].plot(data.index, predictions['mean'], 'r-', alpha=0.8, label='Predicted (mean)')
        if 'lower_90' in predictions:
            axes[0, 0].fill_between(data.index, predictions['lower_90'], predictions['upper_90'],
                                   alpha=0.3, color='red', label='90% CI')
        axes[0, 0].set_title('Dengue Cases: Observed vs Predicted')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Cases')
        axes[0, 0].legend()
        
        # Scatter plot: predicted vs observed
        axes[0, 1].scatter(data['dengue_cases'], predictions['mean'], alpha=0.6)
        min_val = min(data['dengue_cases'].min(), predictions['mean'].min())
        max_val = max(data['dengue_cases'].max(), predictions['mean'].max())
        axes[0, 1].plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5)
        axes[0, 1].set_xlabel('Observed Cases')
        axes[0, 1].set_ylabel('Predicted Cases')
        axes[0, 1].set_title('Predicted vs Observed')
        
        # Residuals vs predicted
        residuals = data['dengue_cases'] - predictions['mean']
        axes[1, 0].scatter(predictions['mean'], residuals, alpha=0.6)
        axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[1, 0].set_xlabel('Predicted Cases')
        axes[1, 0].set_ylabel('Residuals')
        axes[1, 0].set_title('Residuals vs Predicted')
        
        # Residuals histogram
        axes[1, 1].hist(residuals, bins=20, alpha=0.7, edgecolor='black')
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Residual Distribution')
        
        plt.suptitle('Baseline Model Predictions (Poor Fitting)', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


def demonstrate_baseline_model():
    """Demonstrate the baseline model with poor fitting."""
    # Load synthetic data
    print("Loading synthetic dengue data...")
    data = pd.read_csv("/home/runner/work/google-colab/google-colab/synthetic_dengue_data.csv")
    
    # Split data for training and testing
    train_size = int(0.8 * len(data))
    train_data = data[:train_size].copy()
    test_data = data[train_size:].copy()
    
    print(f"Training on {len(train_data)} weeks, testing on {len(test_data)} weeks")
    
    # Fit baseline model
    print("\nFitting baseline Bayesian model with bivariate splines...")
    baseline_model = BaselineBayesianDengueModel(n_knots_temp=4, n_knots_mosquito=4)
    
    # Use fewer draws for demonstration
    baseline_model.fit(train_data, draws=500, tune=250)
    
    # Get diagnostics
    print("\nModel diagnostics:")
    diagnostics = baseline_model.get_model_diagnostics()
    print(f"WAIC: {diagnostics['waic'].waic if diagnostics['waic'] else 'Not available':.2f}")
    print(f"Mean R-hat: {diagnostics['rhat'].mean():.3f}")
    
    # Make predictions on test set
    print("\nMaking predictions...")
    test_predictions = baseline_model.predict(test_data)
    
    # Calculate performance metrics
    mae = np.mean(np.abs(test_data['dengue_cases'] - test_predictions['mean']))
    rmse = np.sqrt(np.mean((test_data['dengue_cases'] - test_predictions['mean'])**2))
    
    print(f"Test MAE: {mae:.2f}")
    print(f"Test RMSE: {rmse:.2f}")
    
    # Save plots
    baseline_model.plot_diagnostics('/home/runner/work/google-colab/google-colab/baseline_diagnostics.png')
    baseline_model.plot_predictions(test_data, test_predictions, 
                                  '/home/runner/work/google-colab/google-colab/baseline_predictions.png')
    
    print("\nBaseline model demonstration complete.")
    print("Note: This model shows poor fitting due to rigid bivariate splines and other limitations.")
    
    return baseline_model, test_predictions, diagnostics


if __name__ == "__main__":
    demonstrate_baseline_model()