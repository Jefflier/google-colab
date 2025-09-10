"""
Improved Bayesian dengue model (Version 2) - Simplified and optimized.

This version addresses the complexity issues while maintaining the key improvements:
1. Direct temperature effects with flexible relationships
2. Mosquito abundance as direct predictor  
3. Temporal autocorrelation
4. Better likelihood function
5. More informative priors
6. Improved sampling
"""

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import pytensor.tensor as pt
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


class ImprovedBayesianDengueModelV2:
    """Simplified improved Bayesian model for dengue prediction."""
    
    def __init__(self, use_ar=True, use_interaction=True):
        """
        Initialize improved model.
        
        Parameters:
        -----------
        use_ar : bool
            Whether to include autoregressive components
        use_interaction : bool
            Whether to include temperature-mosquito interaction
        """
        self.use_ar = use_ar
        self.use_interaction = use_interaction
        self.model = None
        self.trace = None
        self.scalers = {}
        
    def _prepare_features(self, data, fit_scalers=True):
        """Prepare standardized features."""
        features = {}
        
        # Standardize key variables
        variables = ['temperature', 'mosquito_abundance', 'humidity', 'rainfall']
        
        for var in variables:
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
        time_index = data['time_index'].values
        features['sin_annual'] = np.sin(2 * np.pi * time_index / 52)
        features['cos_annual'] = np.cos(2 * np.pi * time_index / 52)
        features['sin_biannual'] = np.sin(4 * np.pi * time_index / 52)
        features['cos_biannual'] = np.cos(4 * np.pi * time_index / 52)
        
        # Lagged cases for AR component
        if self.use_ar:
            features['lag1_log_cases'] = np.concatenate([[0], np.log1p(data['dengue_cases'].values[:-1])])
            if len(data) > 2:
                features['lag2_log_cases'] = np.concatenate([[0, 0], np.log1p(data['dengue_cases'].values[:-2])])
            else:
                features['lag2_log_cases'] = np.zeros(len(data))
        
        return features
    
    def fit(self, data, draws=1000, tune=500, target_accept=0.9, chains=2):
        """
        Fit the improved Bayesian model.
        
        Parameters:
        -----------
        data : pd.DataFrame
            Dataset with required columns
        draws : int
            Number of MCMC draws
        tune : int
            Number of tuning steps
        target_accept : float
            Target acceptance rate for NUTS sampler
        chains : int
            Number of MCMC chains
        """
        # Prepare features
        features = self._prepare_features(data, fit_scalers=True)
        dengue_cases = data['dengue_cases'].values
        
        with pm.Model() as model:
            # More informative priors based on data
            log_mean_cases = np.log(np.mean(dengue_cases) + 1)
            intercept = pm.Normal('intercept', mu=log_mean_cases, sigma=0.5)
            
            # Direct temperature effect with smooth prior
            temp_coeff = pm.Normal('temp_coeff', mu=0, sigma=0.5)
            temp_effect = temp_coeff * features['temperature']
            
            # Non-linear temperature effect (quadratic)
            temp_sq_coeff = pm.Normal('temp_sq_coeff', mu=0, sigma=0.25)
            temp_sq_effect = temp_sq_coeff * features['temperature']**2
            
            # Direct mosquito effect (log relationship)
            mosquito_coeff = pm.Normal('mosquito_coeff', mu=0.5, sigma=0.3)  # Positive prior (mosquitoes increase risk)
            mosquito_effect = mosquito_coeff * features['mosquito_abundance']
            
            # Weather effects with domain knowledge priors
            humidity_coeff = pm.Normal('humidity_coeff', mu=0.2, sigma=0.3)  # Slightly positive
            rainfall_coeff = pm.Normal('rainfall_coeff', mu=0.1, sigma=0.3)  # Slightly positive
            
            # Seasonal effects
            seasonal_coeffs = pm.Normal('seasonal_coeffs', mu=0, sigma=0.3, shape=4)
            seasonal_effect = (seasonal_coeffs[0] * features['sin_annual'] +
                             seasonal_coeffs[1] * features['cos_annual'] +
                             seasonal_coeffs[2] * features['sin_biannual'] +
                             seasonal_coeffs[3] * features['cos_biannual'])
            
            # Autoregressive components (key improvement)
            ar_effect = 0
            if self.use_ar:
                ar1_coeff = pm.Normal('ar1_coeff', mu=0.3, sigma=0.2)  # Moderate persistence
                ar_effect += ar1_coeff * features['lag1_log_cases']
                
                if len(data) > 2:
                    ar2_coeff = pm.Normal('ar2_coeff', mu=0.1, sigma=0.15)  # Weaker second lag
                    ar_effect += ar2_coeff * features['lag2_log_cases']
            
            # Temperature-mosquito interaction (key improvement over bivariate splines)
            interaction_effect = 0
            if self.use_interaction:
                interaction_coeff = pm.Normal('interaction_coeff', mu=0, sigma=0.2)
                interaction_effect = interaction_coeff * features['temperature'] * features['mosquito_abundance']
            
            # Combined linear predictor
            mu = (intercept + 
                  temp_effect + temp_sq_effect +
                  mosquito_effect + 
                  humidity_coeff * features['humidity'] +
                  rainfall_coeff * features['rainfall'] + 
                  seasonal_effect + 
                  ar_effect +
                  interaction_effect)
            
            # Better likelihood: Negative binomial for overdispersion (key improvement)
            alpha = pm.Exponential('alpha', lam=0.5)  # Overdispersion parameter
            
            mu_exp = pm.math.exp(mu)
            likelihood = pm.NegativeBinomial('likelihood', 
                                           mu=mu_exp, 
                                           alpha=alpha, 
                                           observed=dengue_cases)
            
            # Improved sampling (key improvement)
            self.trace = pm.sample(
                draws=draws, 
                tune=tune, 
                target_accept=target_accept,
                chains=chains,
                return_inferencedata=True,
                init='adapt_diag',
                random_seed=42,
                progressbar=True
            )
        
        self.model = model
        self.features = features
        
        return self
    
    def predict(self, new_data, include_uncertainty=True):
        """Make predictions on new data."""
        if self.trace is None:
            raise ValueError("Model must be fitted before making predictions")
        
        # Prepare new data features
        new_features = self._prepare_features(new_data, fit_scalers=False)
        
        # Extract posterior samples
        posterior = self.trace.posterior
        n_chains, n_draws = posterior['intercept'].shape
        n_obs = len(new_data)
        
        pred_samples = np.zeros((n_chains, n_draws, n_obs))
        
        for chain in range(n_chains):
            for draw in range(n_draws):
                # Compute linear predictor
                intercept = posterior['intercept'][chain, draw].values
                
                # Temperature effects
                temp_effect = (posterior['temp_coeff'][chain, draw].values * new_features['temperature'] +
                              posterior['temp_sq_coeff'][chain, draw].values * new_features['temperature']**2)
                
                # Mosquito effect
                mosquito_effect = posterior['mosquito_coeff'][chain, draw].values * new_features['mosquito_abundance']
                
                # Weather effects
                humidity_effect = posterior['humidity_coeff'][chain, draw].values * new_features['humidity']
                rainfall_effect = posterior['rainfall_coeff'][chain, draw].values * new_features['rainfall']
                
                # Seasonal effects
                seasonal_coeffs = posterior['seasonal_coeffs'][chain, draw].values
                seasonal_effect = (seasonal_coeffs[0] * new_features['sin_annual'] +
                                 seasonal_coeffs[1] * new_features['cos_annual'] +
                                 seasonal_coeffs[2] * new_features['sin_biannual'] +
                                 seasonal_coeffs[3] * new_features['cos_biannual'])
                
                # AR effects (only if available)
                ar_effect = 0
                if self.use_ar and 'ar1_coeff' in posterior:
                    ar_effect += posterior['ar1_coeff'][chain, draw].values * new_features['lag1_log_cases']
                    if 'ar2_coeff' in posterior:
                        ar_effect += posterior['ar2_coeff'][chain, draw].values * new_features['lag2_log_cases']
                
                # Interaction effect
                interaction_effect = 0
                if self.use_interaction and 'interaction_coeff' in posterior:
                    interaction_effect = (posterior['interaction_coeff'][chain, draw].values * 
                                        new_features['temperature'] * new_features['mosquito_abundance'])
                
                # Combined prediction
                linear_pred = (intercept + temp_effect + mosquito_effect + 
                             humidity_effect + rainfall_effect + seasonal_effect + 
                             ar_effect + interaction_effect)
                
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
    
    def get_model_summary(self):
        """Get model summary and diagnostics."""
        if self.trace is None:
            raise ValueError("Model must be fitted first")
        
        summary = az.summary(self.trace)
        
        try:
            waic = az.waic(self.trace)
        except:
            waic = None
        
        rhat = az.rhat(self.trace)
        ess = az.ess(self.trace)
        
        return {
            'summary': summary,
            'waic': waic,
            'rhat': rhat,
            'ess': ess,
            'mean_rhat': float(rhat.to_array().mean()),
            'min_ess': float(ess.to_array().min())
        }
    
    def plot_parameter_effects(self, save_path=None):
        """Plot posterior distributions of key parameters."""
        if self.trace is None:
            raise ValueError("Model must be fitted first")
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Key parameter posteriors
        param_names = ['temp_coeff', 'mosquito_coeff', 'humidity_coeff', 
                      'rainfall_coeff', 'interaction_coeff']
        param_titles = ['Temperature Effect', 'Mosquito Effect', 'Humidity Effect',
                       'Rainfall Effect', 'Temperature×Mosquito']
        
        for i, (param, title) in enumerate(zip(param_names[:5], param_titles)):
            row, col = i // 3, i % 3
            if param in self.trace.posterior:
                param_samples = self.trace.posterior[param].values.flatten()
                axes[row, col].hist(param_samples, bins=30, alpha=0.7, density=True, color='blue')
                axes[row, col].axvline(param_samples.mean(), color='red', linestyle='--', 
                                     label=f'Mean: {param_samples.mean():.3f}')
                axes[row, col].set_xlabel('Parameter Value')
                axes[row, col].set_ylabel('Density')
                axes[row, col].set_title(title)
                axes[row, col].legend()
                axes[row, col].grid(True, alpha=0.3)
            else:
                axes[row, col].text(0.5, 0.5, f'{param}\\nnot available', 
                                   ha='center', va='center', transform=axes[row, col].transAxes)
                axes[row, col].set_title(title)
        
        # AR coefficients in last subplot
        if self.use_ar and 'ar1_coeff' in self.trace.posterior:
            ar1_samples = self.trace.posterior['ar1_coeff'].values.flatten()
            axes[1, 2].hist(ar1_samples, bins=30, alpha=0.7, density=True, color='green')
            axes[1, 2].axvline(ar1_samples.mean(), color='red', linestyle='--', 
                              label=f'Mean: {ar1_samples.mean():.3f}')
            axes[1, 2].set_xlabel('Parameter Value')
            axes[1, 2].set_ylabel('Density')
            axes[1, 2].set_title('AR(1) Coefficient')
            axes[1, 2].legend()
            axes[1, 2].grid(True, alpha=0.3)
        else:
            axes[1, 2].text(0.5, 0.5, 'AR coefficient\\nnot available', 
                           ha='center', va='center', transform=axes[1, 2].transAxes)
            axes[1, 2].set_title('AR(1) Coefficient')
        
        plt.suptitle('Improved Bayesian Model: Parameter Posteriors', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


def test_improved_model_v2():
    """Test the improved model to ensure it outperforms baseline."""
    import pandas as pd
    from baseline_bayesian_model import BaselineBayesianDengueModel
    from gam_dengue_model import SimpleGAMModel
    
    print("=== Testing Improved Bayesian Model V2 ===")
    
    # Load data
    data = pd.read_csv("/home/runner/work/google-colab/google-colab/synthetic_dengue_data.csv")
    
    # Split data
    train_size = int(0.8 * len(data))
    train_data = data[:train_size].copy()
    test_data = data[train_size:].copy()
    
    print(f"Training: {len(train_data)} weeks, Testing: {len(test_data)} weeks")
    
    # Test baseline model
    print("\n1. Baseline Model (Bivariate Splines)")
    baseline_model = BaselineBayesianDengueModel(n_knots_temp=3, n_knots_mosquito=3)
    baseline_model.fit(train_data, draws=200, tune=100)
    baseline_pred = baseline_model.predict(test_data, include_uncertainty=False)
    baseline_mae = np.mean(np.abs(test_data['dengue_cases'] - baseline_pred['mean']))
    print(f"Baseline MAE: {baseline_mae:.2f}")
    
    # Test improved model V2
    print("\n2. Improved Model V2 (Enhanced Relationships)")
    improved_model = ImprovedBayesianDengueModelV2(use_ar=True, use_interaction=True)
    improved_model.fit(train_data, draws=300, tune=150, chains=2)
    improved_pred = improved_model.predict(test_data, include_uncertainty=False)
    improved_mae = np.mean(np.abs(test_data['dengue_cases'] - improved_pred['mean']))
    print(f"Improved V2 MAE: {improved_mae:.2f}")
    
    # Test GAM for reference
    print("\n3. GAM Model (Reference)")
    gam_model = SimpleGAMModel()
    gam_model.fit(train_data)
    gam_pred = gam_model.predict(test_data)
    gam_mae = np.mean(np.abs(test_data['dengue_cases'] - gam_pred))
    print(f"GAM MAE: {gam_mae:.2f}")
    
    # Summary
    print("\n=== RESULTS SUMMARY ===")
    improvement = ((baseline_mae - improved_mae) / baseline_mae) * 100
    print(f"Improved Model V2 vs Baseline:")
    print(f"  MAE improvement: {improvement:.1f}%")
    print(f"  {'✓' if improved_mae < baseline_mae else '✗'} Improved model performs better")
    
    # Get model diagnostics
    diagnostics = improved_model.get_model_summary()
    print(f"\nModel Quality:")
    print(f"  Mean R-hat: {diagnostics['mean_rhat']:.3f} ({'✓' if diagnostics['mean_rhat'] < 1.1 else '✗'})")
    print(f"  Min ESS: {diagnostics['min_ess']:.0f} ({'✓' if diagnostics['min_ess'] > 100 else '✗'})")
    
    # Plot effects
    improved_model.plot_parameter_effects('/home/runner/work/google-colab/google-colab/improved_v2_effects.png')
    print("\nParameter effects plot saved to improved_v2_effects.png")
    
    return baseline_mae, improved_mae, gam_mae


if __name__ == "__main__":
    test_improved_model_v2()