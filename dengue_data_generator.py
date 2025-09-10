"""
Synthetic dengue outbreak data generator for testing Bayesian models.

This module generates realistic synthetic data for dengue outbreaks including:
- Weather data (temperature, humidity, rainfall)
- Mosquito abundance data
- Disease case counts with temporal autocorrelation
"""

import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime, timedelta


class DengueDataGenerator:
    """Generate synthetic dengue outbreak data for model testing."""
    
    def __init__(self, start_date="2020-01-01", n_weeks=104, seed=42):
        """
        Initialize the data generator.
        
        Parameters:
        -----------
        start_date : str
            Start date for the time series
        n_weeks : int
            Number of weeks to generate data for (default 2 years)
        seed : int
            Random seed for reproducibility
        """
        self.start_date = pd.to_datetime(start_date)
        self.n_weeks = n_weeks
        self.seed = seed
        np.random.seed(seed)
        
    def generate_weather_data(self):
        """Generate realistic weather time series data."""
        # Create time index
        dates = pd.date_range(start=self.start_date, periods=self.n_weeks, freq='W')
        
        # Generate seasonal temperature pattern (°C)
        t = np.arange(self.n_weeks)
        seasonal_temp = 25 + 5 * np.sin(2 * np.pi * t / 52.0)  # Annual cycle
        temp_noise = np.random.normal(0, 2, self.n_weeks)
        temperature = seasonal_temp + temp_noise
        
        # Generate humidity (%) - inversely correlated with temperature
        seasonal_humidity = 75 - 10 * np.sin(2 * np.pi * t / 52.0)
        humidity_noise = np.random.normal(0, 5, self.n_weeks)
        humidity = np.clip(seasonal_humidity + humidity_noise, 40, 95)
        
        # Generate rainfall (mm/week) - seasonal pattern with random spikes
        seasonal_rain = 20 + 15 * np.sin(2 * np.pi * (t - 13) / 52.0)  # Peak in rainy season
        rain_spikes = np.random.exponential(10, self.n_weeks)
        rainfall = np.maximum(seasonal_rain, rain_spikes)
        
        return pd.DataFrame({
            'date': dates,
            'week': range(1, self.n_weeks + 1),
            'temperature': temperature,
            'humidity': humidity,
            'rainfall': rainfall
        })
    
    def generate_mosquito_data(self, weather_df):
        """Generate mosquito abundance based on weather conditions."""
        # Mosquito abundance depends on temperature (optimal ~28°C) and rainfall (breeding sites)
        temp_effect = np.exp(-0.01 * (weather_df['temperature'] - 28)**2)
        
        # Rainfall creates breeding sites with lag
        rain_lag = np.convolve(weather_df['rainfall'], [0.1, 0.3, 0.4, 0.2], mode='same')
        rain_effect = 1 + 0.02 * rain_lag
        
        # Base mosquito abundance with seasonal pattern
        t = np.arange(self.n_weeks)
        base_mosquito = 50 + 30 * np.sin(2 * np.pi * t / 52.0)
        
        # Combined effects with noise
        mosquito_abundance = base_mosquito * temp_effect * rain_effect
        mosquito_noise = np.random.normal(0, 5, self.n_weeks)
        mosquito_abundance = np.maximum(mosquito_abundance + mosquito_noise, 5)
        
        return mosquito_abundance
    
    def generate_dengue_cases(self, weather_df, mosquito_abundance):
        """Generate dengue cases with temporal autocorrelation."""
        n_weeks = len(weather_df)
        
        # Environmental transmission risk
        temp_risk = 1 / (1 + np.exp(-0.5 * (weather_df['temperature'] - 26)))
        mosquito_risk = np.log1p(mosquito_abundance / 50)
        
        # Baseline transmission intensity
        base_intensity = 0.5 + 0.3 * temp_risk * mosquito_risk
        
        # Add temporal autocorrelation (epidemic dynamics)
        cases = np.zeros(n_weeks)
        cases[0] = np.random.poisson(base_intensity[0] * 100)
        
        for t in range(1, n_weeks):
            # Autoregressive component (disease spread)
            ar_component = 0.7 * np.log1p(cases[t-1]) if cases[t-1] > 0 else 0
            
            # Current week transmission potential
            current_intensity = base_intensity[t] + 0.1 * ar_component
            
            # Add seasonal reporting patterns and random noise
            seasonal_reporting = 1 + 0.2 * np.sin(2 * np.pi * t / 52.0)
            
            # Generate cases with overdispersion
            lambda_t = current_intensity * 100 * seasonal_reporting
            cases[t] = np.random.negative_binomial(max(1, int(lambda_t)), 0.3)
        
        return cases.astype(int)
    
    def generate_dataset(self):
        """Generate complete synthetic dengue dataset."""
        # Generate weather data
        weather_df = self.generate_weather_data()
        
        # Generate mosquito data
        mosquito_abundance = self.generate_mosquito_data(weather_df)
        weather_df['mosquito_abundance'] = mosquito_abundance
        
        # Generate dengue cases
        dengue_cases = self.generate_dengue_cases(weather_df, mosquito_abundance)
        weather_df['dengue_cases'] = dengue_cases
        
        # Add time indices for modeling
        weather_df['time_index'] = range(len(weather_df))
        weather_df['month'] = weather_df['date'].dt.month
        weather_df['year'] = weather_df['date'].dt.year
        
        return weather_df
    
    def add_observation_noise(self, data, noise_level=0.1):
        """Add realistic observation noise to the data."""
        noisy_data = data.copy()
        
        # Add measurement error to weather variables
        noisy_data['temperature'] += np.random.normal(0, noise_level * 2, len(data))
        noisy_data['humidity'] += np.random.normal(0, noise_level * 5, len(data))
        noisy_data['rainfall'] += np.random.normal(0, noise_level * 3, len(data))
        
        # Add counting error to mosquito and case data
        mosquito_error = np.random.normal(1, noise_level, len(data))
        noisy_data['mosquito_abundance'] *= mosquito_error
        noisy_data['mosquito_abundance'] = np.maximum(noisy_data['mosquito_abundance'], 1)
        
        # Dengue cases already have Poisson/negative binomial noise built in
        
        return noisy_data


def create_sample_dataset(n_weeks=104, seed=42, with_noise=True):
    """
    Convenience function to create a sample dataset.
    
    Parameters:
    -----------
    n_weeks : int
        Number of weeks of data to generate
    seed : int
        Random seed for reproducibility
    with_noise : bool
        Whether to add observation noise
        
    Returns:
    --------
    pd.DataFrame
        Generated dengue outbreak dataset
    """
    generator = DengueDataGenerator(n_weeks=n_weeks, seed=seed)
    data = generator.generate_dataset()
    
    if with_noise:
        data = generator.add_observation_noise(data)
    
    return data


if __name__ == "__main__":
    # Generate and save sample data
    print("Generating synthetic dengue outbreak data...")
    data = create_sample_dataset(n_weeks=104)
    
    print(f"Generated {len(data)} weeks of data")
    print(f"Date range: {data['date'].min()} to {data['date'].max()}")
    print(f"Total dengue cases: {data['dengue_cases'].sum()}")
    print(f"Temperature range: {data['temperature'].min():.1f}°C to {data['temperature'].max():.1f}°C")
    print(f"Mosquito abundance range: {data['mosquito_abundance'].min():.1f} to {data['mosquito_abundance'].max():.1f}")
    
    # Save to CSV
    data.to_csv("/home/runner/work/google-colab/google-colab/synthetic_dengue_data.csv", index=False)
    print("\nData saved to synthetic_dengue_data.csv")
    
    print("\nFirst few rows:")
    print(data.head())