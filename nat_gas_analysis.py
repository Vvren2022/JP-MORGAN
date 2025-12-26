"""
Natural Gas Price Analysis and Prediction
==========================================
This script analyzes historical natural gas prices and provides price estimates
for any date, including extrapolation for one year into the future.

Author: Quantitative Research Team
Date: December 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from scipy.interpolate import interp1d
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import warnings
warnings.filterwarnings('ignore')


class NaturalGasPriceEstimator:
    """
    A class to analyze natural gas prices and estimate prices for any date.
    Includes historical interpolation and future extrapolation capabilities.
    """
    
    def __init__(self, csv_path):
        """
        Initialize the estimator with historical price data.
        
        Parameters:
        -----------
        csv_path : str
            Path to the CSV file containing dates and prices
        """
        self.df = self._load_data(csv_path)
        self.min_date = self.df['Date'].min()
        self.max_date = self.df['Date'].max()
        self._fit_models()
    
    def _load_data(self, csv_path):
        """Load and preprocess the natural gas price data."""
        df = pd.read_csv(csv_path)
        
        # Convert dates to datetime
        df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%y')
        
        # Convert prices from scientific notation
        df['Price'] = df['Price'].astype(float)
        
        # Sort by date
        df = df.sort_values('Date').reset_index(drop=True)
        
        # Add time-based features for analysis
        df['Month'] = df['Date'].dt.month
        df['Year'] = df['Date'].dt.year
        df['Days_Since_Start'] = (df['Date'] - df['Date'].min()).dt.days
        
        return df[['Date', 'Price', 'Month', 'Year', 'Days_Since_Start']]
    
    def _fit_models(self):
        """Fit interpolation and extrapolation models."""
        # For historical data: use cubic spline interpolation
        self.interpolator = interp1d(
            self.df['Days_Since_Start'], 
            self.df['Price'],
            kind='cubic',
            fill_value='extrapolate'
        )
        
        # For extrapolation: fit a polynomial regression with seasonal component
        X = self.df['Days_Since_Start'].values.reshape(-1, 1)
        y = self.df['Price'].values
        
        # Add polynomial features for trend
        self.poly_features = PolynomialFeatures(degree=2)
        X_poly = self.poly_features.fit_transform(X)
        
        # Add seasonal features (sine and cosine for monthly cycles)
        months = self.df['Month'].values
        seasonal_sin = np.sin(2 * np.pi * months / 12).reshape(-1, 1)
        seasonal_cos = np.cos(2 * np.pi * months / 12).reshape(-1, 1)
        
        X_combined = np.hstack([X_poly, seasonal_sin, seasonal_cos])
        
        # Fit the model
        self.model = LinearRegression()
        self.model.fit(X_combined, y)
        
    def estimate_price(self, date_input):
        """
        Estimate the natural gas price for a given date.
        
        Parameters:
        -----------
        date_input : str or datetime
            Date for which to estimate the price (format: 'YYYY-MM-DD' or datetime object)
        
        Returns:
        --------
        float
            Estimated price for the given date
        """
        # Convert input to datetime if it's a string
        if isinstance(date_input, str):
            target_date = pd.to_datetime(date_input)
        else:
            target_date = date_input
        
        # Calculate days since start
        days_since_start = (target_date - self.min_date).days
        
        # Determine if we're interpolating (historical) or extrapolating (future)
        if target_date <= self.max_date:
            # Historical data: use interpolation
            price = float(self.interpolator(days_since_start))
        else:
            # Future data: use the trained model
            X_pred = np.array([[days_since_start]])
            X_poly = self.poly_features.transform(X_pred)
            
            # Add seasonal component
            month = target_date.month
            seasonal_sin = np.sin(2 * np.pi * month / 12).reshape(-1, 1)
            seasonal_cos = np.cos(2 * np.pi * month / 12).reshape(-1, 1)
            
            X_combined = np.hstack([X_poly, seasonal_sin, seasonal_cos])
            price = float(self.model.predict(X_combined)[0])
        
        return round(price, 2)
    
    def visualize_data(self, save_path='nat_gas_visualization.png'):
        """
        Create comprehensive visualizations of the natural gas price data.
        
        Parameters:
        -----------
        save_path : str
            Path to save the visualization
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Natural Gas Price Analysis', fontsize=16, fontweight='bold')
        
        # 1. Historical prices with trend
        ax1 = axes[0, 0]
        ax1.plot(self.df['Date'], self.df['Price'], 'o-', linewidth=2, markersize=6, 
                color='#2E86AB', label='Historical Prices')
        ax1.set_xlabel('Date', fontsize=11)
        ax1.set_ylabel('Price ($/MMBtu)', fontsize=11)
        ax1.set_title('Historical Natural Gas Prices (Oct 2020 - Sep 2024)', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        
        # 2. Seasonal pattern
        ax2 = axes[0, 1]
        monthly_avg = self.df.groupby('Month')['Price'].mean()
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        ax2.bar(range(1, 13), monthly_avg, color='#A23B72', alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Month', fontsize=11)
        ax2.set_ylabel('Average Price ($/MMBtu)', fontsize=11)
        ax2.set_title('Average Price by Month (Seasonal Pattern)', fontsize=12, fontweight='bold')
        ax2.set_xticks(range(1, 13))
        ax2.set_xticklabels(months, rotation=45)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 3. Year-over-year comparison
        ax3 = axes[1, 0]
        for year in self.df['Year'].unique():
            year_data = self.df[self.df['Year'] == year]
            ax3.plot(year_data['Month'], year_data['Price'], 'o-', 
                    linewidth=2, markersize=6, label=f'{year}')
        ax3.set_xlabel('Month', fontsize=11)
        ax3.set_ylabel('Price ($/MMBtu)', fontsize=11)
        ax3.set_title('Year-over-Year Price Comparison', fontsize=12, fontweight='bold')
        ax3.set_xticks(range(1, 13))
        ax3.set_xticklabels(months, rotation=45)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Future extrapolation
        ax4 = axes[1, 1]
        
        # Historical data
        ax4.plot(self.df['Date'], self.df['Price'], 'o-', linewidth=2, 
                markersize=6, color='#2E86AB', label='Historical Data')
        
        # Generate future dates (1 year ahead)
        future_dates = pd.date_range(
            start=self.max_date + timedelta(days=30),
            end=self.max_date + timedelta(days=365),
            freq='MS'  # Month start
        )
        
        # Predict future prices
        future_prices = [self.estimate_price(date) for date in future_dates]
        
        ax4.plot(future_dates, future_prices, 's--', linewidth=2, 
                markersize=6, color='#F18F01', label='Extrapolated Prices')
        ax4.axvline(x=self.max_date, color='red', linestyle=':', 
                   linewidth=2, label='Last Historical Date')
        ax4.set_xlabel('Date', fontsize=11)
        ax4.set_ylabel('Price ($/MMBtu)', fontsize=11)
        ax4.set_title('Price Forecast (1 Year Ahead)', fontsize=12, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualization saved to: {save_path}")
        return fig
    
    def generate_report(self):
        """Generate a statistical report of the price data."""
        print("\n" + "="*70)
        print("NATURAL GAS PRICE ANALYSIS REPORT")
        print("="*70)
        
        print(f"\nData Range: {self.min_date.strftime('%Y-%m-%d')} to {self.max_date.strftime('%Y-%m-%d')}")
        print(f"Total Observations: {len(self.df)}")
        
        print("\n--- Price Statistics ---")
        print(f"Mean Price: ${self.df['Price'].mean():.2f}/MMBtu")
        print(f"Median Price: ${self.df['Price'].median():.2f}/MMBtu")
        print(f"Std Deviation: ${self.df['Price'].std():.2f}/MMBtu")
        print(f"Min Price: ${self.df['Price'].min():.2f}/MMBtu ({self.df.loc[self.df['Price'].idxmin(), 'Date'].strftime('%Y-%m-%d')})")
        print(f"Max Price: ${self.df['Price'].max():.2f}/MMBtu ({self.df.loc[self.df['Price'].idxmax(), 'Date'].strftime('%Y-%m-%d')})")
        
        print("\n--- Seasonal Analysis ---")
        monthly_avg = self.df.groupby('Month')['Price'].mean()
        highest_month = monthly_avg.idxmax()
        lowest_month = monthly_avg.idxmin()
        month_names = {1: 'January', 2: 'February', 3: 'March', 4: 'April', 
                      5: 'May', 6: 'June', 7: 'July', 8: 'August', 
                      9: 'September', 10: 'October', 11: 'November', 12: 'December'}
        print(f"Highest Average Price Month: {month_names[highest_month]} (${monthly_avg[highest_month]:.2f}/MMBtu)")
        print(f"Lowest Average Price Month: {month_names[lowest_month]} (${monthly_avg[lowest_month]:.2f}/MMBtu)")
        
        print("\n--- Price Trend ---")
        first_half_avg = self.df[self.df['Days_Since_Start'] < self.df['Days_Since_Start'].median()]['Price'].mean()
        second_half_avg = self.df[self.df['Days_Since_Start'] >= self.df['Days_Since_Start'].median()]['Price'].mean()
        trend = "increasing" if second_half_avg > first_half_avg else "decreasing"
        print(f"Overall Trend: {trend.capitalize()}")
        print(f"First Half Average: ${first_half_avg:.2f}/MMBtu")
        print(f"Second Half Average: ${second_half_avg:.2f}/MMBtu")
        print(f"Change: ${second_half_avg - first_half_avg:+.2f}/MMBtu ({((second_half_avg/first_half_avg - 1) * 100):+.1f}%)")
        
        print("\n" + "="*70)


def main():
    """
    Main function to demonstrate the Natural Gas Price Estimator.
    """
    print("\n" + "="*70)
    print("NATURAL GAS PRICE ESTIMATION SYSTEM")
    print("="*70 + "\n")
    
    # Initialize the estimator
    estimator = NaturalGasPriceEstimator('data/Nat_Gas.csv')
 
    # Generate statistical report
    estimator.generate_report()
    
    # Create visualizations
    print("\nGenerating visualizations...")
    estimator.visualize_data('C:\\utube project\\JP MORGAN\\outputs\\nat_gas_visualization.png')
    
    # Example price estimates
    print("\n" + "="*70)
    print("EXAMPLE PRICE ESTIMATES")
    print("="*70)
    
    test_dates = [
        '2021-06-15',  # Historical (mid-period)
        '2023-12-31',  # Historical (recent)
        '2024-09-30',  # Last known date
        '2024-12-31',  # Near future
        '2025-06-30',  # Mid-future
        '2025-09-30',  # One year ahead
    ]
    
    print("\n{:<20} {:<15} {:<10}".format("Date", "Estimated Price", "Type"))
    print("-" * 50)
    
    for date_str in test_dates:
        date = pd.to_datetime(date_str)
        price = estimator.estimate_price(date_str)
        date_type = "Historical" if date <= estimator.max_date else "Forecast"
        print(f"{date_str:<20} ${price:<14.2f} {date_type:<10}")
    
    print("\n" + "="*70)
    print("INTERACTIVE FUNCTION AVAILABLE")
    print("="*70)
    print("\nYou can now use the estimator.estimate_price() function with any date!")
    print("Example: estimator.estimate_price('2025-03-15')")
    print("\nNote: Dates before Oct 2020 or after Sep 2025 may have reduced accuracy.")
    print("="*70 + "\n")
    
    return estimator


if __name__ == "__main__":
    # Run the main analysis
    estimator = main()
    
    # Keep the estimator object available for interactive use
    print("\n✓ Analysis complete! The 'estimator' object is ready for use.")
    print("✓ Visualization saved successfully.")
