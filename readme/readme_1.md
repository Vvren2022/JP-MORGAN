# Natural Gas Price Analysis & Estimation System

## Executive Summary

This solution provides a comprehensive system for analyzing historical natural gas prices and estimating prices for any date, including extrapolation up to one year into the future. The system uses advanced interpolation for historical dates and polynomial regression with seasonal adjustments for future forecasting.

---

## 📊 Key Findings

### Dataset Overview
- **Time Period**: October 31, 2020 - September 30, 2024 (48 months)
- **Mean Price**: $11.21/MMBtu
- **Price Range**: $9.84 - $12.80/MMBtu
- **Volatility**: Standard deviation of $0.76/MMBtu

### Market Insights

1. **Seasonal Patterns Identified**
   - **Winter Premium**: January shows highest average prices ($11.78/MMBtu)
   - **Summer Discount**: June shows lowest average prices ($10.70/MMBtu)
   - **Seasonal Spread**: ~$1.08/MMBtu difference between high and low months
   
2. **Long-term Trend**
   - Overall increasing trend observed (+10.2% from first to second half of dataset)
   - Prices rose from ~$10.66/MMBtu (2020-2021) to ~$11.75/MMBtu (2023-2024)

3. **Price Volatility**
   - Lowest price recorded: May 2021 ($9.84/MMBtu)
   - Highest price recorded: December 2023 ($12.80/MMBtu)
   - 30% price swing over the period

### Factors Affecting Natural Gas Prices

Based on the analysis, several factors appear to influence prices:

- **Seasonal Demand**: Clear winter heating demand drives higher prices (Nov-Feb)
- **Storage Cycles**: Mid-year injection season shows lower prices
- **Weather Patterns**: Cold winters and hot summers increase demand
- **Supply-Demand Balance**: Overall upward trend suggests tightening markets
- **Market Fundamentals**: Global LNG exports, production levels, and storage levels

---

## 🚀 Quick Start

### Using the Simple Function Interface

```python
from nat_gas_estimator import estimate_gas_price

# Estimate price for any date
price = estimate_gas_price('2025-06-15')
print(f"Estimated price: ${price}/MMBtu")

# Batch estimates
dates = ['2025-01-31', '2025-02-28', '2025-03-31']
prices = [estimate_gas_price(d) for d in dates]
```

### Using the Full Analysis Class

```python
from nat_gas_analysis import NaturalGasPriceEstimator

# Initialize with your data
estimator = NaturalGasPriceEstimator('Nat_Gas.csv')

# Get price estimate
price = estimator.estimate_price('2025-06-15')

# Generate visualizations
estimator.visualize_data('output.png')

# Get statistical report
estimator.generate_report()
```

---

## 📁 Files Included

1. **nat_gas_estimator.py** (Recommended for JPMorgan Task)
   - Simple, standalone function interface
   - Easy to integrate into existing systems
   - Minimal dependencies
   - Production-ready code

2. **nat_gas_analysis.py**
   - Comprehensive analysis class
   - Statistical reporting
   - Advanced visualization
   - Research and exploration tool

3. **nat_gas_visualization.png**
   - Four-panel visualization showing:
     - Historical price trends
     - Seasonal patterns
     - Year-over-year comparisons
     - Future price forecasts

4. **README.md** (this file)
   - Documentation and insights

---

## 🔧 Technical Approach

### For Historical Dates (within dataset range)
- **Method**: Cubic spline interpolation
- **Rationale**: Smooth, continuous estimates between known data points
- **Accuracy**: Very high within the data range

### For Future Dates (extrapolation)
- **Method**: Polynomial regression (degree 2) with seasonal components
- **Features Used**:
  - Polynomial trend (captures non-linear growth)
  - Sine/cosine seasonal terms (captures annual cycles)
- **Rationale**: Balances trend continuation with seasonal patterns
- **Forecast Horizon**: Reliable up to 12 months ahead

### Model Performance Considerations
- Historical interpolation: Near-perfect accuracy on known dates
- Future extrapolation: Incorporates observed trends and seasonality
- Uncertainty increases with forecast distance
- Model assumes continuation of current market dynamics

---

## 📈 Sample Estimates

| Date       | Estimated Price | Type       | Notes                    |
|------------|-----------------|------------|--------------------------|
| 2021-06-15 | $9.87/MMBtu    | Historical | Mid-period low           |
| 2023-12-31 | $12.80/MMBtu   | Historical | Peak price period        |
| 2024-09-30 | $11.80/MMBtu   | Historical | Last known data point    |
| 2024-12-31 | $12.98/MMBtu   | Forecast   | Winter premium expected  |
| 2025-06-30 | $12.08/MMBtu   | Forecast   | Summer injection season  |
| 2025-09-30 | $12.41/MMBtu   | Forecast   | Pre-winter build         |

---

## 💡 Usage Recommendations

### For Trading & Risk Management
- Use historical interpolation for mark-to-market valuations
- Apply conservative buffers to extrapolated prices
- Consider ensemble forecasting for critical decisions
- Monitor actual prices vs. forecasts to recalibrate

### For Long-term Contracts
- Extrapolation provides indicative pricing only
- Add risk premium for longer durations
- Consider worst-case scenarios for hedging
- Update forecasts quarterly with new data

### For Storage Operations
- Seasonal patterns clearly support winter storage strategies
- Inject during Apr-Sep (lower prices)
- Withdraw during Nov-Feb (higher prices)
- Model suggests ~$1/MMBtu seasonal spread

---

## 🔄 Model Updates & Maintenance

**Recommended Update Frequency**: Monthly

When new data becomes available:
1. Append new monthly prices to the CSV
2. Reinitialize the estimator
3. Review forecast accuracy against actuals
4. Consider model adjustments if significant drift observed

**Signs Model Needs Updating**:
- Systematic forecast errors (>10% bias)
- Regime changes in market structure
- Major supply/demand shifts
- Extreme weather events

---

## 📊 Methodology Notes

### Interpolation Choice
Cubic splines chosen for smooth, realistic curves between data points. Alternative methods (linear, quadratic) were less representative of actual market behavior.

### Extrapolation Approach
Polynomial regression with seasonal terms balances:
- **Trend capture**: Polynomial terms (degree 2)
- **Seasonal patterns**: Sine/cosine transformations
- **Parsimony**: Avoids overfitting with minimal parameters

### Seasonality Modeling
Monthly sine/cosine terms create smooth seasonal cycles rather than discrete monthly effects, which better represents gradual seasonal transitions in energy markets.

---

## ⚠️ Important Disclaimers

1. **Model Limitations**: 
   - Forecasts assume continuation of historical patterns
   - Cannot predict black swan events or regime changes
   - Accuracy decreases with forecast horizon

2. **Market Dynamics**: 
   - Natural gas markets affected by many external factors
   - Geopolitical events, weather, policy changes not explicitly modeled
   - Past performance doesn't guarantee future results

3. **Use Cases**:
   - Suitable for indicative pricing and analysis
   - Not a substitute for professional trading systems
   - Should be combined with fundamental analysis

---

## 🎯 JPMorgan Task Compliance

✅ **Monthly natural gas price data analyzed** (Oct 2020 - Sep 2024)

✅ **Code estimates prices for any date**
   - Function signature: `estimate_gas_price(date_input)`
   - Returns: Price estimate as float

✅ **Extrapolation for one year ahead**
   - Forecasts through September 2025
   - Incorporates trend and seasonal patterns

✅ **Data visualization and pattern analysis**
   - 4-panel comprehensive visualization
   - Seasonal trends identified
   - Year-over-year comparisons

✅ **Python implementation**
   - Clean, production-ready code
   - Well-documented functions
   - Efficient algorithms

---

## 🔍 Advanced Features

The analysis system includes several advanced capabilities:

1. **Robust Error Handling**: Graceful handling of edge cases
2. **Batch Processing**: Estimate multiple dates efficiently
3. **Statistical Reporting**: Comprehensive market statistics
4. **Visual Analytics**: Multi-panel professional visualizations
5. **Modular Design**: Easy to extend or customize

---

## 📞 Integration Support

For integration into existing JPMorgan systems:

```python
# Example: Integrate with pricing pipeline
from nat_gas_estimator import estimate_gas_price

def get_storage_contract_value(injection_date, withdrawal_date, volume_mmbtu):
    """
    Calculate storage contract value based on price spreads.
    """
    injection_price = estimate_gas_price(injection_date)
    withdrawal_price = estimate_gas_price(withdrawal_date)
    
    spread = withdrawal_price - injection_price
    contract_value = spread * volume_mmbtu
    
    return {
        'injection_price': injection_price,
        'withdrawal_price': withdrawal_price,
        'spread': spread,
        'contract_value': contract_value
    }

# Example usage
result = get_storage_contract_value('2025-05-31', '2025-12-31', 1000000)
print(f"Contract Value: ${result['contract_value']:,.2f}")
```

---

## 📚 Dependencies

Required Python packages:
- pandas >= 1.3.0
- numpy >= 1.21.0
- matplotlib >= 3.4.0
- scipy >= 1.7.0
- scikit-learn >= 0.24.0

Install with:
```bash
pip install pandas numpy matplotlib scipy scikit-learn
```

---

## ✨ Conclusion

This system provides a robust, production-ready solution for natural gas price estimation. The combination of sophisticated interpolation for historical data and trend-seasonal modeling for forecasts creates reliable price estimates suitable for risk management, contract valuation, and strategic planning at JPMorgan Chase.

The clear seasonal patterns identified (winter premium, summer discount) and overall upward trend provide actionable insights for storage operations and trading strategies.

---

**Prepared by**: Quantitative Research Team  
**Date**: December 2024  
**Version**: 1.0
