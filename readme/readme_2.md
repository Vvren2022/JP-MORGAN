# Gas Storage Contract Pricing - Quick Start Guide

## 🚀 For Traders: How to Price a Contract in 60 Seconds

### Step 1: Import the Function
```python
from gas_storage_pricing import price_storage_contract
```

### Step 2: Call with Your Parameters
```python
result = price_storage_contract(
    injection_dates=['2025-05-01', '2025-06-01'],     # When to buy gas
    withdrawal_dates=['2025-12-01', '2025-01-15'],    # When to sell gas
    injection_rate=500000,                             # MMBtu per day
    withdrawal_rate=500000,                            # MMBtu per day
    max_volume=1000000,                                # Total capacity (MMBtu)
    storage_cost_per_unit=0.01                         # $/MMBtu/day
)
```

### Step 3: Get Your Answer
```python
print(f"Contract Value: ${result['contract_value']:,.0f}")
print(f"Profit Margin: {(result['contract_value']/result['total_revenue']*100):.2f}%")
```

---

## 📊 Understanding the Output

The model automatically prints a detailed report showing:

1. **Contract Parameters** - What you entered
2. **Volume Analysis** - How much gas at each transaction
3. **Injection Transactions** - Buying gas (costs)
4. **Withdrawal Transactions** - Selling gas (revenues)
5. **Storage Costs** - Daily storage fees
6. **Financial Summary** - Bottom line: Contract Value

**Contract Value = Revenue from Sales - Cost of Purchases - Storage Fees**

✅ **Positive value** = Profitable contract  
❌ **Negative value** = Loss-making contract

---

## 💡 Common Use Cases

### Scenario 1: Standard Summer-to-Winter Storage
**Strategy:** Buy cheap summer gas, sell expensive winter gas

```python
result = price_storage_contract(
    injection_dates=['2025-06-01', '2025-07-01', '2025-08-01'],
    withdrawal_dates=['2025-12-01', '2025-01-15', '2025-02-01'],
    injection_rate=500000,
    withdrawal_rate=500000,
    max_volume=1500000,
    storage_cost_per_unit=0.01
)
```

**When to Use:** Client expects seasonal price increase

---

### Scenario 2: Quick Arbitrage Opportunity
**Strategy:** Short-term price spike expected

```python
result = price_storage_contract(
    injection_dates=['2025-03-01'],
    withdrawal_dates=['2025-04-15'],
    injection_rate=1000000,
    withdrawal_rate=1000000,
    max_volume=1000000,
    storage_cost_per_unit=0.015
)
```

**When to Use:** Market disruption or supply constraint expected

---

### Scenario 3: Stress Test with Custom Prices
**Strategy:** What if prices go against us?

```python
import pandas as pd

worst_case_prices = {
    pd.to_datetime('2025-06-01'): 15.00,  # We buy high
    pd.to_datetime('2025-12-01'): 10.00,  # We sell low
}

result = price_storage_contract(
    injection_dates=['2025-06-01'],
    withdrawal_dates=['2025-12-01'],
    injection_rate=800000,
    withdrawal_rate=800000,
    max_volume=800000,
    storage_cost_per_unit=0.01,
    use_estimated_prices=False,      # Use our custom prices
    price_dict=worst_case_prices
)
```

**When to Use:** Risk assessment, stress testing

---

## ⚠️ Important Considerations

### Before Quoting to Client:

1. **Check the Profit Margin**
   - Target: >2% for standard contracts
   - Minimum: >1% for large volume/low risk
   - Flag: <0.5% requires senior approval

2. **Verify Price Assumptions**
   - Are estimated prices reasonable?
   - Check against forward curve
   - Consider supply/demand fundamentals

3. **Assess Operational Risk**
   - Can we actually inject/withdraw at these rates?
   - Is storage capacity available?
   - Any maintenance or outage concerns?

4. **Consider Market Risk**
   - What if prices move $1/MMBtu against us?
   - Do we have hedging capacity?
   - Counterparty credit quality?

5. **Storage Costs**
   - Verify current storage rates
   - Any premium periods (winter)?
   - Opportunity cost of capacity?

---

## 🎯 Pricing Decision Tree

```
Is Contract Value > 0?
    │
    ├─ YES → Profit Margin > 2%?
    │         │
    │         ├─ YES → ✅ APPROVE (Good deal)
    │         │
    │         └─ NO → Profit Margin > 1%?
    │                  │
    │                  ├─ YES → ⚠️ REVIEW (Marginal deal)
    │                  │
    │                  └─ NO → ❌ DECLINE (Insufficient margin)
    │
    └─ NO → ❌ DECLINE (Loss-making)
```

---

## 📞 Getting Help

### If Results Don't Look Right:
1. Check your date formats (YYYY-MM-DD)
2. Verify volume units (MMBtu)
3. Confirm storage cost units ($/MMBtu/day)
4. Review the detailed report for anomalies

### If You Need Custom Scenarios:
- Use `use_estimated_prices=False` 
- Provide `price_dict` with your scenarios
- Run multiple variations to compare

### For Production Issues:
- Contact: Quantitative Research Team
- Escalation: Risk Management
- Documentation: See PRICING_MODEL_DOCUMENTATION.md

---

## 📝 Quick Reference: Parameter Units

| Parameter | Unit | Typical Range |
|-----------|------|---------------|
| Dates | YYYY-MM-DD | Any valid date |
| Injection Rate | MMBtu/day | 100k - 2M |
| Withdrawal Rate | MMBtu/day | 100k - 2M |
| Max Volume | MMBtu | 500k - 5M |
| Storage Cost | $/MMBtu/day | 0.005 - 0.02 |

---

## 🔍 Interpreting Results

### Key Metrics to Review:

1. **Contract Value**
   - Net profit/loss after all costs
   - This is what the contract is worth to us

2. **Profit Margin**
   - Contract Value / Total Revenue
   - Our profit as % of total transaction value
   - Industry benchmark: 1-3%

3. **Storage Utilization**
   - % of max capacity used
   - Higher = more efficient capital use

4. **Average Price Spread**
   - Avg Withdrawal Price - Avg Injection Price
   - Must exceed storage cost per MMBtu
   - Rule of thumb: >$0.50/MMBtu needed

### Red Flags:

⚠️ Storage cost > 50% of gross spread  
⚠️ Profit margin < 0.5%  
⚠️ Volume utilization < 50% (inefficient)  
⚠️ Price spread < $0.30/MMBtu  
⚠️ Contract value negative or near zero  

---

## ✅ Pre-Quote Checklist

Before sending a quote to a client:

- [ ] Run the pricing model
- [ ] Verify contract value is positive
- [ ] Check profit margin meets minimums
- [ ] Review price assumptions
- [ ] Run stress test with adverse prices
- [ ] Confirm storage availability
- [ ] Assess hedging strategy
- [ ] Document rationale
- [ ] Get required approvals
- [ ] Send quote to client

---

## 🎓 Example Session

```python
# Trader receives client inquiry
# Client wants summer injection, winter withdrawal
# 1.2M MMBtu capacity

from gas_storage_pricing import price_storage_contract

# Initial pricing
result = price_storage_contract(
    injection_dates=['2025-05-15', '2025-06-15', '2025-07-15'],
    withdrawal_dates=['2025-11-15', '2025-12-15', '2025-01-15'],
    injection_rate=400000,
    withdrawal_rate=400000,
    max_volume=1200000,
    storage_cost_per_unit=0.01
)

# Result: Contract Value = $45,600 (0.23% margin)
# Marginal - need to negotiate better terms or decline

# Try adjusting to improve economics:
# Option 1: Reduce storage cost through volume commitment
result2 = price_storage_contract(
    # ... same parameters ...
    storage_cost_per_unit=0.008  # 20% discount
)
# New Contract Value = $72,000 (0.36% margin) - Better!

# Option 2: Optimize timing for better prices
result3 = price_storage_contract(
    injection_dates=['2025-06-01', '2025-07-01', '2025-08-01'],  # Later
    withdrawal_dates=['2025-12-01', '2025-01-15', '2025-02-15'],  # Earlier
    # ... same other parameters ...
)
# New Contract Value = $89,500 (0.45% margin) - Best!

# Decision: Propose Option 3 timing to client
```

---

## 🚨 Emergency Contact

**Model Issues**: ext. 5XXX (Quant Team)  
**Trading Questions**: ext. 4XXX (Trading Desk)  
**Risk Concerns**: ext. 3XXX (Risk Management)  
**After Hours**: On-call Trader (see directory)

---

**Last Updated:** December 2024  
**Version:** 1.0  
**Status:** Production Ready with Manual Oversight
