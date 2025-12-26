"""
Natural Gas Storage Contract Pricing Model
===========================================
Prototype pricing model for gas storage contracts with multiple injection/withdrawal cycles.

This model calculates the net present value of a storage contract considering:
- Multiple injection and withdrawal dates
- Volume constraints and rates
- Storage costs
- Market prices at transaction dates

Author: Quantitative Research Team - JPMorgan Chase
Date: December 2024
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from nat_gas_analysis import estimate_price


class GasStorageContract:
    """
    Pricing model for natural gas storage contracts.
    
    This class handles the valuation of storage contracts with multiple
    injection/withdrawal cycles, considering all relevant cash flows.
    """
    
    def __init__(self, 
                 injection_dates,
                 withdrawal_dates,
                 injection_rate,
                 withdrawal_rate,
                 max_volume,
                 storage_cost_per_unit):
        """
        Initialize the gas storage contract parameters.
        
        Parameters:
        -----------
        injection_dates : list of str or datetime
            Dates when gas is injected into storage (format: 'YYYY-MM-DD')
        withdrawal_dates : list of str or datetime
            Dates when gas is withdrawn from storage (format: 'YYYY-MM-DD')
        injection_rate : float
            Rate at which gas can be injected (MMBtu per day)
        withdrawal_rate : float
            Rate at which gas can be withdrawn (MMBtu per day)
        max_volume : float
            Maximum storage capacity (MMBtu)
        storage_cost_per_unit : float
            Cost to store gas per unit per day ($/MMBtu/day)
        """
        self.injection_dates = [pd.to_datetime(d) for d in injection_dates]
        self.withdrawal_dates = [pd.to_datetime(d) for d in withdrawal_dates]
        self.injection_rate = injection_rate
        self.withdrawal_rate = withdrawal_rate
        self.max_volume = max_volume
        self.storage_cost_per_unit = storage_cost_per_unit
        
        # Validate inputs
        self._validate_inputs()
        
    def _validate_inputs(self):
        """Validate contract parameters."""
        if not self.injection_dates:
            raise ValueError("At least one injection date must be provided")
        if not self.withdrawal_dates:
            raise ValueError("At least one withdrawal date must be provided")
        if self.injection_rate <= 0:
            raise ValueError("Injection rate must be positive")
        if self.withdrawal_rate <= 0:
            raise ValueError("Withdrawal rate must be positive")
        if self.max_volume <= 0:
            raise ValueError("Maximum volume must be positive")
        if self.storage_cost_per_unit < 0:
            raise ValueError("Storage cost cannot be negative")
        
        # Check that withdrawals come after injections
        min_withdrawal = min(self.withdrawal_dates)
        max_injection = max(self.injection_dates)
        if min_withdrawal <= max_injection:
            print("Warning: Some withdrawal dates overlap with or precede injection dates")
    
    def calculate_volumes(self):
        """
        Calculate injection and withdrawal volumes based on rates and capacity.
        
        Returns:
        --------
        dict containing:
            - injection_volume: Total volume injected per injection date
            - withdrawal_volume: Total volume withdrawn per withdrawal date
            - total_injected: Cumulative injected volume
            - total_withdrawn: Cumulative withdrawn volume
        """
        # Calculate volume per injection (respecting max capacity)
        total_injection_opportunities = len(self.injection_dates)
        injection_volume_per_date = min(
            self.injection_rate,  # Rate constraint
            self.max_volume / total_injection_opportunities  # Capacity constraint
        )
        
        # Total volume that will be injected
        total_injected = injection_volume_per_date * len(self.injection_dates)
        total_injected = min(total_injected, self.max_volume)
        
        # Calculate volume per withdrawal (must match what was injected)
        total_withdrawal_opportunities = len(self.withdrawal_dates)
        withdrawal_volume_per_date = min(
            self.withdrawal_rate,  # Rate constraint
            total_injected / total_withdrawal_opportunities  # Available volume
        )
        
        total_withdrawn = withdrawal_volume_per_date * len(self.withdrawal_dates)
        
        return {
            'injection_volume_per_date': injection_volume_per_date,
            'withdrawal_volume_per_date': withdrawal_volume_per_date,
            'total_injected': total_injected,
            'total_withdrawn': total_withdrawn
        }
    
    def calculate_storage_costs(self, volumes):
        """
        Calculate storage costs over the contract period.
        
        Storage costs are charged for each day the gas is in storage,
        proportional to the volume stored.
        
        Parameters:
        -----------
        volumes : dict
            Volume information from calculate_volumes()
        
        Returns:
        --------
        dict containing:
            - total_storage_cost: Total cost of storage
            - daily_storage_cost: Cost per day
            - storage_days: Number of days gas is in storage
        """
        # Determine storage period
        first_injection = min(self.injection_dates)
        last_withdrawal = max(self.withdrawal_dates)
        storage_days = (last_withdrawal - first_injection).days
        
        # Average volume in storage (simplified linear approximation)
        avg_volume_stored = volumes['total_injected'] / 2
        
        # Total storage cost
        total_storage_cost = (
            avg_volume_stored * 
            self.storage_cost_per_unit * 
            storage_days
        )
        
        return {
            'total_storage_cost': total_storage_cost,
            'daily_storage_cost': avg_volume_stored * self.storage_cost_per_unit,
            'storage_days': storage_days,
            'average_volume_stored': avg_volume_stored
        }
    
    def calculate_transaction_costs(self, volumes, use_estimated_prices=True, price_dict=None):
        """
        Calculate costs and revenues from buying/selling gas.
        
        Parameters:
        -----------
        volumes : dict
            Volume information from calculate_volumes()
        use_estimated_prices : bool
            If True, use price estimation model. If False, use provided prices.
        price_dict : dict, optional
            Dictionary mapping dates to prices (if not using estimation)
        
        Returns:
        --------
        dict containing:
            - injection_costs: List of costs for each injection
            - withdrawal_revenues: List of revenues for each withdrawal
            - total_injection_cost: Total cost of buying gas
            - total_withdrawal_revenue: Total revenue from selling gas
            - net_commodity_cashflow: Withdrawal revenue - injection cost
        """
        injection_vol = volumes['injection_volume_per_date']
        withdrawal_vol = volumes['withdrawal_volume_per_date']
        
        injection_costs = []
        withdrawal_revenues = []
        
        # Calculate injection costs (buying gas)
        for date in self.injection_dates:
            if use_estimated_prices:
                price = estimate_price(date)
            else:
                price = price_dict.get(date, estimate_price(date))
            
            cost = injection_vol * price
            injection_costs.append({
                'date': date,
                'volume': injection_vol,
                'price': price,
                'cost': cost
            })
        
        # Calculate withdrawal revenues (selling gas)
        for date in self.withdrawal_dates:
            if use_estimated_prices:
                price = estimate_price(date)
            else:
                price = price_dict.get(date, estimate_price(date))
            
            revenue = withdrawal_vol * price
            withdrawal_revenues.append({
                'date': date,
                'volume': withdrawal_vol,
                'price': price,
                'revenue': revenue
            })
        
        total_injection_cost = sum(x['cost'] for x in injection_costs)
        total_withdrawal_revenue = sum(x['revenue'] for x in withdrawal_revenues)
        
        return {
            'injection_costs': injection_costs,
            'withdrawal_revenues': withdrawal_revenues,
            'total_injection_cost': total_injection_cost,
            'total_withdrawal_revenue': total_withdrawal_revenue,
            'net_commodity_cashflow': total_withdrawal_revenue - total_injection_cost
        }
    
    def price_contract(self, use_estimated_prices=True, price_dict=None, verbose=True):
        """
        Calculate the total value of the storage contract.
        
        This is the main pricing function that combines all cash flows:
        - Revenue from selling gas (withdrawals)
        - Cost of buying gas (injections)
        - Cost of storage
        
        Contract Value = Withdrawal Revenue - Injection Cost - Storage Cost
        
        Parameters:
        -----------
        use_estimated_prices : bool
            If True, use the price estimation model for all dates
        price_dict : dict, optional
            Custom prices for specific dates (format: {date: price})
        verbose : bool
            If True, print detailed breakdown
        
        Returns:
        --------
        dict containing:
            - contract_value: Net value of the contract
            - total_revenue: Revenue from withdrawals
            - total_costs: Sum of injection costs and storage costs
            - detailed_breakdown: All component calculations
        """
        # Calculate volumes
        volumes = self.calculate_volumes()
        
        # Calculate transaction cash flows
        transactions = self.calculate_transaction_costs(
            volumes, 
            use_estimated_prices, 
            price_dict
        )
        
        # Calculate storage costs
        storage = self.calculate_storage_costs(volumes)
        
        # Calculate contract value
        contract_value = (
            transactions['total_withdrawal_revenue'] -
            transactions['total_injection_cost'] -
            storage['total_storage_cost']
        )
        
        result = {
            'contract_value': contract_value,
            'total_revenue': transactions['total_withdrawal_revenue'],
            'total_costs': transactions['total_injection_cost'] + storage['total_storage_cost'],
            'injection_cost': transactions['total_injection_cost'],
            'withdrawal_revenue': transactions['total_withdrawal_revenue'],
            'storage_cost': storage['total_storage_cost'],
            'net_commodity_profit': transactions['net_commodity_cashflow'],
            'volumes': volumes,
            'storage_details': storage,
            'transactions': transactions
        }
        
        if verbose:
            self._print_pricing_report(result)
        
        return result
    
    def _print_pricing_report(self, result):
        """Print a detailed pricing report."""
        print("\n" + "="*80)
        print("GAS STORAGE CONTRACT PRICING REPORT")
        print("="*80)
        
        print("\n--- CONTRACT PARAMETERS ---")
        print(f"Injection Dates: {len(self.injection_dates)} dates from {min(self.injection_dates).strftime('%Y-%m-%d')} to {max(self.injection_dates).strftime('%Y-%m-%d')}")
        print(f"Withdrawal Dates: {len(self.withdrawal_dates)} dates from {min(self.withdrawal_dates).strftime('%Y-%m-%d')} to {max(self.withdrawal_dates).strftime('%Y-%m-%d')}")
        print(f"Injection Rate: {self.injection_rate:,.0f} MMBtu/day")
        print(f"Withdrawal Rate: {self.withdrawal_rate:,.0f} MMBtu/day")
        print(f"Maximum Storage: {self.max_volume:,.0f} MMBtu")
        print(f"Storage Cost: ${self.storage_cost_per_unit:.4f}/MMBtu/day")
        
        print("\n--- VOLUME ANALYSIS ---")
        vols = result['volumes']
        print(f"Volume per Injection: {vols['injection_volume_per_date']:,.2f} MMBtu")
        print(f"Volume per Withdrawal: {vols['withdrawal_volume_per_date']:,.2f} MMBtu")
        print(f"Total Injected: {vols['total_injected']:,.2f} MMBtu")
        print(f"Total Withdrawn: {vols['total_withdrawn']:,.2f} MMBtu")
        print(f"Storage Utilization: {(vols['total_injected']/self.max_volume)*100:.1f}%")
        
        print("\n--- INJECTION TRANSACTIONS ---")
        for inj in result['transactions']['injection_costs']:
            print(f"  {inj['date'].strftime('%Y-%m-%d')}: {inj['volume']:>10,.2f} MMBtu @ ${inj['price']:>6.2f} = ${inj['cost']:>12,.2f}")
        print(f"  {'TOTAL INJECTION COST:':<30} ${result['injection_cost']:>12,.2f}")
        
        print("\n--- WITHDRAWAL TRANSACTIONS ---")
        for wth in result['transactions']['withdrawal_revenues']:
            print(f"  {wth['date'].strftime('%Y-%m-%d')}: {wth['volume']:>10,.2f} MMBtu @ ${wth['price']:>6.2f} = ${wth['revenue']:>12,.2f}")
        print(f"  {'TOTAL WITHDRAWAL REVENUE:':<30} ${result['withdrawal_revenue']:>12,.2f}")
        
        print("\n--- STORAGE COSTS ---")
        stor = result['storage_details']
        print(f"Storage Period: {stor['storage_days']} days")
        print(f"Average Volume Stored: {stor['average_volume_stored']:,.2f} MMBtu")
        print(f"Daily Storage Cost: ${stor['daily_storage_cost']:,.2f}")
        print(f"Total Storage Cost: ${result['storage_cost']:,.2f}")
        
        print("\n--- FINANCIAL SUMMARY ---")
        print(f"{'Withdrawal Revenue:':<30} ${result['withdrawal_revenue']:>15,.2f}")
        print(f"{'Injection Cost:':<30} ${result['injection_cost']:>15,.2f}")
        print(f"{'Storage Cost:':<30} ${result['storage_cost']:>15,.2f}")
        print(f"{'-'*30:30} {'-'*17:>17}")
        print(f"{'NET CONTRACT VALUE:':<30} ${result['contract_value']:>15,.2f}")
        print(f"\nProfit Margin: {(result['contract_value']/result['withdrawal_revenue']*100):.2f}%")
        
        print("\n" + "="*80 + "\n")


def price_storage_contract(injection_dates,
                           withdrawal_dates,
                           injection_rate,
                           withdrawal_rate,
                           max_volume,
                           storage_cost_per_unit,
                           use_estimated_prices=True,
                           price_dict=None,
                           verbose=True):
    """
    Convenience function to price a gas storage contract.
    
    This is the main entry point for contract pricing. It creates a contract
    object and returns the valuation.
    
    Parameters:
    -----------
    injection_dates : list
        List of dates for gas injection (format: 'YYYY-MM-DD' or datetime)
    withdrawal_dates : list
        List of dates for gas withdrawal (format: 'YYYY-MM-DD' or datetime)
    injection_rate : float
        Maximum rate of injection in MMBtu per day
    withdrawal_rate : float
        Maximum rate of withdrawal in MMBtu per day
    max_volume : float
        Maximum storage capacity in MMBtu
    storage_cost_per_unit : float
        Daily storage cost per MMBtu ($/MMBtu/day)
    use_estimated_prices : bool, optional
        Whether to use price estimation model (default: True)
    price_dict : dict, optional
        Custom prices for specific dates {date: price}
    verbose : bool, optional
        Whether to print detailed report (default: True)
    
    Returns:
    --------
    dict
        Complete contract valuation including:
        - contract_value: Net present value
        - All component cash flows
        - Detailed breakdowns
    
    Examples:
    ---------
    >>> # Simple summer-to-winter storage
    >>> result = price_storage_contract(
    ...     injection_dates=['2025-04-01', '2025-05-01', '2025-06-01'],
    ...     withdrawal_dates=['2025-11-01', '2025-12-01', '2025-01-15'],
    ...     injection_rate=500000,
    ...     withdrawal_rate=500000,
    ...     max_volume=1000000,
    ...     storage_cost_per_unit=0.01
    ... )
    >>> print(f"Contract Value: ${result['contract_value']:,.2f}")
    """
    contract = GasStorageContract(
        injection_dates=injection_dates,
        withdrawal_dates=withdrawal_dates,
        injection_rate=injection_rate,
        withdrawal_rate=withdrawal_rate,
        max_volume=max_volume,
        storage_cost_per_unit=storage_cost_per_unit
    )
    
    return contract.price_contract(use_estimated_prices, price_dict, verbose)


# ============================================================================
# TEST CASES
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("GAS STORAGE CONTRACT PRICING MODEL - TEST CASES")
    print("="*80 + "\n")
    
    # -------------------------------------------------------------------------
    # TEST CASE 1: Simple Summer-to-Winter Storage
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("TEST CASE 1: Summer-to-Winter Storage Strategy")
    print("="*80)
    print("Strategy: Buy gas in summer (low prices), sell in winter (high prices)")
    print("-"*80)
    
    result1 = price_storage_contract(
        injection_dates=['2025-05-01', '2025-06-01', '2025-07-01'],
        withdrawal_dates=['2025-12-01', '2025-01-15', '2025-02-01'],
        injection_rate=500000,      # 500k MMBtu per day
        withdrawal_rate=500000,     # 500k MMBtu per day
        max_volume=1500000,         # 1.5M MMBtu capacity
        storage_cost_per_unit=0.01  # $0.01 per MMBtu per day
    )
    
    # -------------------------------------------------------------------------
    # TEST CASE 2: High-Volume Short-Term Storage
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("TEST CASE 2: High-Volume Short-Term Storage")
    print("="*80)
    print("Strategy: Large volume, quick turnaround")
    print("-"*80)
    
    result2 = price_storage_contract(
        injection_dates=['2025-03-01', '2025-03-15'],
        withdrawal_dates=['2025-05-01', '2025-05-15'],
        injection_rate=1000000,     # 1M MMBtu per day
        withdrawal_rate=1000000,    # 1M MMBtu per day
        max_volume=2000000,         # 2M MMBtu capacity
        storage_cost_per_unit=0.015,  # Higher storage cost
        verbose=True
    )
    
    # -------------------------------------------------------------------------
    # TEST CASE 3: Multiple Injection/Withdrawal Cycles
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("TEST CASE 3: Multiple Cycles with Rate Constraints")
    print("="*80)
    print("Strategy: Multiple smaller cycles with rate limitations")
    print("-"*80)
    
    result3 = price_storage_contract(
        injection_dates=['2025-04-01', '2025-05-01', '2025-06-01', '2025-07-01'],
        withdrawal_dates=['2025-10-01', '2025-11-01', '2025-12-01', '2025-01-15'],
        injection_rate=300000,      # Limited injection rate
        withdrawal_rate=400000,     # Higher withdrawal rate
        max_volume=1200000,
        storage_cost_per_unit=0.008,
        verbose=True
    )
    
    # -------------------------------------------------------------------------
    # TEST CASE 4: Custom Price Scenario
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("TEST CASE 4: Custom Price Scenario")
    print("="*80)
    print("Strategy: Using manually specified prices for stress testing")
    print("-"*80)
    
    # Define custom prices (e.g., worst-case scenario)
    custom_prices = {
        pd.to_datetime('2025-06-01'): 15.00,  # High injection price
        pd.to_datetime('2025-07-01'): 14.50,
        pd.to_datetime('2025-12-01'): 12.00,  # Low withdrawal price
        pd.to_datetime('2025-01-15'): 11.50,
    }
    
    result4 = price_storage_contract(
        injection_dates=['2025-06-01', '2025-07-01'],
        withdrawal_dates=['2025-12-01', '2025-01-15'],
        injection_rate=800000,
        withdrawal_rate=800000,
        max_volume=1600000,
        storage_cost_per_unit=0.01,
        use_estimated_prices=False,
        price_dict=custom_prices,
        verbose=True
    )
    
    # -------------------------------------------------------------------------
    # SUMMARY OF ALL TEST CASES
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("SUMMARY OF ALL TEST CASES")
    print("="*80)
    print(f"\n{'Test Case':<40} {'Contract Value':<20}")
    print("-"*80)
    print(f"{'1. Summer-to-Winter Storage':<40} ${result1['contract_value']:>18,.2f}")
    print(f"{'2. High-Volume Short-Term':<40} ${result2['contract_value']:>18,.2f}")
    print(f"{'3. Multiple Cycles':<40} ${result3['contract_value']:>18,.2f}")
    print(f"{'4. Custom Price (Stress Test)':<40} ${result4['contract_value']:>18,.2f}")
    print("="*80)
    
    print("\n✓ All test cases completed successfully!")
    print("✓ Pricing model ready for validation and production testing")
    print("\n" + "="*80 + "\n")
