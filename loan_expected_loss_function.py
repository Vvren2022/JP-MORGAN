"""
JPMorgan Loan Expected Loss Prediction Function
================================================
Production-ready function for predicting expected loss on loan applications.

This module provides a simple interface to predict expected loss given
borrower characteristics and loan amount, using the trained model.
"""

import numpy as np
import pandas as pd
import pickle


def predict_expected_loss(borrower_data, recovery_rate=0.10):
    """
    Predict expected loss for a loan application.
    
    This function takes borrower characteristics and returns the probability
    of default and expected loss using JPMorgan's trained model.
    
    Parameters:
    -----------
    borrower_data : dict
        Dictionary containing borrower information with the following keys:
        - 'credit_lines_outstanding': Number of credit lines (int)
        - 'loan_amt_outstanding': Requested loan amount ($, float)
        - 'total_debt_outstanding': Total existing debt ($, float)
        - 'income': Annual income ($, float)
        - 'years_employed': Years at current job (int)
        - 'fico_score': FICO credit score (300-850, int)
    
    recovery_rate : float, optional
        Expected recovery rate on defaulted loans (default: 0.10 = 10%)
    
    Returns:
    --------
    dict
        Dictionary containing:
        - 'probability_of_default': Predicted PD (0 to 1)
        - 'expected_loss': Expected loss in dollars
        - 'expected_loss_rate': Expected loss as % of loan amount
        - 'loan_amount': Loan amount requested
        - 'risk_category': 'Low', 'Medium', or 'High'
        - 'recommendation': 'Approve', 'Review', or 'Decline'
        - 'lgd': Loss given default (1 - recovery_rate)
        - 'recovery_rate': Recovery rate used
    
    Examples:
    ---------
    >>> # Example 1: Low-risk borrower
    >>> borrower = {
    ...     'credit_lines_outstanding': 2,
    ...     'loan_amt_outstanding': 50000,
    ...     'total_debt_outstanding': 75000,
    ...     'income': 120000,
    ...     'years_employed': 8,
    ...     'fico_score': 750
    ... }
    >>> result = predict_expected_loss(borrower)
    >>> print(f"PD: {result['probability_of_default']:.2%}")
    >>> print(f"Expected Loss: ${result['expected_loss']:,.2f}")
    >>> print(f"Recommendation: {result['recommendation']}")
    
    >>> # Example 2: High-risk borrower
    >>> risky_borrower = {
    ...     'credit_lines_outstanding': 5,
    ...     'loan_amt_outstanding': 30000,
    ...     'total_debt_outstanding': 150000,
    ...     'income': 45000,
    ...     'years_employed': 2,
    ...     'fico_score': 550
    ... }
    >>> result = predict_expected_loss(risky_borrower)
    >>> print(f"Expected Loss: ${result['expected_loss']:,.2f}")
    """
    # Load the trained model
    try:
        with open('outputs/best_loan_model.pkl', 'rb') as f:
            model_package = pickle.load(f)
        
        model = model_package['best_model']
        model_name = model_package['best_model_name']
        scaler = model_package['scaler']
        feature_names = model_package['feature_names']
    except FileNotFoundError:
        raise FileNotFoundError(
            "Trained model not found. Please run jpmorgan_loan_analysis.py first."
        )
    
    # Validate input
    required_keys = ['credit_lines_outstanding', 'loan_amt_outstanding', 
                    'total_debt_outstanding', 'income', 'years_employed', 'fico_score']
    for key in required_keys:
        if key not in borrower_data:
            raise ValueError(f"Missing required field: {key}")
    
    # Extract base features
    loan_amount = borrower_data['loan_amt_outstanding']
    income = borrower_data['income']
    total_debt = borrower_data['total_debt_outstanding']
    years_employed = borrower_data['years_employed']
    
    # Engineer features (same as training)
    features = {
        'credit_lines_outstanding': borrower_data['credit_lines_outstanding'],
        'loan_amt_outstanding': loan_amount,
        'total_debt_outstanding': total_debt,
        'income': income,
        'years_employed': years_employed,
        'fico_score': borrower_data['fico_score'],
        'debt_to_income': total_debt / income if income > 0 else 0,
        'loan_to_income': loan_amount / income if income > 0 else 0,
        'credit_utilization': total_debt / (income * 0.4) if income > 0 else 0,
        'credit_lines_per_year_employed': borrower_data['credit_lines_outstanding'] / (years_employed + 1)
    }
    
    # Create feature array in correct order
    X = np.array([features[f] for f in feature_names]).reshape(1, -1)
    
    # Scale if using neural network
    if model_name == 'Neural Network':
        X = scaler.transform(X)
    
    # Predict probability of default
    pd_probability = model.predict_proba(X)[0, 1]
    
    # Calculate expected loss
    lgd = 1 - recovery_rate
    expected_loss = pd_probability * lgd * loan_amount
    expected_loss_rate = pd_probability * lgd
    
    # Determine risk category
    if pd_probability <= 0.30:
        risk_category = 'Low'
    elif pd_probability <= 0.50:
        risk_category = 'Medium'
    else:
        risk_category = 'High'
    
    # Recommendation
    if expected_loss_rate < 0.05:
        recommendation = 'Approve'
    elif expected_loss_rate < 0.10:
        recommendation = 'Review'
    else:
        recommendation = 'Decline'
    
    return {
        'probability_of_default': float(pd_probability),
        'expected_loss': float(expected_loss),
        'expected_loss_rate': float(expected_loss_rate),
        'loan_amount': float(loan_amount),
        'risk_category': risk_category,
        'recommendation': recommendation,
        'lgd': float(lgd),
        'recovery_rate': float(recovery_rate)
    }


def predict_expected_loss_batch(borrowers_list, recovery_rate=0.10):
    """
    Predict expected loss for multiple loan applications.
    
    Parameters:
    -----------
    borrowers_list : list of dict
        List of borrower data dictionaries
    recovery_rate : float
        Recovery rate assumption
    
    Returns:
    --------
    list of dict
        List of prediction results
    
    Example:
    --------
    >>> borrowers = [borrower1, borrower2, borrower3]
    >>> results = predict_expected_loss_batch(borrowers)
    >>> for i, r in enumerate(results):
    ...     print(f"Loan {i+1}: ${r['expected_loss']:,.2f} - {r['recommendation']}")
    """
    results = []
    for borrower in borrowers_list:
        result = predict_expected_loss(borrower, recovery_rate)
        results.append(result)
    return results


def calculate_portfolio_metrics(prediction_results):
    """
    Calculate portfolio-level risk metrics.
    
    Parameters:
    -----------
    prediction_results : list of dict
        List of results from predict_expected_loss()
    
    Returns:
    --------
    dict
        Portfolio metrics including total exposure, expected loss, etc.
    """
    total_exposure = sum(r['loan_amount'] for r in prediction_results)
    total_expected_loss = sum(r['expected_loss'] for r in prediction_results)
    avg_pd = np.mean([r['probability_of_default'] for r in prediction_results])
    
    risk_distribution = {'Low': 0, 'Medium': 0, 'High': 0}
    for r in prediction_results:
        risk_distribution[r['risk_category']] += 1
    
    return {
        'num_loans': len(prediction_results),
        'total_exposure': total_exposure,
        'total_expected_loss': total_expected_loss,
        'portfolio_el_rate': total_expected_loss / total_exposure if total_exposure > 0 else 0,
        'average_pd': avg_pd,
        'risk_distribution': risk_distribution
    }


# =============================================================================
# DEMONSTRATION AND TEST CASES
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("JPMORGAN LOAN EXPECTED LOSS PREDICTION - DEMONSTRATION")
    print("="*80)
    
    # Test Case 1: Low-risk borrower
    print("\n--- Test Case 1: Low-Risk Borrower ---")
    borrower1 = {
        'credit_lines_outstanding': 2,
        'loan_amt_outstanding': 50000,
        'total_debt_outstanding': 75000,
        'income': 120000,
        'years_employed': 8,
        'fico_score': 750
    }
    
    result1 = predict_expected_loss(borrower1)
    print(f"Borrower Profile:")
    print(f"  Income: ${borrower1['income']:,}")
    print(f"  FICO: {borrower1['fico_score']}")
    print(f"  Loan Request: ${borrower1['loan_amt_outstanding']:,}")
    print(f"  Total Debt: ${borrower1['total_debt_outstanding']:,}")
    print(f"  Years Employed: {borrower1['years_employed']}")
    print(f"\nPrediction:")
    print(f"  Probability of Default: {result1['probability_of_default']:.4f} ({result1['probability_of_default']*100:.2f}%)")
    print(f"  Expected Loss: ${result1['expected_loss']:,.2f}")
    print(f"  Expected Loss Rate: {result1['expected_loss_rate']*100:.2f}%")
    print(f"  Risk Category: {result1['risk_category']}")
    print(f"  Recommendation: {result1['recommendation']}")
    
    # Test Case 2: Medium-risk borrower
    print("\n--- Test Case 2: Medium-Risk Borrower ---")
    borrower2 = {
        'credit_lines_outstanding': 3,
        'loan_amt_outstanding': 35000,
        'total_debt_outstanding': 95000,
        'income': 65000,
        'years_employed': 4,
        'fico_score': 640
    }
    
    result2 = predict_expected_loss(borrower2)
    print(f"Borrower Profile:")
    print(f"  Income: ${borrower2['income']:,}")
    print(f"  FICO: {borrower2['fico_score']}")
    print(f"  Loan Request: ${borrower2['loan_amt_outstanding']:,}")
    print(f"  Total Debt: ${borrower2['total_debt_outstanding']:,}")
    print(f"  Years Employed: {borrower2['years_employed']}")
    print(f"\nPrediction:")
    print(f"  Probability of Default: {result2['probability_of_default']:.4f} ({result2['probability_of_default']*100:.2f}%)")
    print(f"  Expected Loss: ${result2['expected_loss']:,.2f}")
    print(f"  Expected Loss Rate: {result2['expected_loss_rate']*100:.2f}%")
    print(f"  Risk Category: {result2['risk_category']}")
    print(f"  Recommendation: {result2['recommendation']}")
    
    # Test Case 3: High-risk borrower
    print("\n--- Test Case 3: High-Risk Borrower ---")
    borrower3 = {
        'credit_lines_outstanding': 5,
        'loan_amt_outstanding': 30000,
        'total_debt_outstanding': 150000,
        'income': 45000,
        'years_employed': 2,
        'fico_score': 550
    }
    
    result3 = predict_expected_loss(borrower3)
    print(f"Borrower Profile:")
    print(f"  Income: ${borrower3['income']:,}")
    print(f"  FICO: {borrower3['fico_score']}")
    print(f"  Loan Request: ${borrower3['loan_amt_outstanding']:,}")
    print(f"  Total Debt: ${borrower3['total_debt_outstanding']:,}")
    print(f"  Years Employed: {borrower3['years_employed']}")
    print(f"\nPrediction:")
    print(f"  Probability of Default: {result3['probability_of_default']:.4f} ({result3['probability_of_default']*100:.2f}%)")
    print(f"  Expected Loss: ${result3['expected_loss']:,.2f}")
    print(f"  Expected Loss Rate: {result3['expected_loss_rate']*100:.2f}%")
    print(f"  Risk Category: {result3['risk_category']}")
    print(f"  Recommendation: {result3['recommendation']}")
    
    # Batch prediction
    print("\n" + "="*80)
    print("BATCH PREDICTION EXAMPLE")
    print("="*80)
    
    borrowers = [borrower1, borrower2, borrower3]
    batch_results = predict_expected_loss_batch(borrowers)
    
    print(f"\n{'Loan':<8} {'FICO':<8} {'Income':<12} {'Amount':<12} {'PD':<10} {'Exp. Loss':<15} {'Recommendation'}")
    print("-"*80)
    for i, (borrower, result) in enumerate(zip(borrowers, batch_results)):
        print(f"{i+1:<8} {borrower['fico_score']:<8} ${borrower['income']:<11,.0f} "
              f"${result['loan_amount']:<11,.0f} {result['probability_of_default']:<9.2%} "
              f"${result['expected_loss']:<14,.2f} {result['recommendation']}")
    
    # Portfolio metrics
    print("\n" + "="*80)
    print("PORTFOLIO METRICS")
    print("="*80)
    
    portfolio = calculate_portfolio_metrics(batch_results)
    print(f"\nNumber of Loans: {portfolio['num_loans']}")
    print(f"Total Exposure: ${portfolio['total_exposure']:,.2f}")
    print(f"Total Expected Loss: ${portfolio['total_expected_loss']:,.2f}")
    print(f"Portfolio EL Rate: {portfolio['portfolio_el_rate']*100:.2f}%")
    print(f"Average PD: {portfolio['average_pd']*100:.2f}%")
    print(f"\nRisk Distribution:")
    for category, count in portfolio['risk_distribution'].items():
        print(f"  {category} Risk: {count} loans")
    
    print("\n" + "="*80)
    print("✓ All demonstrations completed successfully!")
    print("✓ Function is ready for production use")
    print("\n" + "="*80 + "\n")
