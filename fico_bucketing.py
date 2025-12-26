"""
FICO Score Bucketing & Quantization System
===========================================
This module implements optimal bucketing strategies for credit scoring models.

Problem: Map continuous FICO scores (300-850) to discrete rating buckets
Goal: Find boundaries that best summarize the data and predict default risk

Two approaches implemented:
1. Mean Squared Error (MSE) Minimization
2. Log-Likelihood Maximization (more sophisticated)

Author: JPMorgan Chase Quantitative Research
Date: December 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class FICOBucketing:
    """
    Optimal FICO score bucketing using quantization techniques.
    
    This class finds optimal bucket boundaries that minimize prediction error
    or maximize likelihood of the observed default patterns.
    """
    
    def __init__(self, n_buckets=5):
        """
        Initialize FICO bucketing system.
        
        Parameters:
        -----------
        n_buckets : int
            Number of rating buckets to create (e.g., 5 for AAA, AA, A, BBB, BB)
        """
        self.n_buckets = n_buckets
        self.boundaries = None
        self.bucket_stats = None
        self.method = None
        
    def fit_mse(self, fico_scores, defaults):
        """
        Find optimal bucket boundaries by minimizing Mean Squared Error.
        
        MSE = (1/n) * Σ(Yi - Ŷi)²
        where Yi is actual default, Ŷi is bucket default rate
        
        Parameters:
        -----------
        fico_scores : array-like
            FICO scores (300-850)
        defaults : array-like
            Binary default indicators (1=default, 0=no default)
        
        Returns:
        --------
        self : FICOBucketing
            Fitted bucketing model
        """
        print("\n" + "="*80)
        print("FITTING FICO BUCKETS - MSE MINIMIZATION")
        print("="*80)
        
        self.method = 'MSE'
        fico_scores = np.array(fico_scores)
        defaults = np.array(defaults)
        
        print(f"\nDataset: {len(fico_scores):,} borrowers")
        print(f"FICO range: {fico_scores.min():.0f} - {fico_scores.max():.0f}")
        print(f"Overall default rate: {defaults.mean()*100:.2f}%")
        print(f"Target buckets: {self.n_buckets}")
        
        def mse_objective(boundaries):
            """Calculate MSE for given boundaries."""
            # Ensure boundaries are sorted and within valid range
            boundaries = np.sort(boundaries)
            boundaries = np.clip(boundaries, fico_scores.min(), fico_scores.max())
            
            # Add min and max boundaries
            full_boundaries = np.concatenate([[fico_scores.min()-1], boundaries, [fico_scores.max()+1]])
            
            # Assign scores to buckets
            bucket_assignments = np.digitize(fico_scores, full_boundaries) - 1
            
            # Calculate bucket default rates
            total_mse = 0
            for bucket_id in range(len(full_boundaries) - 1):
                mask = bucket_assignments == bucket_id
                if mask.sum() > 0:
                    bucket_default_rate = defaults[mask].mean()
                    # MSE: (actual - predicted)²
                    bucket_mse = np.mean((defaults[mask] - bucket_default_rate) ** 2)
                    total_mse += bucket_mse * mask.sum()
            
            return total_mse / len(fico_scores)
        
        # Initialize boundaries (equal quantiles)
        print("\n⏳ Optimizing bucket boundaries...")
        initial_boundaries = np.percentile(fico_scores, np.linspace(0, 100, self.n_buckets + 1)[1:-1])
        
        # Bounds: each boundary must be between min and max FICO
        bounds = [(fico_scores.min(), fico_scores.max())] * (self.n_buckets - 1)
        
        # Optimize using differential evolution (global optimization)
        result = differential_evolution(
            mse_objective,
            bounds,
            maxiter=100,
            popsize=15,
            seed=42,
            disp=False
        )
        
        self.boundaries = np.sort(result.x)
        final_mse = result.fun
        
        print(f"✅ Optimization complete!")
        print(f"   Final MSE: {final_mse:.6f}")
        
        # Calculate statistics for each bucket
        self._calculate_bucket_stats(fico_scores, defaults)
        
        return self
    
    def fit_loglikelihood(self, fico_scores, defaults):
        """
        Find optimal bucket boundaries by maximizing Log-Likelihood.
        
        LL(b₀,...,bₖ₋₁) = Σ[kᵢ ln pᵢ + (nᵢ - kᵢ) ln(1 - pᵢ)]
        
        where:
        - bᵢ = bucket boundaries
        - nᵢ = number of records in bucket i
        - kᵢ = number of defaults in bucket i
        - pᵢ = kᵢ/nᵢ = default probability in bucket i
        
        This accounts for both discretization roughness and default density.
        
        Parameters:
        -----------
        fico_scores : array-like
            FICO scores (300-850)
        defaults : array-like
            Binary default indicators (1=default, 0=no default)
        
        Returns:
        --------
        self : FICOBucketing
            Fitted bucketing model
        """
        print("\n" + "="*80)
        print("FITTING FICO BUCKETS - LOG-LIKELIHOOD MAXIMIZATION")
        print("="*80)
        
        self.method = 'Log-Likelihood'
        fico_scores = np.array(fico_scores)
        defaults = np.array(defaults)
        
        print(f"\nDataset: {len(fico_scores):,} borrowers")
        print(f"FICO range: {fico_scores.min():.0f} - {fico_scores.max():.0f}")
        print(f"Overall default rate: {defaults.mean()*100:.2f}%")
        print(f"Target buckets: {self.n_buckets}")
        
        def neg_loglikelihood(boundaries):
            """Calculate negative log-likelihood (to minimize)."""
            # Ensure boundaries are sorted and within valid range
            boundaries = np.sort(boundaries)
            boundaries = np.clip(boundaries, fico_scores.min(), fico_scores.max())
            
            # Add min and max boundaries
            full_boundaries = np.concatenate([[fico_scores.min()-1], boundaries, [fico_scores.max()+1]])
            
            # Assign scores to buckets
            bucket_assignments = np.digitize(fico_scores, full_boundaries) - 1
            
            # Calculate log-likelihood
            total_ll = 0
            epsilon = 1e-10  # Avoid log(0)
            
            for bucket_id in range(len(full_boundaries) - 1):
                mask = bucket_assignments == bucket_id
                if mask.sum() > 0:
                    n_i = mask.sum()  # Number of records
                    k_i = defaults[mask].sum()  # Number of defaults
                    p_i = k_i / n_i  # Default probability
                    
                    # Clip probability to avoid log(0)
                    p_i = np.clip(p_i, epsilon, 1 - epsilon)
                    
                    # Log-likelihood: k_i * ln(p_i) + (n_i - k_i) * ln(1 - p_i)
                    ll_bucket = k_i * np.log(p_i) + (n_i - k_i) * np.log(1 - p_i)
                    total_ll += ll_bucket
            
            return -total_ll  # Negative because we minimize
        
        # Initialize boundaries
        print("\n⏳ Optimizing bucket boundaries...")
        initial_boundaries = np.percentile(fico_scores, np.linspace(0, 100, self.n_buckets + 1)[1:-1])
        
        # Bounds
        bounds = [(fico_scores.min(), fico_scores.max())] * (self.n_buckets - 1)
        
        # Optimize using differential evolution
        result = differential_evolution(
            neg_loglikelihood,
            bounds,
            maxiter=100,
            popsize=15,
            seed=42,
            disp=False
        )
        
        self.boundaries = np.sort(result.x)
        final_ll = -result.fun
        
        print(f"✅ Optimization complete!")
        print(f"   Final Log-Likelihood: {final_ll:.2f}")
        
        # Calculate statistics
        self._calculate_bucket_stats(fico_scores, defaults)
        
        return self
    
    def _calculate_bucket_stats(self, fico_scores, defaults):
        """Calculate statistics for each bucket."""
        fico_scores = np.array(fico_scores)
        defaults = np.array(defaults)
        
        # Create full boundaries
        full_boundaries = np.concatenate([
            [fico_scores.min()-1], 
            self.boundaries, 
            [fico_scores.max()+1]
        ])
        
        # Assign to buckets
        bucket_assignments = np.digitize(fico_scores, full_boundaries) - 1
        
        # Calculate stats
        stats = []
        for i in range(self.n_buckets):
            mask = bucket_assignments == i
            
            if mask.sum() > 0:
                bucket_fico = fico_scores[mask]
                bucket_defaults = defaults[mask]
                
                stats.append({
                    'bucket_id': i + 1,
                    'min_fico': bucket_fico.min(),
                    'max_fico': bucket_fico.max(),
                    'count': mask.sum(),
                    'defaults': bucket_defaults.sum(),
                    'default_rate': bucket_defaults.mean(),
                    'avg_fico': bucket_fico.mean()
                })
            else:
                stats.append({
                    'bucket_id': i + 1,
                    'min_fico': np.nan,
                    'max_fico': np.nan,
                    'count': 0,
                    'defaults': 0,
                    'default_rate': 0,
                    'avg_fico': np.nan
                })
        
        self.bucket_stats = pd.DataFrame(stats)
    
    def predict(self, fico_scores):
        """
        Assign FICO scores to buckets.
        
        Parameters:
        -----------
        fico_scores : array-like
            FICO scores to bucket
        
        Returns:
        --------
        buckets : array
            Bucket assignments (1 to n_buckets, where 1 is best rating)
        """
        if self.boundaries is None:
            raise ValueError("Model not fitted. Call fit_mse() or fit_loglikelihood() first.")
        
        fico_scores = np.array(fico_scores)
        
        # Create full boundaries
        full_boundaries = np.concatenate([
            [fico_scores.min()-1000],  # Ensure all scores are captured
            self.boundaries,
            [fico_scores.max()+1000]
        ])
        
        # Assign to buckets (subtract 1 to get 0-indexed, then add 1 for 1-indexed)
        buckets = np.digitize(fico_scores, full_boundaries)
        
        return buckets
    
    def get_rating(self, fico_score, rating_labels=None):
        """
        Get credit rating for a FICO score.
        
        Parameters:
        -----------
        fico_score : float
            FICO score
        rating_labels : list, optional
            Custom rating labels (e.g., ['AAA', 'AA', 'A', 'BBB', 'BB'])
        
        Returns:
        --------
        str
            Credit rating
        """
        if rating_labels is None:
            rating_labels = [f"Rating {i+1}" for i in range(self.n_buckets)]
        
        bucket = self.predict([fico_score])[0]
        return rating_labels[bucket - 1]
    
    def print_summary(self):
        """Print summary of bucketing results."""
        if self.bucket_stats is None:
            raise ValueError("Model not fitted yet.")
        
        print("\n" + "="*80)
        print(f"FICO BUCKETING SUMMARY - {self.method} Method")
        print("="*80)
        
        print(f"\n📊 Bucket Boundaries: {[f'{b:.0f}' for b in self.boundaries]}")
        
        print("\n--- Bucket Statistics ---")
        print(f"\n{'Bucket':<8} {'FICO Range':<20} {'Count':<10} {'Defaults':<10} {'Default Rate':<15} {'Avg FICO':<10}")
        print("-" * 80)
        
        for _, row in self.bucket_stats.iterrows():
            fico_range = f"{row['min_fico']:.0f}-{row['max_fico']:.0f}"
            print(f"{row['bucket_id']:<8} "
                  f"{fico_range:<20} "
                  f"{row['count']:<10.0f} "
                  f"{row['defaults']:<10.0f} "
                  f"{row['default_rate']*100:<14.2f}% "
                  f"{row['avg_fico']:<10.0f}")
        
        print("\n" + "="*80)
    
    def visualize(self, fico_scores, defaults, save_path=None):
        """
        Visualize the bucketing results.
        
        Parameters:
        -----------
        fico_scores : array-like
            FICO scores
        defaults : array-like
            Default indicators
        save_path : str, optional
            Path to save the visualization
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'FICO Score Bucketing Analysis - {self.method} Method', 
                    fontsize=16, fontweight='bold')
        
        fico_scores = np.array(fico_scores)
        defaults = np.array(defaults)
        buckets = self.predict(fico_scores)
        
        # 1. FICO Distribution with Boundaries
        ax1 = axes[0, 0]
        ax1.hist(fico_scores, bins=50, alpha=0.6, color='blue', edgecolor='black', label='All Scores')
        ax1.hist(fico_scores[defaults==1], bins=50, alpha=0.6, color='red', edgecolor='black', label='Defaults')
        
        for boundary in self.boundaries:
            ax1.axvline(x=boundary, color='green', linestyle='--', linewidth=2)
        
        ax1.set_xlabel('FICO Score', fontsize=11)
        ax1.set_ylabel('Frequency', fontsize=11)
        ax1.set_title('FICO Distribution with Bucket Boundaries', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Default Rate by Bucket
        ax2 = axes[0, 1]
        bucket_ids = self.bucket_stats['bucket_id']
        default_rates = self.bucket_stats['default_rate'] * 100
        
        bars = ax2.bar(bucket_ids, default_rates, color='coral', alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Bucket (1=Best, {}=Worst)'.format(self.n_buckets), fontsize=11)
        ax2.set_ylabel('Default Rate (%)', fontsize=11)
        ax2.set_title('Default Rate by Bucket', fontsize=12, fontweight='bold')
        ax2.set_xticks(bucket_ids)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}%', ha='center', va='bottom', fontsize=9)
        
        # 3. Bucket Sizes
        ax3 = axes[1, 0]
        counts = self.bucket_stats['count']
        ax3.bar(bucket_ids, counts, color='skyblue', alpha=0.7, edgecolor='black')
        ax3.set_xlabel('Bucket', fontsize=11)
        ax3.set_ylabel('Number of Borrowers', fontsize=11)
        ax3.set_title('Bucket Size Distribution', fontsize=12, fontweight='bold')
        ax3.set_xticks(bucket_ids)
        ax3.grid(True, alpha=0.3, axis='y')
        
        # 4. Average FICO by Bucket
        ax4 = axes[1, 1]
        avg_ficos = self.bucket_stats['avg_fico']
        ax4.plot(bucket_ids, avg_ficos, 'o-', linewidth=2, markersize=10, color='purple')
        ax4.set_xlabel('Bucket', fontsize=11)
        ax4.set_ylabel('Average FICO Score', fontsize=11)
        ax4.set_title('Average FICO Score by Bucket', fontsize=12, fontweight='bold')
        ax4.set_xticks(bucket_ids)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n✓ Visualization saved to: {save_path}")
        
        return fig


def compare_methods(fico_scores, defaults, n_buckets=5):
    """
    Compare MSE and Log-Likelihood methods side by side.
    
    Parameters:
    -----------
    fico_scores : array-like
        FICO scores
    defaults : array-like
        Default indicators
    n_buckets : int
        Number of buckets
    
    Returns:
    --------
    dict
        Comparison results
    """
    print("\n" + "="*80)
    print("COMPARING BUCKETING METHODS")
    print("="*80)
    
    # Method 1: MSE
    model_mse = FICOBucketing(n_buckets=n_buckets)
    model_mse.fit_mse(fico_scores, defaults)
    
    # Method 2: Log-Likelihood
    model_ll = FICOBucketing(n_buckets=n_buckets)
    model_ll.fit_loglikelihood(fico_scores, defaults)
    
    # Compare boundaries
    print("\n" + "="*80)
    print("BOUNDARY COMPARISON")
    print("="*80)
    print(f"\nMSE Boundaries:           {[f'{b:.0f}' for b in model_mse.boundaries]}")
    print(f"Log-Likelihood Boundaries: {[f'{b:.0f}' for b in model_ll.boundaries]}")
    
    # Compare stats
    print("\n--- MSE Method ---")
    model_mse.print_summary()
    
    print("\n--- Log-Likelihood Method ---")
    model_ll.print_summary()
    
    return {
        'mse_model': model_mse,
        'll_model': model_ll
    }


# =============================================================================
# DEMONSTRATION WITH REAL DATA
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("FICO SCORE BUCKETING SYSTEM - DEMONSTRATION")
    print("="*80)
    
    # Load the JPMorgan loan data
    print("\n--- Loading Data ---")
    try:
        df = pd.read_csv('data/Task 3 and 4_Loan_Data.csv')
        print(f"✓ Loaded {len(df):,} loan records")
        
        fico_scores = df['fico_score'].values
        defaults = df['default'].values
        
        print(f"  FICO range: {fico_scores.min():.0f} - {fico_scores.max():.0f}")
        print(f"  Default rate: {defaults.mean()*100:.2f}%")
        
    except FileNotFoundError:
        print("⚠️  Loan data not found. Using synthetic data...")
        # Generate synthetic data
        np.random.seed(42)
        n_samples = 10000
        
        # Generate FICO scores
        fico_scores = np.random.normal(650, 80, n_samples)
        fico_scores = np.clip(fico_scores, 400, 850)
        
        # Generate defaults (higher FICO = lower default probability)
        default_prob = 1 / (1 + np.exp((fico_scores - 600) / 50))
        defaults = (np.random.random(n_samples) < default_prob).astype(int)
        
        print(f"✓ Generated {n_samples:,} synthetic records")
        print(f"  FICO range: {fico_scores.min():.0f} - {fico_scores.max():.0f}")
        print(f"  Default rate: {defaults.mean()*100:.2f}%")
    
    # Test different numbers of buckets
    print("\n" + "="*80)
    print("TESTING DIFFERENT BUCKET CONFIGURATIONS")
    print("="*80)
    
    for n_buckets in [3, 5, 7]:
        print(f"\n{'='*80}")
        print(f"Testing with {n_buckets} buckets")
        print(f"{'='*80}")
        
        # Fit using log-likelihood (more sophisticated)
        model = FICOBucketing(n_buckets=n_buckets)
        model.fit_loglikelihood(fico_scores, defaults)
        model.print_summary()
        
        # Create visualization
        model.visualize(
            fico_scores, 
            defaults, 
            save_path=f'outputs/fico_bucketing_{n_buckets}_buckets.png'
        )
    
    # Detailed comparison of methods
    print("\n" + "="*80)
    print("DETAILED METHOD COMPARISON (5 buckets)")
    print("="*80)
    
    results = compare_methods(fico_scores, defaults, n_buckets=5)
    
    # Save final model
    print("\n--- Saving Best Model ---")
    best_model = results['ll_model']  # Log-likelihood typically better
    
    import pickle
    with open('outputs/fico_bucketing_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    print("✓ Model saved to: outputs/fico_bucketing_model.pkl")
    
    # Example predictions
    print("\n" + "="*80)
    print("EXAMPLE CREDIT RATINGS")
    print("="*80)
    
    rating_labels = ['AAA (Excellent)', 'AA (Very Good)', 'A (Good)', 'BBB (Fair)', 'BB (Poor)']
    
    test_scores = [800, 750, 700, 650, 600, 550, 500]
    
    print(f"\n{'FICO Score':<15} {'Bucket':<10} {'Rating':<25} {'Est. Default Rate':<20}")
    print("-" * 70)
    
    for score in test_scores:
        bucket = best_model.predict([score])[0]
        rating = rating_labels[bucket - 1] if bucket <= len(rating_labels) else f"Rating {bucket}"
        default_rate = best_model.bucket_stats.loc[best_model.bucket_stats['bucket_id'] == bucket, 'default_rate'].values[0]
        
        print(f"{score:<15} {bucket:<10} {rating:<25} {default_rate*100:<19.2f}%")
    
    print("\n" + "="*80)
    print("✓ Bucketing analysis complete!")
    print("="*80 + "\n")
