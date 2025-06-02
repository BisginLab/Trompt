"""Analyze the impact of vocabulary approaches on model performance."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse

def load_latest_results():
    """Load the most recent dual vocabulary results CSV."""
    csv_files = list(Path('.').glob('dual_vocabulary_results_*.csv'))
    
    if not csv_files:
        raise FileNotFoundError("No dual vocabulary results CSV files found!")
    
    # Get the most recent file
    latest_file = max(csv_files, key=lambda x: x.stat().st_mtime)
    print(f"Loading results from: {latest_file}")
    
    return pd.read_csv(latest_file)

def analyze_vocabulary_impact(df):
    """Analyze the impact of vocabulary choice on performance."""
    
    print("\n" + "="*80)
    print("VOCABULARY IMPACT ANALYSIS")
    print("="*80)
    
    # Focus on test results for final analysis
    test_df = df[df['Split'] == 'Test'].copy()
    
    # Convert metrics to numeric
    numeric_cols = ['ROC_AUC', 'PR_AUC', 'Accuracy', 'F1_Score', 'Precision', 'Recall']
    for col in numeric_cols:
        test_df[col] = pd.to_numeric(test_df[col])
    
    results = {}
    
    # Analyze each dataset size
    dataset_sizes = sorted(test_df['Dataset_Size'].unique())
    
    for size in dataset_sizes:
        size_df = test_df[test_df['Dataset_Size'] == size]
        realistic = size_df[size_df['Vocabulary_Approach'] == 'realistic']
        consistent = size_df[size_df['Vocabulary_Approach'] == 'consistent']
        
        if len(realistic) == 0 or len(consistent) == 0:
            print(f"⚠️  Missing results for {size} dataset")
            continue
        
        real_row = realistic.iloc[0]
        cons_row = consistent.iloc[0]
        
        # Calculate differences
        size_results = {
            'dataset_size': size,
            'realistic_categories': real_row['Total_Categories'],
            'consistent_categories': cons_row['Total_Categories'],
            'vocabulary_coverage': real_row['Total_Categories'] / cons_row['Total_Categories'] if cons_row['Total_Categories'] != 0 else 0,
        }
        
        # Calculate performance differences for each metric
        for metric in numeric_cols:
            real_val = real_row[metric]
            cons_val = cons_row[metric]
            diff = cons_val - real_val
            pct_change = (diff / real_val) * 100 if real_val != 0 else 0
            
            size_results[f'{metric}_realistic'] = real_val
            size_results[f'{metric}_consistent'] = cons_val
            size_results[f'{metric}_difference'] = diff
            size_results[f'{metric}_pct_change'] = pct_change
        
        results[size] = size_results
    
    return results

def print_vocabulary_impact_summary(results):
    """Print a detailed summary of vocabulary impact."""
    
    print("\n1. VOCABULARY COVERAGE ANALYSIS")
    print("-" * 50)
    
    for size, data in results.items():
        coverage = data['vocabulary_coverage']
        real_cats = data['realistic_categories']
        cons_cats = data['consistent_categories']
        
        print(f"\n{size.upper()} Dataset:")
        print(f"  Realistic vocabulary: {real_cats} categories")
        print(f"  Consistent vocabulary: {cons_cats} categories")
        print(f"  Coverage ratio: {coverage:.1%}")
        
        if coverage < 0.3:
            print(f"  📉 LOW coverage - realistic approach sees <30% of full vocabulary")
        elif coverage < 0.7:
            print(f"  📊 MEDIUM coverage - realistic approach sees 30-70% of full vocabulary")
        else:
            print(f"  📈 HIGH coverage - realistic approach sees >70% of full vocabulary")
    
    print("\n2. PERFORMANCE IMPACT ANALYSIS")
    print("-" * 50)
    
    metrics_to_analyze = ['ROC_AUC', 'Accuracy', 'F1_Score']
    
    for metric in metrics_to_analyze:
        print(f"\n{metric} Analysis:")
        print(f"{'Dataset':<8} {'Realistic':<10} {'Consistent':<10} {'Difference':<12} {'% Change':<10} {'Impact':<15}")
        print("-" * 75)
        
        total_improvements = 0
        total_degradations = 0
        
        for size, data in results.items():
            real_val = data[f'{metric}_realistic']
            cons_val = data[f'{metric}_consistent']
            diff = data[f'{metric}_difference']
            pct_change = data[f'{metric}_pct_change']
            
            # Classify impact
            if abs(diff) < 0.005:  # Less than 0.5% difference
                impact = "Minimal"
            elif diff > 0.01:  # More than 1% improvement
                impact = "Strong +"
                total_improvements += 1
            elif diff > 0.005:  # 0.5-1% improvement
                impact = "Moderate +"
                total_improvements += 1
            elif diff < -0.01:  # More than 1% degradation
                impact = "Strong -"
                total_degradations += 1
            elif diff < -0.005:  # 0.5-1% degradation
                impact = "Moderate -"
                total_degradations += 1
            else:
                impact = "Minimal"
            
            print(f"{size:<8} {real_val:<10.4f} {cons_val:<10.4f} {diff:<12.4f} {pct_change:<10.2f}% {impact:<15}")
        
        # Summary for this metric
        if total_improvements > total_degradations:
            print(f"   → CONSISTENT vocabulary generally performs better for {metric}")
        elif total_degradations > total_improvements:
            print(f"   → REALISTIC vocabulary generally performs better for {metric}")
        else:
            print(f"   → Mixed results - vocabulary choice impact varies by dataset size")
    
    print("\n3. OVERALL INSIGHTS")
    print("-" * 50)
    
    # Calculate average improvements across all metrics and sizes
    all_roc_diffs = [data['ROC_AUC_difference'] for data in results.values()]
    all_acc_diffs = [data['Accuracy_difference'] for data in results.values()]
    all_f1_diffs = [data['F1_Score_difference'] for data in results.values()]
    
    avg_roc_improvement = np.mean(all_roc_diffs)
    avg_acc_improvement = np.mean(all_acc_diffs)
    avg_f1_improvement = np.mean(all_f1_diffs)
    
    print(f"Average performance differences (Consistent - Realistic):")
    print(f"  ROC-AUC: {avg_roc_improvement:+.4f} ({avg_roc_improvement*100:+.2f}%)")
    print(f"  Accuracy: {avg_acc_improvement:+.4f} ({avg_acc_improvement*100:+.2f}%)")
    print(f"  F1-Score: {avg_f1_improvement:+.4f} ({avg_f1_improvement*100:+.2f}%)")
    
    # Determine overall recommendation
    if avg_roc_improvement > 0.01:
        print(f"\n🎯 RECOMMENDATION: Use CONSISTENT vocabulary approach")
        print(f"   Consistent vocabulary provides substantial performance improvements.")
        print(f"   This suggests that seeing the full categorical space during training is beneficial.")
    elif avg_roc_improvement < -0.01:
        print(f"\n🎯 RECOMMENDATION: Use REALISTIC vocabulary approach")
        print(f"   Realistic vocabulary provides better performance.")
        print(f"   This suggests that focusing on training split categories reduces overfitting.")
    else:
        print(f"\n🎯 RECOMMENDATION: Vocabulary choice has minimal impact")
        print(f"   Both approaches perform similarly. Use realistic approach for computational efficiency.")
    
    # Data scaling insights
    print(f"\n4. DATA SCALING INSIGHTS")
    print("-" * 50)
    
    if len(results) > 1:
        sizes_sorted = sorted(results.keys(), key=lambda x: {'10k': 1, '100k': 2, 'full': 3}.get(x, 0))
        
        print("Performance scaling with dataset size:")
        for i, size in enumerate(sizes_sorted):
            roc_realistic = results[size]['ROC_AUC_realistic']
            roc_consistent = results[size]['ROC_AUC_consistent']
            
            print(f"  {size}: Realistic={roc_realistic:.4f}, Consistent={roc_consistent:.4f}")
            
            if i > 0:
                prev_size = sizes_sorted[i-1]
                prev_realistic = results[prev_size]['ROC_AUC_realistic']
                prev_consistent = results[prev_size]['ROC_AUC_consistent']
                
                realistic_gain = roc_realistic - prev_realistic
                consistent_gain = roc_consistent - prev_consistent
                
                print(f"    Gains from {prev_size}: Realistic=+{realistic_gain:.4f}, Consistent=+{consistent_gain:.4f}")
        
        # Check if vocabulary approach effect changes with dataset size
        coverage_ratios = [results[size]['vocabulary_coverage'] for size in sizes_sorted]
        roc_differences = [results[size]['ROC_AUC_difference'] for size in sizes_sorted]
        
        correlation = np.corrcoef(coverage_ratios, roc_differences)[0, 1] if len(coverage_ratios) > 1 else 0
        
        print(f"\nVocabulary coverage vs performance correlation: {correlation:.3f}")
        if abs(correlation) > 0.7:
            if correlation > 0:
                print("  → Higher vocabulary coverage generally leads to better consistent performance")
            else:
                print("  → Lower vocabulary coverage favors realistic approach")
        else:
            print("  → No strong correlation between vocabulary coverage and performance difference")

def create_vocabulary_impact_plot(results):
    """Create visualizations for vocabulary impact analysis."""
    
    # Convert results to DataFrame for easier plotting
    plot_data = []
    for size, data in results.items():
        for approach in ['realistic', 'consistent']:
            row = {
                'Dataset_Size': size,
                'Approach': approach,
                'ROC_AUC': data[f'ROC_AUC_{approach}'],
                'Accuracy': data[f'Accuracy_{approach}'],
                'F1_Score': data[f'F1_Score_{approach}'],
                'Total_Categories': data[f'{approach}_categories']
            }
            plot_data.append(row)
    
    df = pd.DataFrame(plot_data)
    
    # Create comprehensive visualization
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Performance comparison by approach
    metrics = ['ROC_AUC', 'Accuracy', 'F1_Score']
    for i, metric in enumerate(metrics):
        ax = [ax1, ax2, ax3][i]
        
        sns.barplot(data=df, x='Dataset_Size', y=metric, hue='Approach', ax=ax)
        ax.set_title(f'{metric} by Vocabulary Approach')
        ax.set_ylabel(metric)
        ax.legend(title='Vocabulary Approach')
        
        # Add difference annotations
        for size in df['Dataset_Size'].unique():
            size_df = df[df['Dataset_Size'] == size]
            real_val = size_df[size_df['Approach'] == 'realistic'][metric].iloc[0]
            cons_val = size_df[size_df['Approach'] == 'consistent'][metric].iloc[0]
            diff = cons_val - real_val
            
            # Position annotation above the bars
            max_val = max(real_val, cons_val)
            ax.annotate(f'Δ{diff:+.3f}', 
                       xy=(list(df['Dataset_Size'].unique()).index(size), max_val + 0.01),
                       ha='center', fontsize=10, color='red' if diff > 0 else 'blue')
    
    # 4. Category count comparison
    category_data = []
    for size, data in results.items():
        category_data.append({
            'Dataset_Size': size,
            'Realistic_Categories': data['realistic_categories'],
            'Consistent_Categories': data['consistent_categories'],
            'Coverage_Ratio': data['vocabulary_coverage']
        })
    
    cat_df = pd.DataFrame(category_data)
    
    ax4.bar(cat_df['Dataset_Size'], cat_df['Realistic_Categories'], 
           alpha=0.7, label='Realistic', color='lightblue')
    ax4.bar(cat_df['Dataset_Size'], cat_df['Consistent_Categories'], 
           alpha=0.7, label='Consistent', color='lightcoral')
    
    ax4.set_title('Category Count by Approach')
    ax4.set_ylabel('Number of Categories')
    ax4.legend()
    
    # Add coverage ratio annotations
    for i, row in cat_df.iterrows():
        coverage = row['Coverage_Ratio']
        ax4.annotate(f'{coverage:.1%}', 
                    xy=(i, row['Consistent_Categories'] + 50),
                    ha='center', fontsize=10, color='green')
    
    plt.tight_layout()
    
    # Save plot
    timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    plot_filename = f'vocabulary_impact_analysis_{timestamp}.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nVisualization saved to: {plot_filename}")
    
    return plot_filename

def main():
    parser = argparse.ArgumentParser(description='Analyze vocabulary approach impact')
    parser.add_argument('--results_file', type=str, help='Specific results CSV file to analyze')
    args = parser.parse_args()
    
    try:
        # Load results
        if args.results_file:
            print(f"Loading results from: {args.results_file}")
            df = pd.read_csv(args.results_file)
        else:
            df = load_latest_results()
        
        # Analyze vocabulary impact
        results = analyze_vocabulary_impact(df)
        
        if not results:
            print("No valid results found for analysis!")
            return
        
        # Print detailed analysis
        print_vocabulary_impact_summary(results)
        
        # Create visualizations
        plot_filename = create_vocabulary_impact_plot(results)
        
        print(f"\n" + "="*80)
        print("ANALYSIS COMPLETE!")
        print("="*80)
        print(f"Key findings summarized above.")
        print(f"Visualization saved to: {plot_filename}")
        
        # Provide actionable recommendations
        print(f"\nACTIONABLE RECOMMENDATIONS:")
        print(f"1. For fair comparison with XGBoost/ExcelFormer:")
        print(f"   → Use CONSISTENT vocabulary approach (all models see same feature space)")
        
        print(f"2. For realistic deployment scenarios:")
        print(f"   → Use REALISTIC vocabulary approach (models adapt to available data)")
        
        print(f"3. For research papers:")
        print(f"   → Report BOTH approaches and discuss the difference")
        print(f"   → This provides valuable insights about embedding-based vs tree-based models")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()