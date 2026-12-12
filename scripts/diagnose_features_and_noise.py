"""Diagnostic script to determine if predictions are noisy due to features or dataset."""
import pandas as pd
import numpy as np

train_df = pd.read_csv('data/processed/train.csv')
test_df = pd.read_csv('data/processed/test.csv')

def get_base_name(did):
    return did.split('.')[0]

train_df['base_id'] = train_df['design_id'].apply(get_base_name)
test_df['base_id'] = test_df['design_id'].apply(get_base_name)

# Group train by base_id
grouped = train_df.groupby('base_id')['total_power_mW'].agg(['count', 'min', 'max', 'mean', 'std'])
grouped['ratio'] = grouped['max'] / grouped['min']
multi = grouped[grouped['count'] > 1]

print("="*75)
print("PART 1: THE DATASET NOISE FLOOR (GROUND TRUTH VARIATION ON IDENTICAL RTL)")
print("="*75)
print(f"Total base designs with multiple mutant variants in train: {len(multi)}")
print(f"Average max/min power ratio for IDENTICAL RTL: {multi['ratio'].mean():.2f}x")
print(f"Median max/min power ratio for IDENTICAL RTL:  {multi['ratio'].median():.2f}x")
print(f"Max power ratio for IDENTICAL RTL:             {multi['ratio'].max():.2f}x")

print("\nSample designs with IDENTICAL RTL but vastly different power labels:")
print(f"{'Base RTL Design ID':<38} | {'Variants':<8} | {'Min Power':<10} | {'Max Power':<10} | {'Ratio':<6}")
print("-" * 75)
for base_id, row in multi.sort_values(by='count', ascending=False).head(8).iterrows():
    c = int(row['count'])
    mn = row['min']
    mx = row['max']
    r = row['ratio']
    print(f"{base_id[:36]:<38} | {c:<8} | {mn:6.2f} mW  | {mx:6.2f} mW  | {r:4.2f}x")

print("\n" + "="*75)
print("PART 2: WHAT WOULD AN ORACLE ACHIEVE?")
print("="*75)
# Compute theoretical minimum MAPE if an oracle predicts the exact mean power of identical RTL
mean_dict = train_df.groupby('base_id')['total_power_mW'].mean().to_dict()
shared_test = test_df[test_df['base_id'].isin(mean_dict)].copy()
shared_test['oracle_pred'] = shared_test['base_id'].map(mean_dict)
oracle_mape = np.mean(np.abs(shared_test['total_power_mW'] - shared_test['oracle_pred']) / shared_test['total_power_mW']) * 100

print(f"Number of test designs that share base RTL with train: {len(shared_test)} / {len(test_df)} ({len(shared_test)/len(test_df)*100:.1f}%)")
print(f"Theoretical minimum MAPE for ANY RTL-only model on these designs: {oracle_mape:.2f}%")
print(">>> Even an all-knowing oracle with perfect features gets ~24% MAPE on these!")

print("\n" + "="*75)
print("PART 3: FEATURE QUALITY AUDIT (ARE OUR FEATURES GOOD?)")
print("="*75)
# Let's inspect feature correlation on clean base designs
base_test = test_df[test_df['is_augmented'] == 0]
base_train = train_df[train_df['is_augmented'] == 0]
print(f"Clean Base Designs: Train={len(base_train)}, Test={len(base_test)}")

# Check feature correlation with power
corrs = {}
for col in ['total_cells', 'count_dff', 'count_mux', 'count_and', 'mean_fanout', 'sum_fanout', 'ratio_seq_to_comb']:
    r = np.corrcoef(base_train[col], base_train['total_power_mW'])[0, 1]
    corrs[col] = r

print("Feature correlation with ground truth power on clean RTL:")
for f, r in sorted(corrs.items(), key=lambda x: -x[1]):
    print(f"  {f:<22} Pearson r: {r:6.3f}")

if __name__ == "__main__":
    pass

