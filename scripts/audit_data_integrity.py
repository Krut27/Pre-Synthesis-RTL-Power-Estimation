"""Quick data integrity audit - writes to stdout."""
import pandas as pd, numpy as np, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

print("=== TRAIN ===")
df = pd.read_csv('data/processed/train.csv')
print('shape:', df.shape)
print('NaN total:', df.isnull().sum().sum())
nan_cols = df.isnull().sum()
print('NaN per col:', nan_cols[nan_cols>0].to_dict())
print('Neg power:', (df['total_power_mW'] < 0).sum())
print('Zero power:', (df['total_power_mW'] == 0).sum())
print('Dup design_id:', df['design_id'].duplicated().sum())
print('Power range:', round(df['total_power_mW'].min(),4), '-', round(df['total_power_mW'].max(),4))
if 'is_augmented' in df.columns:
    print('is_augmented unique:', sorted(df['is_augmented'].unique()))
else:
    print('is_augmented: MISSING')

print()
print("=== TEST ===")
t = pd.read_csv('data/processed/test.csv')
print('shape:', t.shape)
print('NaN:', t.isnull().sum().sum())
print('Neg power:', (t['total_power_mW'] < 0).sum())
print('Dup design_id:', t['design_id'].duplicated().sum())
print('Cols in train not test:', sorted(set(df.columns) - set(t.columns)))
print('Cols in test not train:', sorted(set(t.columns) - set(df.columns)))

print()
print("=== BLIND 1000 ===")
try:
    b1 = pd.read_csv('data/custom/blind_dataset_1000.csv')
    print('shape:', b1.shape)
    print('NaN:', b1.isnull().sum().sum())
    print('Missing cols vs train:', sorted(set(df.columns) - set(b1.columns)))
    print('Has power:', 'total_power_mW' in b1.columns)
    if 'total_power_mW' in b1.columns:
        print('Neg power:', (b1['total_power_mW'] < 0).sum())
except Exception as e:
    print('ERROR:', e)

print()
print("=== TRICKY 1500 ===")
try:
    b2 = pd.read_csv('data/custom/tricky_blind_dataset_1500.csv')
    print('shape:', b2.shape)
    print('NaN:', b2.isnull().sum().sum())
    print('Missing cols vs train:', sorted(set(df.columns) - set(b2.columns)))
    print('Has power:', 'total_power_mW' in b2.columns)
except Exception as e:
    print('ERROR:', e)

print()
print("=== PT FILES ===")
pt_dir = 'data/processed/dynamic_graphs/test'
if os.path.exists(pt_dir):
    pts = [f for f in os.listdir(pt_dir) if f.endswith('.pt')]
    print('PT count:', len(pts))
    te = pd.read_csv('data/processed/test.csv')
    print('Test CSV rows:', len(te))
    print('Match:', len(pts)==len(te))
    if len(pts) > 0:
        # check a sample
        import torch
        sample = torch.load(os.path.join(pt_dir, pts[0]), weights_only=False)
        print('Sample PT keys:', [k for k in sample.keys()])
        print('Sample x shape:', sample.x.shape if hasattr(sample, 'x') else 'NO X')
        print('Sample edge_index shape:', sample.edge_index.shape if hasattr(sample, 'edge_index') else 'NO EDGE_INDEX')
else:
    print('PT dir missing:', pt_dir)

print()
print("=== TRAIN COLUMN LIST ===")
print(list(df.columns))
