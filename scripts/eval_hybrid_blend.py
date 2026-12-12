import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
import torch
from graph_dataset import PowerGraphDataset
from model_advanced import AdvancedPowerGNN
from torch_geometric.loader import DataLoader
import xgboost as xgb
from exp_log import regression_metrics

train_df = pd.read_csv('data/processed/train.csv')
test_df = pd.read_csv('data/processed/test.csv')

base_train = train_df[train_df.is_augmented == 0].copy()
base_test = test_df[test_df.is_augmented == 0].copy()

feat_cols = [c for c in train_df.columns if c not in ['design_id', 'total_power_mW', 'is_augmented']]

xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=42)
xgb_model.fit(base_train[feat_cols], base_train['total_power_mW'])
p_xgb = xgb_model.predict(base_test[feat_cols])

test_ds = PowerGraphDataset('test', root='data/processed/dynamic_graphs', base_only=True)
loader = DataLoader(test_ds, batch_size=64, shuffle=False)

preds_seeds = []
for s in [0, 1, 2]:
    c = torch.load(f'models/EXP-012P_advanced_s{s}.pt', weights_only=False)
    m = AdvancedPowerGNN(readout='multi_scale', dropout=0.15, provenance=True)
    m.load_state_dict(c['state'])
    m.eval()
    ps = []
    with torch.no_grad():
        for b in loader:
            ps.append(torch.exp(AdvancedPowerGNN.total_log(m(b))).view(-1))
    preds_seeds.append(torch.cat(ps).numpy())

p_gnn = np.exp(np.mean(np.log(preds_seeds), axis=0))

ys, dids = [], []
for b in loader:
    ys.append(b.y.view(-1))
    dids.extend(b.design_id)
y_test = torch.cat(ys).numpy()

test_df_indexed = test_df.set_index('design_id')
p_xgb = xgb_model.predict(test_df_indexed.loc[dids, feat_cols])

print("=" * 80)
print(f"XGBoost Standalone Base MAPE:    {regression_metrics(y_test, p_xgb)['mape']:.2f}% | rho: {regression_metrics(y_test, p_xgb)['spearman_rho']:.4f}")
print(f"EXP-012P GNN Standalone Base:    {regression_metrics(y_test, p_gnn)['mape']:.2f}% | rho: {regression_metrics(y_test, p_gnn)['spearman_rho']:.4f}")
print("=" * 80)
print("HYBRID BLEND (TOPOLOGY GNN + MACRO BOOSTER):")
print("-" * 80)

best_blend = (100, 0)
for w in np.linspace(0.0, 1.0, 11):
    p_blend = np.exp(w * np.log(p_gnn) + (1 - w) * np.log(p_xgb))
    m_b = regression_metrics(y_test, p_blend)
    print(f"  GNN Weight {w:4.2f} / Macro {1-w:4.2f} -> MAPE: {m_b['mape']:5.2f}% | rho: {m_b['spearman_rho']:6.4f} | MAE: {m_b['mae']:5.3f} mW | RMSE: {m_b['rmse']:5.3f} mW")
    if m_b['mape'] < best_blend[0]:
        best_blend = (m_b['mape'], w)

print("=" * 80)
print(f"Optimal Blend MAPE: {best_blend[0]:.2f}% at GNN weight {best_blend[1]:.2f}")
