"""Даунстрим-оценка качества представлений SolarDINO (iter6):

1. Linear Probing (линейный классификатор на замороженном Backbone)
   - Objectness (Фон vs Возмущение)
   - Structure (CIR vs CME)
   - 3-Class Coarse (Background, SIR_CIR, CME_ICME)
   - Subtype (Fast Forward vs Fast Reverse)
2. k-NN Classifier (k=5, k=20) для прямой оценки геометрии латентного пространства.
3. Сравнение с Untrained (Random) Backbone для верификации выигрыша self-supervised претрейна.
4. PCA-визуализация латентного пространства.
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
os.environ['MPLCONFIGDIR'] = '/tmp/mpl'
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, precision_score, recall_score, accuracy_score
from sklearn.decomposition import PCA

from iter6.dino_model import SolarTimeBackbone
from iter6.dataset import load_dino_data, SolarLabeledEvalDataset

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = ROOT / 'iter6/checkpoints'
REPORTS_DIR = ROOT / 'iter6/reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def extract_representations(model: SolarTimeBackbone, loader: DataLoader, device: str = 'cpu') -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_reps = []
    all_y_obj = []
    all_y_struct = []
    all_y_sub = []

    for x, y_obj, y_struct, y_sub in loader:
        x = x.to(device)
        reps = model(x)
        all_reps.append(reps.cpu().numpy())
        all_y_obj.append(y_obj.numpy())
        all_y_struct.append(y_struct.numpy())
        all_y_sub.append(y_sub.numpy())

    Z = np.concatenate(all_reps, axis=0)
    Y_obj = np.concatenate(all_y_obj, axis=0)
    Y_struct = np.concatenate(all_y_struct, axis=0)
    Y_sub = np.concatenate(all_y_sub, axis=0)
    return Z, Y_obj, Y_struct, Y_sub


def run_5fold_eval(Z: np.ndarray, y: np.ndarray, valid_mask: np.ndarray | None = None, is_multiclass: bool = False) -> dict[str, float]:
    """5-Fold CV Linear Probing и k-NN."""
    if valid_mask is not None:
        sub_Z = Z[valid_mask]
        sub_y = y[valid_mask]
    else:
        sub_Z = Z
        sub_y = y

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    linear_acc, linear_bal_acc, linear_f1 = [], [], []
    knn_acc, knn_bal_acc = [], []

    for train_idx, test_idx in skf.split(sub_Z, sub_y):
        X_tr, X_te = sub_Z[train_idx], sub_Z[test_idx]
        y_tr, y_te = sub_y[train_idx], sub_y[test_idx]

        # 1. Linear Probe (Logistic Regression)
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced')
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)

        linear_acc.append(accuracy_score(y_te, preds))
        linear_bal_acc.append(balanced_accuracy_score(y_te, preds))
        avg_type = 'macro' if is_multiclass else 'binary'
        linear_f1.append(f1_score(y_te, preds, average=avg_type, zero_division=0))

        # 2. k-NN Probe (k=15)
        knn = KNeighborsClassifier(n_neighbors=15)
        knn.fit(X_tr, y_tr)
        knn_preds = knn.predict(X_te)
        knn_acc.append(accuracy_score(y_te, knn_preds))
        knn_bal_acc.append(balanced_accuracy_score(y_te, knn_preds))

    return {
        'linear_acc': float(np.mean(linear_acc)),
        'linear_bal_acc': float(np.mean(linear_bal_acc)),
        'linear_f1': float(np.mean(linear_f1)),
        'knn_acc': float(np.mean(knn_acc)),
        'knn_bal_acc': float(np.mean(knn_bal_acc)),
    }


def evaluate_dino_representations(backbone_weights: Path | None = None, device: str = 'cpu') -> dict:
    print("Loading data for DINO representation evaluation...")
    X_time, y_obj, y_struct, y_sub = load_dino_data()

    dataset = SolarLabeledEvalDataset(X_time, y_obj, y_struct, y_sub, eval_len=96)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    # 1. Инициализация Pretrained DINO Backbone
    pretrained_backbone = SolarTimeBackbone(in_channels=12, d_model=128).to(device)
    if backbone_weights is not None and backbone_weights.exists():
        print(f"Loading pretrained backbone weights from {backbone_weights}...")
        pretrained_backbone.load_state_dict(torch.load(backbone_weights, map_location=device))
    else:
        print("Using current weights of backbone.")

    # 2. Инициализация Random (Untrained) Backbone для сравнения
    random_backbone = SolarTimeBackbone(in_channels=12, d_model=128).to(device)

    print("Extracting representations with Pretrained DINO Backbone...")
    Z_dino, Y_obj, Y_struct, Y_sub = extract_representations(pretrained_backbone, loader, device=device)

    print("Extracting representations with Random Backbone Baseline...")
    Z_rand, _, _, _ = extract_representations(random_backbone, loader, device=device)

    # Coarse 3-class target: 0=background, 1=SIR_CIR, 2=CME_ICME
    Y_coarse = np.zeros(len(Y_obj), dtype=int)
    Y_coarse[Y_struct == 0] = 1
    Y_coarse[Y_struct == 1] = 2

    # Оценка по трем ключевым задачам:
    print("\n--- Evaluating Linear Probes ---")
    results = {}

    for name, Z_feat in [('Pretrained DINO', Z_dino), ('Random Baseline', Z_rand)]:
        print(f"\nEvaluating: {name}")
        # Task 1: Objectness (Фон vs Событие)
        res_obj = run_5fold_eval(Z_feat, Y_obj)
        print(f"  [Objectness] Linear Bal Acc: {res_obj['linear_bal_acc']:.4f} | F1: {res_obj['linear_f1']:.4f} | kNN Bal Acc: {res_obj['knn_bal_acc']:.4f}")

        # Task 2: Structure (CIR vs CME) среди известных событий
        struct_mask = Y_struct >= 0
        res_struct = run_5fold_eval(Z_feat, Y_struct, valid_mask=struct_mask)
        print(f"  [Structure]  Linear Bal Acc: {res_struct['linear_bal_acc']:.4f} | F1: {res_struct['linear_f1']:.4f} | kNN Bal Acc: {res_struct['knn_bal_acc']:.4f}")

        # Task 3: 3-Class Coarse
        res_coarse = run_5fold_eval(Z_feat, Y_coarse, is_multiclass=True)
        print(f"  [3-Class]    Linear Bal Acc: {res_coarse['linear_bal_acc']:.4f} | Macro F1: {res_coarse['linear_f1']:.4f}")

        # Task 4: Subtype (FF vs FR)
        sub_mask = Y_sub >= 0
        res_sub = run_5fold_eval(Z_feat, Y_sub, valid_mask=sub_mask)
        print(f"  [Subtype]    Linear Bal Acc: {res_sub['linear_bal_acc']:.4f} | F1: {res_sub['linear_f1']:.4f}")

        results[name] = {
            'objectness': res_obj,
            'structure': res_struct,
            'coarse_3class': res_coarse,
            'subtype_ff_fr': res_sub,
        }

    # Построение графика сравнения DINO vs Random
    tasks = ['Objectness\n(Bal Acc)', 'Structure CIR/CME\n(Bal Acc)', '3-Class Macro\n(Macro F1)', 'FF vs FR Subtype\n(Bal Acc)']
    dino_scores = [
        results['Pretrained DINO']['objectness']['linear_bal_acc'],
        results['Pretrained DINO']['structure']['linear_bal_acc'],
        results['Pretrained DINO']['coarse_3class']['linear_f1'],
        results['Pretrained DINO']['subtype_ff_fr']['linear_bal_acc'],
    ]
    rand_scores = [
        results['Random Baseline']['objectness']['linear_bal_acc'],
        results['Random Baseline']['structure']['linear_bal_acc'],
        results['Random Baseline']['coarse_3class']['linear_f1'],
        results['Random Baseline']['subtype_ff_fr']['linear_bal_acc'],
    ]

    x_idx = np.arange(len(tasks))
    width = 0.35

    plt.figure(figsize=(10, 5))
    plt.bar(x_idx - width/2, dino_scores, width, label='Pretrained SolarDINO', color='tab:blue')
    plt.bar(x_idx + width/2, rand_scores, width, label='Random Untrained Backbone', color='gray', alpha=0.7)
    plt.ylabel('Score (5-Fold CV)')
    plt.title('Self-Supervised SolarDINO vs Random Backbone (Linear Probing)')
    plt.xticks(x_idx, tasks)
    plt.ylim(0, 1.20)
    for i in range(len(tasks)):
        plt.text(x_idx[i] - width/2, dino_scores[i] + 0.02, f"{dino_scores[i]:.3f}", ha='center', fontsize=9, fontweight='bold')
        plt.text(x_idx[i] + width/2, rand_scores[i] + 0.02, f"{rand_scores[i]:.3f}", ha='center', fontsize=9)
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    bench_plot = REPORTS_DIR / 'dino_vs_random_benchmark.png'
    plt.savefig(bench_plot, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved benchmark chart to {bench_plot}")

    # PCA визуализация латентного пространства
    pca = PCA(n_components=2)
    Z_2d = pca.fit_transform(Z_dino)

    plt.figure(figsize=(10, 6))
    classes_info = [
        (0, 'Background (Фон)', 'gray', 0.25, '.'),
        (1, 'SIR / CIR', 'tab:blue', 0.8, 'o'),
        (2, 'CME / ICME', 'tab:red', 0.8, '^'),
    ]
    for c_id, label, color, alpha, marker in classes_info:
        mask = Y_coarse == c_id
        plt.scatter(Z_2d[mask, 0], Z_2d[mask, 1], c=color, label=label, alpha=alpha, marker=marker, s=30 if c_id > 0 else 15)

    plt.title(f'SolarDINO Unsupervised Latent Space (PCA, EV: {pca.explained_variance_ratio_.sum()*100:.1f}%)')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    pca_plot = REPORTS_DIR / 'dino_representation_pca.png'
    plt.savefig(pca_plot, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved latent space PCA plot to {pca_plot}")

    with open(REPORTS_DIR / 'dino_eval_metrics.json', 'w') as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == '__main__':
    weights = CHECKPOINTS_DIR / 'solar_dino_backbone.pt'
    evaluate_dino_representations(weights if weights.exists() else None)
