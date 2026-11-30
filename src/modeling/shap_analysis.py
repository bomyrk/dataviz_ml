# src/modeling/shap_analysis.py
"""
Generate SHAP visualizations from the fitted XGBoost model.

Usage:
    python3 -m src.modeling.shap_analysis [--model xgboost] [--sample-size 5000]
"""
import argparse
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap

from . import config
from .preprocessing import INPUT_COLS, add_date_features


def parse_args():
    parser = argparse.ArgumentParser(description="Generate SHAP plots")
    parser.add_argument('--model', type=str, default='xgboost')
    parser.add_argument('--sample-size', type=int, default=5000)
    return parser.parse_args()


def main():
    args = parse_args()

    # ─── Load model and data ─────────────────────────────────────────────────
    model_path = config.MODELS_DIR / f"{args.model}.joblib"
    pipe = joblib.load(model_path)

    test = pd.read_csv(config.TEST_FILE, parse_dates=['Date'])
    test = add_date_features(test)

    # Transform through the fitted pipeline
    X_test = pipe.named_steps['preprocess'].transform(test[INPUT_COLS])
    y_test = (test['RainTomorrow'] == 'Yes').astype(int).values  # numpy

    feature_names = pipe.named_steps['preprocess'].get_feature_names_out().tolist()

    # Subset for speed
    n = min(args.sample_size, len(X_test))
    X_sample = X_test[:n]
    y_sample = y_test[:n]

    print(f"Model: {args.model} | Sample: {n} rows | Features: {len(feature_names)}")

    # ─── SHAP explainer ──────────────────────────────────────────────────────
    model = pipe.named_steps['model']
    booster = model.get_booster()
    booster.set_param({"base_score": 0.5})  # XGBoost 2.x fix

    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(X_sample)

    # For binary classification, shap_values may be a list of 2 arrays
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # positive class

    print(f"SHAP values shape: {shap_values.shape}")

    # ─── Output dir ──────────────────────────────────────────────────────────
    save_dir = config.REPORTS_DIR / "figures"
    save_dir.mkdir(parents=True, exist_ok=True)

    # ─── 1. Summary plot ─────────────────────────────────────────────────────
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                      max_display=20, show=False)
    plt.title(f'SHAP Summary — {args.model}')
    plt.tight_layout()
    plt.savefig(save_dir / f'shap_summary_{args.model}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Summary plot → {save_dir / f'shap_summary_{args.model}.png'}")

    # ─── 2. Global importance (mean |SHAP|) ──────────────────────────────────
    shap_abs_mean = np.abs(shap_values).mean(axis=0)
    imp_df = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': shap_abs_mean
    }).sort_values('mean_abs_shap', ascending=False).head(15).reset_index(drop=True)

    plt.figure(figsize=(9, 6))
    plt.barh(range(len(imp_df)), imp_df['mean_abs_shap'].values, color='#2c3e50')
    plt.yticks(range(len(imp_df)), imp_df['feature'].values)
    plt.xlabel('Mean |SHAP value|')
    plt.title(f'Global Feature Importance (SHAP) — {args.model}')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_dir / f'shap_importance_{args.model}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Importance → {save_dir / f'shap_importance_{args.model}.png'}")
    print(imp_df.to_string(index=False))

    # ─── 3. Dependence plots (top 2 features) ────────────────────────────────
    top2 = imp_df['feature'].tolist()[:2]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, feat in zip(axes, top2):
        shap.dependence_plot(feat, shap_values, X_sample,
                             feature_names=feature_names, ax=ax, show=False)
        ax.set_title(f'SHAP Dependence — {feat}')
    plt.tight_layout()
    plt.savefig(save_dir / f'shap_dependence_{args.model}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Dependence → {save_dir / f'shap_dependence_{args.model}.png'}")

    # ─── 4. Interaction plot (top 2 features) ────────────────────────────────
    if len(top2) == 2:
        fig = shap.dependence_plot(top2[0], shap_values, X_sample,
                                   interaction_index=top2[1],
                                   feature_names=feature_names, show=False)
        plt.title(f'Interaction: {top2[0]} × {top2[1]}')
        plt.tight_layout()
        plt.savefig(save_dir / f'shap_interaction_{args.model}.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Interaction → {save_dir / f'shap_interaction_{args.model}.png'}")

    # ─── 5. Force plot (one rainy + one dry prediction) ──────────────────────
    for label, cls in [('rain', 1), ('no_rain', 0)]:
        idxs = np.where(y_sample == cls)
        if len(idxs[0]) == 0:
            continue
        idx = idxs[0][0]

        fig = shap.force_plot(
            explainer.expected_value,
            shap_values[idx],
            X_sample[idx],
            feature_names=feature_names,
            matplotlib=True,
            show=False
        )
        fig.suptitle(f'SHAP Force Plot — {"Rain" if cls else "No Rain"}')
        plt.savefig(save_dir / f'shap_force_{label}_{args.model}.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Force ({label}) → {save_dir / f'shap_force_{label}_{args.model}.png'}")

    print(f"\nDone. All plots in {save_dir}/")


if __name__ == "__main__":
    main()   
