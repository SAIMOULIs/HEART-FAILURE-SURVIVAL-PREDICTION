# src/lime_explain.py — fixed feature mismatch
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUTPUT_DIR, RANDOM_STATE


def run_lime_explanation(model, X_train, X_test, feature_names,
                          n_samples=4, output_dir=None):
    try:
        import lime, lime.lime_tabular
    except ImportError:
        print("\n  LIME not installed — run: pip install lime"); return

    if output_dir is None:
        output_dir = OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    print("\n── LIME Explainability ───────────────────────")

    # Detect actual feature count from training data
    n_features = X_train.shape[1]
    feat_names = feature_names[:n_features]  # trim to match

    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train,
        feature_names=feat_names,
        class_names=["No Disease","Disease"],
        mode="classification",
        random_state=RANDOM_STATE
    )

    probs = model.predict_proba(X_test)[:,1]
    preds = (probs >= 0.5).astype(int)

    # Select 4 representative patients
    d_idx  = np.where(preds == 1)[0]
    nd_idx = np.where(preds == 0)[0]
    sel    = []
    if len(d_idx)  > 0: sel.append(int(d_idx[0]))
    if len(nd_idx) > 0: sel.append(int(nd_idx[0]))
    sel.append(int(np.argmax(probs)))
    sel.append(int(np.argmin(probs)))
    sel = list(dict.fromkeys(sel))[:n_samples]

    all_weights = {}
    for i, idx in enumerate(sel):
        patient = X_test[idx]
        prob    = probs[idx]
        label   = "Disease" if prob >= 0.5 else "No Disease"
        print(f"  Patient {i+1}: {label} ({prob:.3f})")

        try:
            exp = explainer.explain_instance(
                data_row=patient,
                predict_fn=model.predict_proba,
                num_features=min(10, n_features),
                num_samples=500
            )
        except Exception as e:
            print(f"    Error: {e}"); continue

        for feat, w in exp.as_list():
            all_weights.setdefault(feat, []).append(abs(w))

        exp_list = exp.as_list()
        features = [e[0][:35] for e in exp_list]
        weights  = [e[1]      for e in exp_list]
        colors   = ["#E74C3C" if w > 0 else "#27AE60" for w in weights]

        fig, ax = plt.subplots(figsize=(10,5))
        ax.barh(features, weights, color=colors, edgecolor="white", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"LIME — Patient {i+1}  |  {label} ({prob:.3f})",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Feature weight  (Red=toward Disease  Green=toward No Disease)",
                      fontsize=10)
        plt.tight_layout()
        p = os.path.join(output_dir, f"lime_patient_{i+1}.png")
        plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
        print(f"    Saved → {p}")

    if all_weights:
        avg   = {f: np.mean(v) for f, v in all_weights.items()}
        items = sorted(avg.items(), key=lambda x: x[1], reverse=True)[:12]
        feats = [it[0][:30] for it in items][::-1]
        vals  = [it[1]      for it in items][::-1]
        colors2 = plt.cm.Blues(np.linspace(0.4,0.9,len(vals)))
        fig, ax = plt.subplots(figsize=(10,6))
        ax.barh(feats, vals, color=colors2, edgecolor="white", linewidth=0.5)
        for i, v in enumerate(vals):
            ax.text(v+0.0005, i, f"{v:.4f}", va="center", fontsize=9)
        ax.set_title("LIME Feature Importance Summary",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Average |LIME Weight|", fontsize=11)
        plt.tight_layout()
        sp = os.path.join(output_dir, "lime_summary.png")
        plt.savefig(sp, dpi=150, bbox_inches="tight"); plt.close()
        print(f"  Summary saved → {sp}")

    print("  LIME complete")
