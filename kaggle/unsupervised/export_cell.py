# ruff: noqa: F821  (runs as the last cell of the notebook: the names below are the notebook's)
"""Export every result table of the notebook to numbers.json (path in KKBOX_EXPORT)."""

import os

from src import export

wide = eda.describe_with_skew(df)
tables = {
    "quality": dq, "leak": leak.T, "describe": wide, "missing": eda.missing_share(df), "splits": eda.split_summary(df, {"train": idx_train, "validation": idx_val, "test": idx_test}),
    "rare": rare, "by_label": eda.by_label(df), "input_sd": input_sd,
    "search_mad": search_mad, "search_knn": search_knn, "search_lof": search_lof, "search_db": search_db, "search_if": search_if,
    "bic": bic, "search_svm": search_svm, "search_pca": search_pca, "search_ae": search_ae, "search_svdd": search_svdd,
    "mad_features": top_feature, "spe_share": spe_share, "spe_t2": spe_t2, "loadings": loadings, "collapse": collapse,
    "k_users": k_users, "removal": removal, "gain": gain, "oc": oc, "oc_kind": oc_kind.reset_index(), "power_by_kind": power_by_kind,
    "power": pd.DataFrame({"power": power, "sd": power_sd}), "stability": stability, "spearman": spearman, "overlap": overlap,
    "votes": vote_counts, "decision": decision, "own": own, "ks": ks, "profile": profile.T, "profile_fine": profile_fine.T,
    "lift": lift, "lift_fine": lift_fine, "kinds": kinds, "main": pd.DataFrame([E.evaluate(n, y_test, s, FLAG_FRAC, seconds[n]) for n, s in scores_te.items()]).set_index("method"),
    "baselines": E.results_table([], y_test, FLAG_FRAC), "boot": boot, "single": single, "groups": groups, "rule": rule,
    "consensus": consensus_row, "by_votes": by_votes, "churn_kind": churn_kind, "churn_sign": churn_sign, "late": sens,
    "timing": timing, "slopes": slopes, "leaky": leak_cmp, "scaling": old_vs_new,
}  # fmt: skip
conf = {}
for n, s in scores_te.items():
    flag_ = E.threshold_top_frac(s, FLAG_FRAC)
    conf[n] = {"TP": int((flag_ & y_test).sum()), "FP": int((flag_ & (1 - y_test)).sum()),
               "FN": int(((1 - flag_) & y_test).sum()), "TN": int(((1 - flag_) & (1 - y_test)).sum())}  # fmt: skip
tables["confusion"] = pd.DataFrame(conf).T
scalars = {
    "run": os.environ.get("KKBOX_RUN", "local"), "users": len(df), "inputs": X_tr.shape[1], "test_users": len(y_test),
    "test_churners": int(y_test.sum()), "pca10_variance": pca10.explained_variance_ratio_.sum(), "knee": knee_eps,
    "db_clusters": db.n_clusters_, "gmm_k": int(best_bic["n_components"]), "gmm_cov": best_bic["covariance_type"],
    "pca_k": pca_det.n_components_, "ae_epochs": len(hist_ae), "svdd_epochs": len(hist_svdd), "k_users": K_USERS,
    "n_injected": N_INJ, "violations": violations, "real_violations": real_violations, "best": BEST,
    "flagged": int(is_anom.sum()), "k_anom": K_ANOM, "k_fine": K_FINE, "sign_flagged": any_sign[is_anom].mean(),
    "sign_others": any_sign[~is_anom].mean(), "short_flagged": short_all[is_anom].mean(), "short_others": short_all[~is_anom].mean(),
    "rule_flags": auto_off.mean(), "rule_precision": y_test[auto_off].mean(), "rule_recall": auto_off[y_test == 1].mean(),
    "late_users": int(late.sum()), "late_share": late.mean(), "late_churn": y_test[late].mean(), "other_churn": y_test[~late].mean(),
    "leak_pay": leak_pay["leaky"], "clean_pay": leak_pay["leak-free"], "observed_days": df["observed_days"].median(),
    "age_scale": age_scale, "heavy_flagged": int((signs["heavy day (> 20 h)"].to_numpy() & is_anom).sum()),
    **{f"cumvar{i}": v for i, v in enumerate(cumvar, 1)}, **{f"flag_{k}": v for k, v in flag_by_split.items()},
}  # fmt: skip
export.save(os.environ["KKBOX_EXPORT"], tables, scalars)
print(len(tables), "tables exported")
