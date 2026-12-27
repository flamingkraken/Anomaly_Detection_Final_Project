"""Kaggle kernel: run the WHOLE notebook (Parts 1-4: data, EDA, methods 1-4, comparison, characterisation, bonus).

The competition data is attached to the kernel (competition_sources), so nothing is downloaded to a laptop and the
data never leaves Kaggle. The code is cloned from GitHub at a fixed branch; the commit SHA is printed and saved.

Push from the repo root:   kaggle kernels push -p kaggle/part4
Get the outputs:           kaggle kernels output inbarkedem/kkbox-anomaly-part4 -p <folder>

Outputs (in /kaggle/working/outputs): executed.ipynb (the whole notebook),
part4_stats.md (aggregate tables only, no user IDs), the figures, and GIT_SHA.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = "https://github.com/flamingkraken/anomaly_detection_final_project"
BRANCH = os.environ.get("KKBOX_BRANCH", "soft-boundary-svdd")  # the last version this script fits
WORK = Path("/kaggle/working")
TMP = Path("/tmp/kkbox")  # outside /kaggle/working, so the competition data is never part of the kernel output
CODE = TMP / "code"
RAW = TMP / "raw"
OUT = WORK / "outputs"
WANTED = ["train_v2", "user_logs_v2", "transactions_v2", "transactions", "members_v3"]


def sh(*cmd: str, cwd: Path | None = None) -> str:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout


def find_input_files() -> dict[str, Path]:
    """Locate the v2 files under /kaggle/input (the mount layout differs between Kaggle versions)."""
    found: dict[str, Path] = {}
    for p in Path("/kaggle/input").rglob("*"):
        for w in WANTED:
            if p.is_file() and p.name.startswith(w + ".") and w not in found:
                found[w] = p
    missing = set(WANTED) - set(found)
    if missing:
        listing = "\n".join(str(p) for p in Path("/kaggle/input").rglob("*"))
        sys.exit(f"Missing input files {missing}. /kaggle/input contains:\n{listing}")
    return found


def extract(src: Path, dest: Path) -> None:
    """Copy or extract one input file into dest as <name>.csv."""
    if src.suffix == ".csv":
        os.symlink(src, dest / src.name)
    elif src.suffix == ".7z":
        import py7zr

        with py7zr.SevenZipFile(src) as z:
            z.extractall(dest)
    elif src.suffix == ".zip":
        shutil.unpack_archive(src, dest)
    else:
        sys.exit(f"Unknown format: {src}")
    for f in dest.rglob("*.csv"):  # some archives unpack into a sub-folder
        if f.parent != dest:
            f.replace(dest / f.name)


def main() -> None:
    t0 = time.time()
    sh("git", "clone", "--depth", "1", "-b", BRANCH, REPO, str(CODE))
    sha = sh("git", "rev-parse", "HEAD", cwd=CODE).strip()
    print("code commit", sha, flush=True)
    sh(sys.executable, "-m", "pip", "install", "-q", "-e", ".", "py7zr", "nbclient", "ipykernel", cwd=CODE)
    sys.path.insert(0, str(CODE))

    RAW.mkdir(parents=True, exist_ok=True)
    for name, path in find_input_files().items():
        print("input", name, path, f"{path.stat().st_size / 1e6:.0f} MB", flush=True)
        extract(path, RAW)
    for f in sorted(RAW.glob("*.csv")):
        print("raw", f.name, f"{f.stat().st_size / 1e6:.0f} MB", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "GIT_SHA").write_text(sha + "\n")
    os.environ.update(
        KKBOX_RAW_DIR=str(RAW),
        KKBOX_FIG_DIR=str(OUT / "figures"),
        KKBOX_PROC_DIR=str(TMP / "processed"),
        MPLBACKEND="Agg",
        KKBOX_DUCKDB_MEMORY="12GB",  # Kaggle CPU sessions have ~30 GB RAM; DuckDB spills to /tmp beyond this
    )

    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(CODE / "notebooks" / "anomaly_detection.ipynb", as_version=4)
    stats_cell = f"""
from pathlib import Path
parts = []
def add(title, obj, fmt=".4g"):
    parts.append(f"## {{title}}\\n\\n" + obj.to_markdown(floatfmt=fmt) + "\\n")
parts.append(f"# Part 4 statistics (commit {sha[:7]}, sample of {{SAMPLE_USERS or 'all'}} train users)\\n")
parts.append(f"Users: {{len(df):,}}; churn {{df[F.LABEL].mean():.4f}}; val churn {{y_val.mean():.4f}}; "
             f"test churn {{y_test.mean():.4f}}; X_tr {{X_tr.shape}}; behaviour cols {{len(beh_cols)}}\\n")
parts.append(f"PCA-10 variance {{pca10.explained_variance_ratio_.sum():.4f}}; DBSCAN knees {{knees}}; "
             f"GMM BIC best {{best_bic.to_dict()}}\\n")
add("Feature-group ablation (IF defaults, validation)", ablation)
add("Single-feature ROC-AUC (train)", single)
for nm in ["search_mad", "search_lof", "search_db", "search_if", "search_gmm", "search_svm"]:
    add(nm, globals()[nm])
add("GMM BIC", bic)
add("DBSCAN best summary", db_summary.to_frame())
add("DBSCAN at knee vs chosen eps", db_knee_summary)
parts.append(f"DBSCAN knee eps validation: PR-AUC {{average_precision_score(y_val, s_knee):.4f}}, "
             f"ROC-AUC {{roc_auc_score(y_val, s_knee):.4f}}\\n")
parts.append(f"GMM chosen K={{gmm.n_components}} {{gmm.covariance_type}}; BIC choice K={{int(best_bic.n_components)}} "
             f"{{best_bic.covariance_type}} test PR-AUC {{average_precision_score(y_test, s_bic):.4f}} "
             f"ROC-AUC {{roc_auc_score(y_test, s_bic):.4f}}\\n")
add("MAD: feature with largest |z| among flagged (test)", top_feature[flagged].value_counts().head(15).to_frame())
add("OC-SVM runtime", svm_runtime)
add("search_pca", search_pca)
add("search_ae", search_ae)
add("search_svdd", search_svdd)
parts.append(f"PCA k={{pca_det.n_components_}} ({{pca_det.n_components}}, {{pca_det.score_type}}); "
             f"AE {{ae.hidden}}->{{ae.bottleneck}} epochs {{len(ae.history_)}}; "
             f"SVDD rep_dim {{svdd.rep_dim}} pretrain {{len(svdd.pretrain_history_)}} epochs {{len(svdd.history_)}}\\n")
parts.append("PCA cumulative variance: "
             + ", ".join(f"{{v:.3f}}" for v in np.cumsum(full_pca.explained_variance_ratio_)[:25]) + "\\n")
add("AE history", hist_ae)
add("SVDD history", hist_svdd)
add("SVDD collapse stats (test)", collapse)
add("AE member histories (epochs, best epoch)", pd.DataFrame(
    [{{"seed": m.random_state, "epochs": len(m.history_),
       "best epoch": int(pd.DataFrame(m.history_)["holdout_loss"].idxmin()) + 1}} for m in ae_ens.members_]))
add("SVDD member histories (epochs)", pd.DataFrame(
    [{{"seed": m.random_state, "pretrain epochs": len(m.pretrain_history_), "epochs": len(m.history_)}}
     for m in svdd_ens.members_]))
add("Seed stability (validation)", stability.groupby("method", sort=False)[["val PR-AUC", "val ROC-AUC"]]
    .agg(["mean", "std", "min", "max"]))
add("Data-quality report", dq.set_index("check"), fmt=".10g")
add("Leakage report (by churn class)", leak.T)
add("Leak ablation (payment only)", leak_ablation)
add("Leak-free vs leaky (test)", leak_cmp)
add("Leaky (test, full)", leaky)
add("Main (test)", part3_main)
parts.append(f"Feature window: {{FEATURE_WINDOW}}; users {{len(df):,}}; observed days median "
             f"{{df['observed_days'].median()}}\\n")
add("Behaviour only (test)", part3_behaviour)
add("Part 4 summary (test)", summary)
add("Consensus (test)", consensus_row.set_index("method"))
add("Churn rate by number of methods flagging (top 5%)", by_votes)
add("Spearman of test scores", spearman, fmt=".3f")
add("Jaccard overlap of top 1%", overlap, fmt=".3f")
add("Anchor-after-March sensitivity", sens)
parts.append(f"late-anchor test users: {{int(late.sum())}} ({{late.mean():.4f}}); churn {{y_test[late].mean():.4f}} vs "
             f"{{y_test[~late].mean():.4f}}\\n")
add("K-means silhouette on flagged users", ks)
add("Cluster profile", profile.T)
add("Distinctive features", distinct)
add("Anomaly signs (lift)", lift, fmt=".3f")
add("Injected: ROC-AUC", inj_auc, fmt=".3f")
add("Injected: caught", inj_caught, fmt=".3f")
add("Scalability", timing)
add("Scalability slopes", slopes, fmt=".4g")
add("Input sd after preprocessing (train)", input_sd.to_frame(), fmt=".3f")
parts.append(f"age scale {{age_scale:.3f}}; test users {{len(y_test)}}; test churners {{int(y_test.sum())}}\\n")
add("PC1 loadings (main inputs)", pc1_loadings.head(12).to_frame(), fmt=".3f")
add("Old vs new preprocessing (inputs)", old_vs_new_inputs, fmt=".4g")
add("Reference rule (test)", reference_row.set_index("method"))
parts.append(f"reference rule flags {{rule_on.mean():.4f}} of test users; precision {{y_test[rule_on].mean():.4f}}; "
             f"recall {{rule_on[y_test == 1].mean():.4f}}\\n")
add("Bootstrap 95% intervals (test)", boot)
parts.append(f"AE - {{pca_det.name}} PR-AUC diff {{ae_minus_pca[0]:.4f}} "
             f"[{{ae_minus_pca[1]:.4f}}, {{ae_minus_pca[2]:.4f}}]\\n")
add("Within-group ROC-AUC (late anchor)", within)
parts.append(f"consensus flagged share per split: {{flag_by_split.round(5).to_dict()}}\\n")
add("Sign kinds (flagged)", kinds, fmt=".4g")
parts.append(f"at least one sign: flagged {{any_sign[is_anom].mean():.4f}}; "
             f"others {{any_sign[~is_anom].mean():.4f}}\\n")
parts.append(f"finer K-means split: k = {{K_FINE}}\\n")
add("Finer cluster profile", profile_fine.T)
add("Finer clusters: signs", lift_fine, fmt=".3f")
parts.append(f"short history (< 5 active days): flagged {{short_all[is_anom].mean():.4f}} vs others "
             f"{{short_all[~is_anom].mean():.4f}}; test users with >= 5 days {{long_te.mean():.4f}}\\n")
add("Short-history sensitivity", short_cmp)
add("Injected: ROC-AUC sd over seeds", inj_auc_sd, fmt=".3f")
add("Injected: caught sd over seeds", inj_caught_sd, fmt=".3f")
parts.append(f"injection: {{N_INJ}} per kind and seed, seeds {{INJ_SEEDS}}, violations {{violations}}; "
             f"real test users violations {{real_violations}}\\n")
add("search_soft", search_soft)
add("Soft-boundary Deep SVDD (test)", soft_cmp)
add("R2 in DBSCAN's 10 components", r2_db.to_frame(), fmt=".3f")
Path("{OUT / "part4_stats.md"}").write_text("\\n".join(parts))
"""
    nb.cells.append(nbformat.v4.new_code_cell(stats_cell))
    NotebookClient(
        nb, timeout=4 * 3600, kernel_name="python3", resources={"metadata": {"path": str(CODE / "notebooks")}}
    ).execute()
    nbformat.write(nb, OUT / "executed.ipynb")
    print(f"done in {time.time() - t0:.0f}s; outputs in {OUT}", flush=True)


if __name__ == "__main__":
    main()
