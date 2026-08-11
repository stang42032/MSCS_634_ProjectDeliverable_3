# MSCS 634 — Project Deliverable 3: Classification, Clustering, and Pattern Mining

## Dataset

Same dataset as Deliverables 1–2: the **Diamonds dataset** (53,940 records → 53,772 after cleaning).

## 1. Classification — Predicting Cut Quality

**Target:** `cut` (5 ordinal classes: Fair, Good, Very Good, Premium, Ideal). Chosen because Deliverable 1's EDA found cut is entangled with size in a non-obvious way (the Simpson's-paradox finding), making it a genuinely non-trivial target rather than a trivially separable one.

**Models:** Decision Tree and k-Nearest Neighbors (k=5), both trained on standardized `carat`, `depth`, `table`, `price`, `volume`, `color_enc`, `clarity_enc`.

**Hyperparameter tuning:** GridSearchCV (5-fold stratified CV, scored on macro-F1) over the Decision Tree's `max_depth` (4–12, None), `min_samples_leaf` (1/5/10/20), and `criterion` (gini/entropy). Stratified folds were used to preserve class proportions given the imbalance toward Ideal-cut stones.

**Best parameters found:** `criterion='gini'`, `max_depth=12`, `min_samples_leaf=20` (best CV macro-F1: 0.719).

### Results (held-out test set)

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Decision Tree (default) | 0.6496 | 0.6522 | 0.6504 |
| **Decision Tree (tuned)** | **0.7426** | **0.7277** | **0.7261** |
| k-NN (k=5) | 0.6658 | 0.6292 | 0.6461 |

Tuning lifted the Decision Tree's accuracy by ~9 points and macro-F1 by ~7.5 points over the untuned tree, and it clearly outperformed k-NN on every metric. Confusion matrices (in the notebook) show that nearly all misclassification happens between **adjacent** grades (Premium ↔ Ideal, Very Good ↔ Premium) — consistent with cut being an ordinal spectrum where neighboring grades are hard to distinguish even for human graders. ROC-AUC (one-vs-rest, multi-class) was consistently highest for the two extreme classes (Fair, Ideal) and lowest for the middle grades, for the same reason.

## 2. Clustering — Market Segments by Size and Price

**Model:** K-Means on standardized `carat`, `price`, `depth`, `table`, `volume` — deliberately excluding `cut`/`color`/`clarity` to see what structure emerges from size/price alone.

**Choosing k:** the elbow method and silhouette score (tested k=2–8 on a 10,000-row sample) both supported **k=4** as a good balance between compactness and interpretability.

### Cluster profile (k=4, fit on full cleaned dataset)

| Cluster | Mean carat | Mean price | Count | Description |
|---|---|---|---|---|
| 1 | 0.45 | $1,312 | 24,592 | Small, budget diamonds — by far the largest segment |
| 0 | 0.68 | $2,638 | 8,878 | Small-to-medium, mid-range price |
| 2 | 1.06 | $5,475 | 14,119 | Medium-large, upper-mid price |
| 3 | 1.75 | $12,682 | 6,183 | Large, premium stones — the smallest segment |

**Key finding:** the four clusters line up almost perfectly along a single carat/price continuum. `depth` and `table` stay in a narrow band (60–62.5% / 56–60%) across all four clusters and contribute little to separating them — confirming, in a fully unsupervised way and without ever seeing quality-grade labels, the same "size dominates" pattern the regression models found in Deliverable 2. This means the market segments cleanly by size/price tier first, with grade differences operating *within* each tier rather than creating separate segments of their own.

## 3. Association Rule Mining

**Method:** Apriori (`mlxtend`), with `cut`, `color`, `clarity`, and tercile-binned `carat`/`price` treated as items in one "transaction" per diamond. 53,772 transactions, 26 items, `min_support=0.02` → 322 frequent itemsets → 722 rules at `lift > 1.2`.

### Selected high-lift rules involving price tier

| Antecedent | Consequent | Confidence | Lift |
|---|---|---|---|
| Carat_High, Clarity_SI1 | Color_H, Price_High | 0.254 | 3.85 |
| Carat_High, Color_H | Clarity_SI1, Price_High | 0.322 | 3.50 |
| Carat_High, Color_G | Cut_Ideal, Price_High | 0.372 | 3.42 |
| Carat_Med, Clarity_VS1 | Cut_Ideal, Price_Med | 0.417 | 3.17 |
| Carat_Low, Cut_Premium | Clarity_VS2, Price_Low | 0.252 | 3.28 |

**Interpretation:**
- Rules combining `Carat_High` with a specific grade consistently outperform `Carat_High` alone (lift 3.07 for size alone vs. 3.2–3.9 for size + grade) — grade adds a real, measurable boost in predicting price tier on top of size, echoing the "conditional on carat" effect behind the Simpson's paradox in Deliverable 1.
- Rules anchored on `Carat_Low` reliably point to `Price_Low` with moderate confidence but comparatively lower lift, because low price is already the most likely outcome for small stones regardless of grade — exactly the kind of "unsurprising" high-confidence rule that lift correctly discounts.

### Real-World Applications

- **Pricing and inventory strategy:** high-lift attribute combinations (e.g., large + Ideal cut + specific color) can guide which stones a jeweler prioritizes sourcing or promoting.
- **Anomaly / quality-control flagging:** a diamond whose attribute combination strongly implies one price tier but is listed at another can be flagged for manual review — a practical complement to the regression model from Deliverable 2.
- **Catalog tagging and recommendations:** frequent, high-confidence attribute bundles are natural candidates for "customers also consider" groupings in a retail catalog.

## Overall Takeaway

All three techniques in this deliverable converge on the theme that has run through the whole project: **carat/size is the dominant signal**, and **quality grades matter as a secondary, conditional effect on top of size** — visible in the classification confusion patterns (adjacent grades confused, extremes well separated), the clustering structure (a clean size/price continuum with depth/table barely differentiating), and the association rules (grade + size combinations beating size alone in lift).

## Challenges and How They Were Addressed

- **Multi-class ROC curves:** ROC is inherently binary. Addressed with a one-vs-rest approach (`label_binarize` + macro-averaged AUC), plotting one curve per class per model so per-class separability is visible rather than collapsed into a single number.
- **Class imbalance in `cut`:** stratified train/test split and stratified k-fold CV were used throughout, and macro-F1 (not just accuracy) was reported so the tuning and evaluation weren't dominated by the majority (Ideal) class.
- **Choosing the number of clusters objectively:** rather than picking k by eye, both the elbow method and silhouette score were computed across a range of k and compared before selecting k=4, and the resulting cluster profile was checked against the raw feature means to confirm the clusters were interpretable, not just numerically distinct.
- **Making association rules actionable rather than just numerous:** 722 rules passed the lift threshold, too many to inspect manually. Addressed by filtering to rules with a price-tier consequent (the most business-relevant target) and sorting by lift, and by explicitly discussing why some high-confidence rules (e.g., Carat_Low → Price_Low) are less interesting than their confidence alone suggests.

## Repository Contents

- `MSCS_634_ProjectDeliverable_3.ipynb` — full notebook with commented code for classification, hyperparameter tuning, clustering, and association rule mining, plus all visualizations
- `diamonds.csv` — raw dataset
- `README.md` — this file
