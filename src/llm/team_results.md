# Team results (input to the Gemma analysis)

One fact per bullet. Each bullet is given to the model as a numbered piece of evidence, so keep it to one sentence and
copy numbers exactly from the report or the result tables. Add or correct facts here, then rerun
`python -m src.llm.interpret`. The FIMM replication facts are generated from `results/tables` and are not listed here.
Sources are named in brackets without numbers.

## Data and design (report, methods)
- The report's modelling cohort is 429 Beat AML patients with RNA-seq and a drug screen (the FIMM script counts 430); training is Waves1+2 with 266 patients and test is Waves3+4 with 163 patients, and 116 drugs were tested on at least 60 training patients. [report methods]
- The patient-by-drug matrix is 28% missing, so each patient is graded only on the drugs tested on their cells. [report methods]
- The recommender target is the drug-standardized AUC z = (AUC - drug mean) / drug SD, with the mean and SD from training patients; z below -0.84 (the 20th percentile) counts as truly sensitive, and lower z means more sensitive. [report methods]
- The sensitive share is 17.8% of Waves1+2 pairs and 25.3% of Waves3+4 pairs under Waves1+2 scaling, so every model scores higher on the holdout and models must be compared within a cohort. [report analysis]
- The compared models are B0 (population list by mean AUC), B1 (clinician-style genomic rules), M1 (per-drug ridge regression) and M2 (pooled XGBoost). [report methods]
- M1 uses 44 features: six van Galen cell-type scores, nine co-expression module eigengenes, PEAR1, LSC17, 20 mutations, 4 fusions, age, de novo status and tissue. [report methods]
- Data exploration: Waves3+4 has more initial-diagnosis samples (82% vs 75%) and fewer residual-disease samples (7% vs 21%) than Waves1+2, so part of the holdout result may reflect cell mix. [exploration report]
- Data exploration: ELN2017 is missing for about one patient in four (no risk call: 19% in test vs 29% in train), and Waves3+4 has more adverse-risk patients (32% vs 27%). [exploration report and report methods]
- Data exploration: drugs share a general sensitivity factor (median pairwise Spearman correlation 0.29) and the most variable genes are sex-linked (XIST and Y-chromosome genes). [exploration report]
- Data exploration: the Monocyte-like score correlates with venetoclax AUC at Spearman 0.70 across 142 training patients (higher monocytic score, more resistant). [exploration report]

## Recommender performance (report, experiments)
- Held-out confirmed: on the Waves3+4 holdout, M1 with all features has precision@5 0.456 vs 0.381 for B1 rules, 0.318 for B0 and 0.234 for random, a paired gain over B1 of +0.074 [+0.034, +0.117]; chance (prevalence) is 0.253. [report main results]
- In cross-validation on Waves1+2, M1 with all features has precision@5 0.328 vs 0.252 for B1 and 0.179 for random, a paired gain over B1 of +0.076 [+0.050, +0.104]; chance is 0.180. [report main results]
- Over the whole drug ranking, M1 reaches a holdout Spearman of 0.27 vs 0.07 for B1; NDCG@10 on the holdout is 0.422 for M1 vs 0.343 for B1. [report main results]
- Ablation: adding the six cell-type scores to mutations and clinical variables is the largest single gain (lift@5 from 0.108 to 0.139 in cross-validation and from 0.156 to 0.210 on the holdout). [report ablations]
- Ablation: M1 with expression features only (precision@5 0.428 on the holdout) performs about as well as mutations and clinical variables only (0.409), and the full model is the best in cross-validation, so the two sources are complementary. [report ablations]
- Ablation: adding module eigengenes, PEAR1 and LSC17 changes little (precision@5 from 0.320 to 0.328 in cross-validation and from 0.464 to 0.456 on the holdout). [report ablations]
- Ablation: placing B1 rules on top of M1 scores lower than M1 alone (0.321 vs 0.328 in cross-validation, 0.440 vs 0.456 on the holdout). [report ablations]
- Control: with shuffled labels M1 falls to chance (precision@5 0.195 in cross-validation and 0.257 on the holdout; holdout Spearman 0.012). [report ablations]
- M2 pooled XGBoost is worse than per-drug ridge (holdout precision@5 0.430 vs 0.456), and with mutations only it does not beat the rules on the holdout (difference -0.015 vs B1). [report analysis]
- Subgroup, no actionable lesion: M1 precision@5 0.245 vs 0.123 for B1 (chance 0.153) in cross-validation with 94 patients, and 0.416 vs 0.300 (chance 0.260) on the holdout with 50 patients; B1 does no better than chance here. [report subgroups]
- Subgroup, FLT3-ITD: M1 precision@5 0.557 vs 0.497 for B1 in cross-validation (60 patients) and 0.516 vs 0.426 on the holdout (38 patients). [report subgroups]
- Subgroup, RAS pathway: M1 precision@5 0.332 vs 0.265 for B1 in cross-validation (62 patients) and 0.522 vs 0.444 on the holdout (41 patients). [report subgroups]
- Across all 116 drugs the median per-drug Spearman between predicted and observed z is 0.31 in cross-validation and 0.30 on the holdout for M1 with all features, vs 0.20 for mutations only and 0.00 for shuffled labels. [report per-drug results]
- Held-out confirmed: venetoclax is the most predictable drug, with holdout Spearman 0.77 [0.70, 0.83] (138 patients) using all features vs 0.43 using mutations and clinical variables only. [report per-drug results]
- Held-out confirmed: trametinib (MEK inhibitor) holdout Spearman is 0.58 [0.45, 0.69] (142 patients) with all features vs 0.30 with mutations only, and selumetinib (MEK) is 0.64 [0.48, 0.75] (114 patients). [report per-drug results]
- Other holdout per-drug Spearman values with all features: sorafenib 0.52, crenolanib 0.60, midostaurin 0.44, quizartinib 0.30, gilteritinib 0.23, cytarabine 0.31 [0.15, 0.44] and azacytidine 0.20 [-0.01, 0.39]; FLT3 inhibitors are largely predictable from mutations alone. [report per-drug results]
- The report explains venetoclax predictability by the progenitor-versus-monocytic axis (progenitor-like tumors depend on BCL2 and respond; monocytic tumors rely more on MCL1 and resist), and says MEK inhibitors show the reverse pattern across maturation states; this biology is taken from the cited literature and was not tested by the pipeline. [report introduction and per-drug results]

## Clinical validation (report, experiments)
- Induction response: observed ex vivo cytarabine z does not separate refractory from responding patients (odds ratio 1.02 per SD [0.67, 1.54], p = 0.94, 145 patients, univariate AUROC 0.49). [report induction]
- Induction response: predicted cytarabine z does not improve on ELN2017 and age (cross-validated AUROC 0.736 vs 0.739; odds ratio 0.78 [0.57, 1.07], p = 0.13) in 238 patients with 74 refractory (the methods text says 239 patients). [report induction]
- Induction response: in the 7+3/HiDAC subset (175 patients, 45 refractory) the predicted z has odds ratio 0.68 [0.46, 1.01], p = 0.049, in the unexpected direction (predicted more resistant were less often refractory); the report treats this as noise. [report induction]
- Induction response: adding PEAR1 and LSC17 to ELN and age does not help (AUROC 0.733, p = 0.23). [report induction]
- Survival in Beat AML: the predicted cytarabine-resistance score has hazard ratio 1.50 [1.22, 1.85] per SD alone and 1.33 [1.09, 1.62] (p = 0.005) after adjusting for ELN2017 and age (229 patients, 100 deaths; C-index 0.744 to 0.754); the observed score shows no association (hazard ratio 0.91 [0.72, 1.15], p = 0.43, 142 patients). [report survival]
- Survival in TCGA-LAML: the association did not replicate (adjusted hazard ratio 0.94 [0.74, 1.19], p = 0.59, 138 non-APL patients with 91 deaths; C-index 0.640 vs 0.638 without the score; with APL included 0.88 [0.70, 1.11]). [report survival]
- The report offers three possible reasons for the TCGA failure that cannot be separated: a chance finding among several tests, under-detection of key inputs in TCGA exome calls (FLT3-ITD called in 16% of TCGA vs 24% of Beat AML patients, SRSF2 in 2% vs 12%), and differences in era and treatment. [report analysis]

## PEAR1 and related results (team results, Nov 21 write-up)
- Survival: PEAR1 predicts overall survival in patients under 45, adjusted for age, cytogenetic risk, HSC-like state and its own gene module: pooled Beat AML + TCGA hazard ratio 2.67 per SD (95% CI 1.50 to 4.74), 39 deaths; in all ages pooled the hazard ratio is 1.01 (0.80 to 1.26). [team Nov 21 results]
- Survival: Beat AML alone under 45 has hazard ratio 1.90 (0.79 to 4.59) with 21 deaths (p = 0.15); TCGA alone under 45 has 3.54 (1.32 to 9.51) with 18 deaths; PEAR1 and its gene module (module 3) correlate at about 0.8. [team Nov 21 results]
- Drug screen: in Beat AML (122 drugs, about 87 young patients per drug), adjusted for HSC-like state and age, 53 drugs have q < 0.10 in the young, mostly toward resistance, and no drug shows a significant PEAR1 x young interaction, so the drug pattern is not age-specific while the survival effect is. [team Nov 21 results]
- Trametinib sensitivity of PEAR1-high tumors in Beat AML survives adjustment for RAS-pathway mutations and the monocytic state (effect -0.25, 95% CI -0.49 to -0.01). [team Nov 21 results]
- Genes correlated with PEAR1 are enriched for TNF-alpha/NF-kB, interferon and inflammatory response signatures (NES 3.2) and depleted for oxidative phosphorylation and fatty-acid metabolism (q < 0.01). [team Nov 21 results]
- A clinical gradient-boosting induction-failure model reached test AUROC 0.81 [0.72, 0.88] vs 0.65 for ELN (a separate analysis from the report's induction table, which has ELN + age at cross-validated AUROC 0.739). [team Nov 21 results]
- No expression score beats ELN plus age for survival, and the tensor model, multi-view clustering and knockoff analyses did not beat their baselines. [team Nov 21 results]
- Ex vivo cytarabine AUC did not predict clinical remission (AUROC 0.51), so all drug findings are hypothesis-generating, not treatment advice. [team Nov 21 results]

## Limitations (report)
- The ranking validation is internal: Waves3+4 are new patients but come from the same programme, assay and pipeline, and an external cohort with both a drug screen and RNA-seq is needed. [report limitations]
- The target is ex vivo sensitivity; there is no evidence that treating by the ranking improves outcomes, and for cytarabine the ex vivo readout did not track induction response. [report limitations]
- The sensitivity cutoff (z < -0.84) is a choice, and the higher sensitivity rate on the holdout shows that z-scaling across waves is imperfect. [report limitations]
- The clinical analyses are retrospective; the TCGA analysis approximates ELN2017, lacks treatment details and depends on exome calls that miss some lesions; expression features were fitted on all Waves1+2 specimens without using drug or outcome labels. [report limitations]
