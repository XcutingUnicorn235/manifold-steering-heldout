# Steering to held-out classes with Manifold Steering

Follow-up experiments on *Manifold Steering* (Wurgaft et al., [arXiv 2605.05115](https://arxiv.org/abs/2605.05115)), done as a course project for COMP 640 at Rice University (Fall 2026). Most experiments use the authors' code, [causalab](https://github.com/goodfire-ai/causalab) (branch `manifold_steering`, commit `1b6f43a`). Some use my own re-implementation of the intervention, which is marked "own" below.

The question: the paper fits a curve (a spline) through class centroids in a PCA subspace of the residual stream and steers along it. What happens when you steer to a class the curve was **not** fitted on?

This is research code as it was run, not a packaged library. See [Reproducing](#reproducing) for what you can rerun and what you cannot.

## Default setting

Unless a row says otherwise, every result uses this setting:

- **Model and position:** Llama-3.1-8B, layer 28, last prompt token, PCA-64, causalab pipeline.
- **Held-out ("H") rows:**
  - PCA is fitted on the anchor classes only.
  - The task is age (ages 10-100). The anchors are 10, 100 and a random half of the interior ages.
  - The held-out age is *a*+1, between anchors *a* and *a*+2, unless a row says otherwise.
  - "Exact" means the model's top-1 output is the held-out value, with 16 base prompts per target.
- **"Own":** my re-implementation of the intervention *h' = h + U^T (z - U(h - mu))*, in place of the causalab pipeline.

## Findings

**1. Held-out values snap to neighbouring anchors.**
- The paper's spline, refit on the anchors, almost never makes the model output the held-out age between two anchors. Along the path, probability cross-fades from one anchor's value to the other's (Figure 1). Steering to the held-out age's own true centroid does work.
- The same spline also scores at most .01 in three more settings: Phi-4 (layer 35, age), Llama on integers 0-99, and Llama on months.
- On the paper's 5x5 in-context grid, a refit without one interior node misses that node at the location the refit predicts, in both Llama and OLMo. Steering to the node's own centroid hits it. Here the PCA still includes the left-out node, which favours the refit.
- Exception: on the weekday ring, a periodic spline sometimes reaches the left-out day (Llama, own).

**2. Smooth-plus-units-digit charts fitted on the same anchors reach most held-out ages, in both Llama and OLMo (Figure 2).**
- A chart here means a curve built from a smooth part plus a units-digit part.
- This needs enough smooth capacity and enough anchors. In my Llama anchor designs, success needed about 40 or more anchors covering every units digit.
- These charts also reach most held-out integers 0-99 (Llama). They do not work on the cyclic tasks: the same selection reaches few held-out months and no weekdays (Llama).

**3. The paper's validation scores do not predict held-out success when their reference contains only the anchor classes. Nested leave-one-anchor-out (LOAO) does, but it overstates the success rate.**
- With an anchors-only reference, isometry and EBC miss these charts in age cells. EBC actually prefers the charts that snap. They only work once the held-out classes are in the reference.
- Nested LOAO, also using the anchors only, ranks held-out success well across 193 cells. The cells cover age, months and four grids, two models, and layers 20-28.
- LOAO mostly picks up whether a chart has the right discrete component: the units digit for numbers, root and form for the grids.
- LOAO overstates the absolute success rate.

The reproduction of the paper's own numbers (rows R1-R4) comes first in the table.

![Figure 1](figures/fig1_crossfade.png)
*Figure 1 (row 1b).* Mean probability of the lower anchor value, the held-out value and the upper anchor value along a 17-step path from anchor *a* to anchor *a*+2. The left panel is the authors' spline refit on the anchors; the right panel is a units-digit chart fitted on the same anchors.

![Figure 2](figures/fig2_heldout_by_chart.png)
*Figure 2 (row 2a).* Exact held-out output by chart. Bars show 95% confidence intervals.

## Numbers and scope

"Paper" gives the value reported by Wurgaft et al. where one exists. "Llama / OLMo" pairs refer to Llama-3.1-8B and OLMo-2-1124-7B.

| # | finding | result | numbers (Llama / OLMo where two) | paper | scope |
|---|---|---|---|---|---|
| R1 | Reproduction | Isometry, geometric / linear | weekdays .990 / .887; months .884 / .519; age .999 / .357; alphabet 1.000 / .711 | within .011 | causalab |
| R2 | Reproduction | EBC, geometric | .323 / .334 / 5.165 / 2.437 (weekdays / months / age / alphabet) | .34 / .36 / 5.21 / 2.42 | causalab |
| R3 | Reproduction | EBC, linear | months 1.081, age 13.458, alphabet 6.931; weekdays .923 over the 21 centroid pairs, 1.743 over the 29 extra paths the weekdays runner also scores (`n_extra_pairs: 29`), 1.399 over all 50 | 1.09, 13.49, 6.95; weekdays .93 | causalab |
| R4 | Reproduction | Pullback R^2, pullback vs linear | alphabet .745 vs .233; months .567 vs .321 (25 pairs, 21 above linear); weekdays .703 vs .419 (21 pairs); age not run | .78 / .23; .75 / .32; .77 / .42 | causalab. The weekdays runner ships with `knn_graph` init; with the straight-line init described in the paper's App. A.8, weekdays gives .755. The months runner ships with pullback disabled; it was run with the default pullback config (`knn_graph` init, no norm regulariser), not the App. A.8 settings. Age not run |
| 1a | 1 | Held-out age: spline refit on anchors / chord / true centroid | spline .000 / .000; chord .004 / .000; true centroid of the held-out age .962 / .994 | - | causalab, H, both models. Spline and centroid: seeds 5-9, 58 targets. Chord: seeds 0-4, 53 pairs pooled |
| 1b | 1 | Held-out probability along the spline (cross-fade, Figure 1) | endpoint .018 / .015 -> mean per-pair peak .035 / .030; middle steps (7-9 of 17) within total variation .082 / .112 of a mixture of the two endpoint outputs | - | causalab, H, 17-step paths, 53 gap-2 pairs pooled over 5 anchor sets (seeds 0-4) |
| 1c | 1 | Same test elsewhere | Phi-4 (14B, L35) spline .005; integers 0-99 spline .005, chord .007; months refit spline .008 (true centroid .867); pulling back to the Fisher-Rao geodesic midpoint of the two anchor outputs .000 (ages and months) | - | causalab, H (Fisher-Rao: own); Llama unless Phi-4 |
| 1d | 1 | The paper's 5x5 in-context grid, manifold refit without one interior node | probability mass on the node's neighbours (the task's output) at the predicted location: Llama .035 vs .903 through the node's own centroid (18 pairs); OLMo, three word sets, .090 / .040 / .055 vs .630 / .827 / .632 | - | causalab + refit of the paper's spline on the other 24 nodes, L28. PCA and standardisation fitted on all 25 nodes (this favours the refit; a strict leave-out changed outputs by TV < .01). Scored at the refit's predicted location |
| 1e | 1 | Exception: weekday ring, leave-one-out | periodic cubic spline .116 / .205 / .455 (English / Chinese / Japanese prompts; wide CIs); chord .000 | - | own, Llama L28, 7 cells per language |
| 2a | 2 | Held-out age by chart (Figure 2) | spline .000 / .000; hats only .019 / .008; wrong periods .006 / .002; one-hot units-digit lookup .777 / .980; periods chosen by leave-one-anchor-out CV .894 / .988; true centroid .962 / .994 | - | causalab, H, seeds 5-9, 58 targets |
| 2b | 2 | Smooth capacity | lookup with finer knots (spacing 5) .916; CV-periods chart .898 (same harness) | - | own, H, Llama |
| 2c | 2 | Anchor sets and anchor designs | CV-periods chart over 30 fresh anchor sets: .918 [.890, .943] on gap-2 targets, .798 on every non-anchor age; designs with 30-32 anchors <= .07; success above .6 only with >= 41 anchors covering every units digit (25 designs) | - | own, H, Llama |
| 2d | 2 | Same anchors-only selection on other concepts | integers 0-99: .854 (spline / chord <= .007); months: CV-periods chart .164 (true centroid .867); weekday ring: .000 | - | integers, months: causalab, Llama L28; weekdays: own, Llama L28 |
| 3a | 3 | Isometry / EBC as predictors of held-out success, with the reference built from the anchor classes | AUROC .318 / .119 (EBC prefers the snapping charts); with the held-out classes in the reference .870 / .859 | - | causalab, 70 age cells, both models |
| 3b | 3 | Nested leave-one-anchor-out as a predictor | AUROC .999, Spearman .894; cells with a score of .75-1 average .809 exact (overstates the level) | - | 193 cells, six concepts: Llama age, months, four factorial grids; OLMo age. Causalab for 47 age cells, own re-implementation for the rest. Layers 20-28 (months L20 / L28, grids L24 / L28, age L28) |

## Related work

**Number codes (finding 2).**
- Kantamneni & Tegmark fit a helix with periods 2, 5, 10 and 100 in GPT-J on 80% of values, then patch the remaining values at the operand token. So "periodic fits reach held-out values" is partly anticipated. This repo adds three things: exact top-1 readout at the answer position inside the Manifold Steering pipeline, a lookup baseline, and a capacity control.
- Periodic, per-digit or base-10 Fourier number codes also appear in Zhou et al., Levy & Geva, Kadlčík et al., Štefánik et al. (whose probes decode held-out numbers), Feucht et al. (in Llama-3.1-8B) and Fu et al.
- Nikankin et al. describe units-digit and range heuristics. This is the closest mechanism-level precedent for the units-digit charts.

**Steering along fitted manifolds (findings 1 and 3).**
- Engels et al. intervene along circular day and month features.
- Bhalla et al. report smooth token-probability changes when interpolating linearly between binned centroids. They fit all bins, which is a setting not tested here. Their result is consistent with the cross-fade.
- Sarfati et al. (App. E.4) find that adding a spline across one parameter to a spline across another does not reproduce the true centroids of joint values. That is a failure of additive composition across two parameters. It is related to the within-parameter gap here, but not the same thing.
- Gupta, Fruengel & Heimersheim ("Spokes, not a Ring") find step-like weekday steering between fitted classes.
- Oozeer et al. propose a legibility metric for steering paths.

**Plateaus and basins (finding 1).** Several papers predict the general phenomenon:
- output plateaus under numeric edits (Heinzerling & Inui);
- stable regions of the residual stream (Janiak et al.; Heimersheim & Mendel);
- attracting basins (Finlayson et al.).

Snapping is an instance of this phenomenon measured on held-out values. It is not a new phenomenon.

**What this repo adds:**
- held-out-class steering inside the authors' pipeline, scored by exact top-1 readout;
- the matched comparison of charts fitted on the same anchors;
- checking the pipeline's validation scores against leave-one-anchor-out.

## References

All papers below were found and read, in full or in part, while checking prior work for these findings. Those not named in the Related work section above are listed for completeness: no claim is made here about how they relate. BibTeX for every entry is in [`references.bib`](references.bib).

**The paper this work builds on**

- Daniel Wurgaft, Can Rager, Matthew Kowal, et al. (2026). Manifold Steering Reveals the Shared Geometry of Neural Network Representation and Behavior. arXiv:2605.05115. COLM 2026. https://arxiv.org/abs/2605.05115

**Number representations and arithmetic**

- Subhash Kantamneni, Max Tegmark (2025). Language Models Use Trigonometry to Do Addition. arXiv:2502.00873. https://arxiv.org/abs/2502.00873
- Tianyi Zhou, Deqing Fu, Vatsal Sharan, et al. (2024). Pre-trained Large Language Models Use Fourier Features to Compute Addition. arXiv:2406.03445. https://arxiv.org/abs/2406.03445
- Amit Arnold Levy, Mor Geva (2024). Language Models Encode Numbers Using Digit Representations in Base 10. arXiv:2410.11781. NAACL 2025. https://arxiv.org/abs/2410.11781
- Marek Kadlčík, Michal Štefánik, Timothee Mickus, et al. (2025). Pre-trained Language Models Learn Remarkably Accurate Representations of Numbers. arXiv:2506.08966. EMNLP 2025. https://arxiv.org/abs/2506.08966
- Michal Štefánik, Timothee Mickus, Marek Kadlčík, et al. (2025). Language Models Learn Universal Representations of Numbers and Here's Why You Should Care. arXiv:2510.26285. ACL 2026. https://arxiv.org/abs/2510.26285
- Sheridan Feucht, Tal Haklay, Usha Bhalla, et al. (2026). Arithmetic in the Wild: Llama uses Base-10 Addition to Reason About Cyclic Concepts. arXiv:2605.01148. COLM 2026. https://arxiv.org/abs/2605.01148
- Yaniv Nikankin, Anja Reusch, Aaron Mueller, et al. (2024). Arithmetic Without Algorithms: Language Models Solve Math With a Bag of Heuristics. arXiv:2410.21272. ICLR 2025. https://arxiv.org/abs/2410.21272
- Deqing Fu, Tianyi Zhou, Mikhail Belkin, et al. (2026). Convergent Evolution: How Different Language Models Learn Similar Number Representations. arXiv:2604.20817. COLM 2026. https://arxiv.org/abs/2604.20817
- Fangwei Zhu, Damai Dai, Zhifang Sui (2024). Language Models Encode the Value of Numbers Linearly. arXiv:2401.03735. https://arxiv.org/abs/2401.03735
- Benjamin Heinzerling, Kentaro Inui (2024). Monotonic Representation of Numeric Properties in Language Models. arXiv:2403.10381. ACL 2024. https://arxiv.org/abs/2403.10381
- Chunyuan Deng, Zhiqi Li, Roy Xie, et al. (2024). Language Models are Symbolic Learners in Arithmetic. arXiv:2410.15580. TMLR 2026. https://arxiv.org/abs/2410.15580
- Zhimin Hu, Lanhao Niu, Sashank Varma (2026). The Representational Geometry of Number. arXiv:2602.06843. CogSci 2026. https://arxiv.org/abs/2602.06843
- Liuyuan Wen, Xun Zhu, Lihao Huang, et al. (2026). The Shape of Addition: Geometric Structures of Arithmetic in Large Language Models. arXiv:2606.03645. ICML 2026. https://arxiv.org/abs/2606.03645
- Anshul Kumar, Neha Prasad, Manoj Kumar, et al. (2026). Linear Probes to Bayesian Manifolds: Geometry of Arithmetic in Large Language Models. arXiv:2611.12998. https://arxiv.org/abs/2611.12998
- Oriol Juan Sabater, Alex Ferrando de las Morenas, Pau Rodríguez, et al. (2026). Beyond the Readout: A Latent Numerical Frame Shared Across Modality and Operation. arXiv:2610.37422. https://arxiv.org/abs/2610.37422
- Sai Sumedh R. Hindupur, Thomas Fel, Demba Ba (2026). On the Dissociation of Order and Identity in Number Manifold Representations. arXiv:2611.36889. NeurIPS 2026 workshop. https://arxiv.org/abs/2611.36889

**Concept manifolds, their geometry and steering along them**

- Joshua Engels, Eric J. Michaud, Isaac Liao, et al. (2024). Not All Language Model Features Are One-Dimensionally Linear. arXiv:2405.14860. ICLR 2025. https://arxiv.org/abs/2405.14860
- Raphaël Sarfati, Eric Bigelow, Daniel Wurgaft, et al. (2026). The Shape of Beliefs: Geometry, Dynamics, and Interventions along Representation Manifolds of Language Models' Posteriors. arXiv:2602.02315. https://arxiv.org/abs/2602.02315
- Usha Bhalla, Thomas Fel, Can Rager, et al. (2026). Do Sparse Autoencoders Capture Concept Manifolds? arXiv:2604.28119. https://arxiv.org/abs/2604.28119
- Diksha Gupta, Rieke Fruengel, Stefan Heimersheim (2026). Spokes, not a Ring: Revisiting the Weekday Manifold in Language Models. arXiv:2610.37796. NeurIPS 2026 workshop. https://arxiv.org/abs/2610.37796
- Narmeen Oozeer, Shivam Raval, Philip Quirke, et al. (2026). Riemannian-Manifold Steering: Geometry-Aware Generative Autoencoders for Label-Free Steering. arXiv:2605.24942. https://arxiv.org/abs/2605.24942
- Wes Gurnee, Emmanuel Ameisen, Isaac Kauvar, et al. (2026). When Models Manipulate Manifolds: The Geometry of a Counting Task. arXiv:2601.04480. https://arxiv.org/abs/2601.04480
- Sai Sumedh R. Hindupur, Hadas Orgad, Thomas Fel, et al. (2026). When Models Don't Manipulate Manifolds: The Geometry of a Comparison Task. arXiv:2609.37680. https://arxiv.org/abs/2609.37680
- Alexander Modell, Patrick Rubin-Delanchy, Nick Whiteley (2025). The Origins of Representation Manifolds in Large Language Models. arXiv:2505.18235. https://arxiv.org/abs/2505.18235
- Alexander Modell (2026). Probing for Representation Manifolds in Superposition. arXiv:2605.18537. https://arxiv.org/abs/2605.18537
- Federico Tiblias, Irina Bigoulaeva, Jingcheng Niu, et al. (2025). Hypothesis-Driven Feature Manifold Analysis in LLMs via Supervised Multi-Dimensional Scaling. arXiv:2510.01025. TMLR 2026. https://arxiv.org/abs/2510.01025
- Core Francisco Park, Andrew Lee, Ekdeep Singh Lubana, et al. (2024). ICLR: In-Context Learning of Representations. arXiv:2501.00070. ICLR 2025. https://arxiv.org/abs/2501.00070
- Elad David, Max Fomin (2026). Context Is King: How In-Context Specification Shapes the Geometry of Concepts. arXiv:2607.24425. https://arxiv.org/abs/2607.24425
- Dhruva Karkada, Daniel J. Korchinski, Andres Nava, et al. (2026). Symmetry in language statistics shapes the geometry of model representations. arXiv:2602.15029. ICML 2026. https://arxiv.org/abs/2602.15029
- Saksham Bassi, Sharvi Tomar (2026). Geometry of Ordinal Representations in Language Models. arXiv:2607.04167. Mechanistic Interpretability Workshop, ICML 2026. https://arxiv.org/abs/2607.04167
- Nishit Singh (2026). Emergent Ordinal Geometry in Transformers Trained on Local Comparisons. arXiv:2606.01269. https://arxiv.org/abs/2606.01269
- Jingmin An, Wei Liu, Qian Wang, et al. (2026). Time Travel Engine: A Shared Latent Chronological Manifold Enables Historical Navigation in Large Language Models. arXiv:2601.06437. Findings of EMNLP 2026, as "Time Travel Engine: Ordered Temporal Geometry Enables Era-Level Historical Steering in Large Language Models". https://arxiv.org/abs/2601.06437
- Vansh Gupta, Justin Shenk (2026). Time in the Residual Stream: How Language Models Encode Temporal Horizon. arXiv:2611.37970. https://arxiv.org/abs/2611.37970
- Zhaofeng Wu, Xinyan Velocity Yu, Dani Yogatama, et al. (2024). The Semantic Hub Hypothesis: Language Models Share Semantic Representations Across Languages and Modalities. arXiv:2411.04986. ICLR 2025. https://arxiv.org/abs/2411.04986
- Yuqi Wu, Shengming Zhao, Jie Chen (2026). When Is a Steerable Concept Representation Real? Measurement Confounds in a Cross-Family Audit of Neuroscience Parallels in LLMs. arXiv:2608.08159. https://arxiv.org/abs/2608.08159

**Steering methods**

- Zejia You, Chunyuan Deng, Hanjie Chen (2026). Spherical Steering: Geometry-Aware Activation Rotation for Language Models. arXiv:2602.08169. ICML 2026. https://arxiv.org/abs/2602.08169
- Shivam Raval, Hae Jin Song, Linlin Wu, et al. (2026). Curveball Steering: The Right Direction To Steer Isn't Always Linear. arXiv:2603.09313. https://arxiv.org/abs/2603.09313
- Sihan Wang, Jiayi Zhao, Qingyan Cao, et al. (2026). FishBack: Pullback Fisher Geometry for Optimal Activation Steering in Transformers. arXiv:2605.17231. https://arxiv.org/abs/2605.17231
- Jiaqian Li, Yanshu Li, Kuan-Hao Huang (2026). Steering Vector Fields for Context-Aware Inference-Time Control in Large Language Models. arXiv:2602.01654. EMNLP 2026. https://arxiv.org/abs/2602.01654

**Stable regions, plateaus and basins in activation space**

- Jett Janiak, Jacek Karwowski, Chatrik Singh Mangat, et al. (2024). Characterizing stable regions in the residual stream of LLMs. arXiv:2409.17113. SciForDL workshop, NeurIPS 2024. https://arxiv.org/abs/2409.17113
- Stefan Heimersheim, Jake Mendel (2024). [Interim research report] Activation plateaus & sensitive directions in GPT2. AI Alignment Forum. https://www.alignmentforum.org/posts/LajDyGyiyX8DNNsuF
- Matthew Finlayson, Francisco Pernice, Eric Todd, et al. (2026). Language Model Activations Inhabit Privileged Error-Correcting Basins. arXiv:2610.04183. https://arxiv.org/abs/2610.04183
- Benjamin Heinzerling, Kentaro Inui (2026). Linear? Representation? Hypothesis? arXiv:2612.06321. https://arxiv.org/abs/2612.06321
## Acknowledgments

Thanks to Daniel Wurgaft and co-authors for releasing [causalab](https://github.com/goodfire-ai/causalab) with the configurations behind their paper. Most experiments here run on top of it. This work started as a course project for COMP 640 at Rice University.

## Citation

If this repository is useful to you, please cite it via GitHub's "Cite this repository" button (from [`CITATION.cff`](CITATION.cff)), and cite the original Manifold Steering paper.

## Repository layout

```
figures/                 Figures 1-2 and make_figures.py (reads results/readouts, reproduces both PNGs byte-for-byte)
results/readouts/        text readouts each table number was taken from (see the map below)
code/causalab_patches/   patches appended to causalab's path_mode.py on the GPU pods, plus PCA setup scripts
code/pipeline_runs/      shell scripts that ran the causalab pipeline on the pods
code/readouts/           scripts that turned the raw pipeline outputs into the readouts
code/own_harness/        the self-contained re-implementation ("own" rows) and its readouts
code/loao/               leave-one-anchor-out calibration (row 3b): scripts, intermediate JSON, analyze_out.txt
references.bib           BibTeX for every paper in the References section
CITATION.cff             how to cite this repository
```

## Where each number comes from

| row | readout file | produced by |
|---|---|---|
| R1, R2, R3 (months, age, alphabet) | causalab's `results_summary.csv` per task (not included; regenerated by the runner) | authors' runner, `scripts/run_exp.sh <task>_8b_pipeline`; see `pipeline_runs/pod_run.sh`, `run2.sh`, `run3.sh` |
| R3 weekdays | `fix1211_ebc_weekdays_out.txt` | `readouts/fix1211_ebc_weekdays.py` |
| R4 | weekdays, alphabet: causalab's `path_recapitulation_k32.json`; months: `readout_g11.txt` | `pipeline_runs/pod_run.sh` (straight-line init control: `PULLBACK_CTRL=1`, same command as `ctrl.sh`), `run2.sh`, `run_fx5.sh` + `g11pb.sh` |
| 1a | `r17_{llama,olmo}_crossed.txt` (spline, centroid); `code/loao/analyze_out.txt` (chord) | `pipeline_runs/run_r17.sh`, `readouts/fx1_readout.py`; chord: `run_r18.sh`, `loao/compute_A.py`, `loao/analyze.py` |
| 1b, Figure 1 | `fix1211_crossfade_out.txt` | `pipeline_runs/run_r18.sh`, `readouts/dense.py`, `mix.py`, `mix2.py` |
| 1c | `readout_p4.txt` (Phi-4), `x1_llama_readout_out.txt` (integers), `readout_months.txt` (months), `s16_readout.txt` (Fisher-Rao) | `run_fx3.sh` + `phi4_pyvene_patch.py`; `setup_ob.sh`, `job_ob.sh`, `readouts/ob_readout.py`; `run_fx4.sh` + `setup_pca2.py`, `readouts/fx4_readout.py`; `own_harness/s16_run.py`, `s16_readout.py` |
| 1d | no saved text readout (numbers re-verified from the raw outputs) | Llama: `run5.sh`, `run5b.sh`, `run6.sh` + `loo_patch.py`, `readouts/grid_loo_eval2.py`; OLMo: `run_olmo.sh`, `readouts/olmo_grid_quick.py`; strict leave-out: `run_strict.sh` + `strict_patch.py` |
| 1e, 2d weekdays | `readout_u7b.txt` | `own_harness/job_b.sh` -> `u7_run.py`, `u7_readout.py` |
| 2a, Figure 2 | `r17_{llama,olmo}_crossed.txt`; hats only: `fx1_{llama,olmo}_readout.txt` | `run_r17.sh`, `run_fx1.sh`, `readouts/fx1_readout.py` |
| 2b, 2c (anchor sets) | `r3c_readout.txt` | `own_harness/r3c_run.py`, `r3c_readout.py` |
| 2c (designs) | `readout_i20.txt` | `own_harness/job2.sh` -> `t2_run.py i20` (uses `t1_run.py`), `t2_readout.py` |
| 2d integers, months | `x1_llama_readout_out.txt`, `readout_months.txt` | as in 1c |
| 3a | `fix1211_r18_extra_out.txt` | `run_r18.sh`, `readouts/fix1211_r18_extra.py` (uses `r18_lib.py`) |
| 3b | `code/loao/analyze_out.txt` | `loao/compute_A.py`, `compute_BC.py`, `analyze.py`. Own-harness inputs: `own_harness/i09_pod.py`, `s12_run.py`, `s13_run.py`, `t1_run.py`, `t2_run.py` |

## Reproducing

**Requirements:** Python 3.11, PyTorch, transformers, numpy, scipy, safetensors and matplotlib.

**Pipeline rows:** these need a clone of causalab at commit `1b6f43a`. The patches in `code/causalab_patches/` are appended, in order, to `causalab/analyses/path_steering/path_mode.py`:
1. `polyline`
2. `loo`
3. `kfit`
4. `afit`
5. `afit2` ... `afitN`

Each run script says which *N* it needs.

**Pod paths:** the scripts expect the pod layout they ran on. Working files sit under `/workspace/L` (anchor sets `a4_<tag>.json` and the saved period selections `sel*.json`), and models load from the Hugging Face cache.

**Offline readout scripts:** these take environment variables:
- `CAUSALAB_DIR`: the causalab clone, for `fix1211_r18_extra.py`.
- `PIPELINE_RUNS_DIR`: the pulled pipeline outputs, for `loao/compute_A.py`.
- `OWN_RUNS_DIR`: the own-harness outputs, for `loao/compute_BC.py` and `analyze.py`.

`code/readouts/stubs/` replaces `pyvene` and `ot`, so causalab's scoring functions can be imported on a CPU machine.

**Without a GPU:**
- `python figures/make_figures.py` rebuilds both figures from `results/readouts`.
- `python code/loao/analyze.py` recomputes row 3b from the intermediate JSON in `code/loao/` once `OWN_RUNS_DIR` points at the own-harness outputs.

**Not included:**
- The raw pipeline outputs (safetensors and JSON, a few hundred MB). They are available on request.
- causalab itself, which has no license file.

**Known gaps:**
- The launch script for the very first weekdays reproduction run was not kept. It used the authors' runner unchanged.
- The base pod setup was not kept: the clone, the model downloads, and the Phi-4 model config.
- The script that wrote `readout_g11.txt` was not kept. Its numbers re-derive from the raw `path_recapitulation_k32.json`.
- The script that computed the strict-vs-LOO total variation in row 1d was not kept.
- Comments in the code refer to internal planning notes (pre-registered predictions) that are not part of this repository.

## License

The code and results in this repository are MIT-licensed (see `LICENSE`). causalab belongs to its authors and is not redistributed here.
