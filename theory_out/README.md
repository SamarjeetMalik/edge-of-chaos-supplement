# Output files

Raw and summary outputs of the scripts in `theory/` and `experiments/`. You do not need to open them: the analysis commands in `../REPRODUCTION.md` read them.

File names encode the run: `F` is the width, `s` or `seed` the random seed, and the leading word the graph or study.

## Folders (one file per seed, graph and width)

| Folder | Files | Script |
|---|---|---|
| `e1_field/` | 24 | `experiments/e1_field.py` |
| `e3_layer/` | 320 | `experiments/e3_layer.py` |
| `e3b_layer/` | 640 | `experiments/e3b_layer.py` |
| `eb_audit/` | 8 | `experiments/eb_large_graphs.py` |
| `ec_audit/` | 8 | `experiments/ec_relu.py` |
| `eg_audit/` | 153 | `experiments/eg_width_audit.py` |
| `eh_audit/` | 41 | `experiments/eh_audit.py` |
| `eh_audit_cpu/` | 384 | `experiments/eh_audit.py` |
| `repro_2026-11-07/` | 1 | not named by a script here |
| `s2_reservoir/` | 432 | `experiments/s2_reservoir.py` |
| `s2p_reservoir/` | 288 | `experiments/s2p_reservoir.py` |
| `sg_merge_graphs/` | 20 | `experiments/sg_merge_graphs.py` |
| `sh_backward/` | 4 | `experiments/sh_backward.py` |

## Single files, by script

The script column lists the script of the same name, or those that name the file; it may read the file rather than write it.

| Script | Files |
|---|---|
| `experiments/analyze_alignment_slack.py`, `paper/make_figures_2027.py` | `quenched_bound_certificate.json` |
| `experiments/analyze_alignment_slack.py`, `paper/make_figures_revision.py` | `alignment_vs_slack.json`, `state_tangent_alignment_e8.json` |
| `experiments/e1_field.py` | `e1_field_analysis.json`, `e1_field_chain.json` |
| `experiments/e1b_oos.py` | `e1b_oos_analysis.json`, `e1b_oos_measurements.json`, `e1b_oos_predictions.json` |
| `experiments/e1b_step2b_precise.py` | `e1b_step2b_precise.json` |
| `experiments/e2_boxcount.py` | `e2_boxcount.json` |
| `experiments/e2_boxcount_diag.py` | `e2_boxcount_diag.json` |
| `experiments/e2_corpus.py` | `e2_corpus_analysis.json` |
| `experiments/e2_posthoc.py` | `e2_posthoc_split.json` |
| `experiments/e2_step1_field.py` | `e2_step1_field.json` |
| `experiments/e2_step2_field2d.py` | `e2_step2_field2d.npz`, `e2_step2_summary.json` |
| `experiments/e2_step3_corpus_crossings.py` | `e2_step3_corpus_crossings.json` |
| `experiments/e2_step4_converge.py`, `sweeps/make_final_figures.py` | `e2_step4_converged.json` |
| `experiments/e2_step5_width_bias.py` | `e2_step5_width_bias.json` |
| `experiments/e2_step6_e8_converge.py` | `e2_step6_e8_converged.json` |
| `experiments/e2_step7_bias_softsign.py` | `e2_step7_bias_softsign.json` |
| `experiments/e3_layer.py` | `e3_layer_analysis.json`, `e3_layer_graphs.txt` |
| `experiments/e3b_layer.py` | `e3b_layer_analysis.json`, `e3b_layer_graphs.txt` |
| `experiments/e4_hub.py` | `e4_hub_analysis.json`, `e4_hub_graphs.txt` |
| `experiments/e4b_hub.py` | `e4b_hub_analysis.json` |
| `experiments/eb_large_graphs.py` | `eb_large_graphs_analysis.json` |
| `experiments/ec_relu.py` | `ec_relu_analysis.json`, `ec_relu_predictions.json` |
| `experiments/ed_q4_posthoc.py` | `ed_q4_posthoc.json`, `ed_q4_posthoc_G384.json` |
| `experiments/ed_reimpl.py` | `ed_reimpl.json` |
| `experiments/ef_bipartite_audit.py` | `ef_audit_C15.npz`, `ef_audit_C16.npz`, `ef_audit_MUTAG-g2.npz`, `ef_audit_NCI1-g1.npz`, `ef_audit_NCI1-g2.npz`, `ef_audit_PTC_MR-g1.npz`, `ef_audit_Q4.npz`, `ef_audit_analysis.json`, `ef_audit_rr4-n16.npz` |
| `experiments/ef_zero_region.py` | `ef_zero_region.json` |
| `experiments/eg_chain_crosscheck.py` | `eg_chain_crosscheck.json` |
| `experiments/eg_width_audit.py` | `eg_audit_analysis.json` |
| `experiments/eh_audit.py` | `eh_audit_analysis.json` |
| `experiments/gpu_field.py` | `gpu_field_validate.json` |
| `experiments/relu_confirm.py` | `relu_confirm.json`, `relu_confirm_analysis.json` |
| `experiments/relu_edge.py` | `relu_edge.json` |
| `experiments/relu_power.py` | `relu_power.json`, `relu_power_analysis.json` |
| `experiments/s1_stageA.py` | `s1_stageA.json`, `s1_stageA.npz` |
| `experiments/s1_stageAprime.py` | `s1_stageAprime.json` |
| `experiments/s2_reservoir.py` | `s2_reservoir_stageA.json` |
| `experiments/s2p_reservoir.py` | `s2p_analysis.json` |
| `experiments/s3_jacobian.py` | `s3_jacobian.json` |
| `experiments/se2_sweep.py` | `se2_sweep_analysis.json` |
| `experiments/se_stage0.py` | `se_stage0.json` |
| `experiments/se_train.py` | `se_stage1_analysis.json` |
| `experiments/sg_merge.py` | `sg_merge_F128.npz`, `sg_merge_F128_linear.npz`, `sg_merge_F32.npz`, `sg_merge_F32_linear.npz`, `sg_merge_analysis.json` |
| `experiments/sg_merge_graphs.py` | `sg_merge_graphs_analysis.json` |
| `experiments/sg_ntk_explore.py` | `sg_ntk_explore.npz`, `sg_ntk_explore_linear.npz` |
| `experiments/sh_backward.py` | `sh_backward_analysis.json` |
| `experiments/window_residual.py` | `window_residual.json` |
| `theory/alignment_tail.py` | `alignment_tail.json` |
| `theory/bip_chain_pooled.py` | `bip_chain_pooled.json` |
| `theory/bipartite_estimator.py` | `bipartite_estimator.json` |
| `theory/bipartite_rate_estimator.py` | `bipartite_rate_estimator.json` |
| `theory/cf_half.py` | `cf_half.json` |
| `theory/cf_half_4096.py` | `cf_half_4096.json` |
| `theory/conjecture_adversarial.py` | `conjecture_adversarial.json` |
| `theory/continuity_grid.py` | `continuity_grid.json` |
| `theory/degenerate_crossing.py` | `degenerate_crossing.json` |
| `theory/fig_chain_vs_diffusion.py` | `chain_vs_diffusion.npz` |
| `theory/kronecker_spread.py` | `spread_pilot_17graphs.json` |
| `theory/mf_identity.py` | `mf_identity.json` |
| `theory/monotone_grid.py` | `monotone_grid.json`, `monotone_grid_F1024.json`, `monotone_grid_F256.json`, `monotone_grid_F4096.json`, `monotone_grid_F64.json` |
| `theory/node_meanfield.py` | `node_meanfield.json` |
| `theory/phase_points.py` | `phase_points.json` |
| `theory/r5_corner.py` | `r5_corner.json`, `r5_corner_centred.json` |
| `theory/r5_diffusion.py` | `r5_diffusion_chain.json`, `r5_diffusion_generator.json`, `r5_diffusion_sde.json`, `r5_diffusion_sde_corner.json` |
| `theory/r6_monotone.py` | `r6_monotone.json` |
| `theory/reduced_chain.py` | `reduced_chain_meancurve.json`, `reduced_chain_true.json`, `reduced_chain_true_bip.json`, `reduced_chain_true_bip2048.json`, `reduced_chain_true_bip512.json`, `reduced_chain_true_e1b128.json`, `reduced_chain_true_e1pre.json`, `reduced_chain_true_e2pred.json`, `reduced_chain_true_sg32.json`, `reduced_chain_true_softsign.json`, `reduced_chain_true_std2048.json`, `reduced_chain_true_t1024.json`, `reduced_chain_true_table.json`, `reduced_chain_validate.json`, `reduced_chain_validate_indep.json` |
| `theory/regular_graph_theorem.py` | `regular_graph_theorem.json` |
| `theory/sample_cosine.py` | `sample_cosine.json` |
| `theory/small_width_scan.py` | `small_width_scan.json` |
| `theory/state_tangent_alignment.py` | `state_tangent_alignment.json` |
| `theory/supermartingale_bound.py` | `supermartingale_bound.json` |
| `theory/t3_perron_test.py` | `t3_perron_test.json` |
| `theory/t3_tradeoff.py` | `t3_tradeoff_ratio.json` |
| `theory/t3_weighted_probe.py` | `t3_weighted_probe.json` |
| `theory/tc_diagnose.py` | `tc_diagnose_sb0.3.json`, `tc_diagnose_sb0.6.json`, `tc_diagnose_sb0.6_F512.json` |
| `theory/tf_scaling_layer.py` | `tf_scaling_layer.json` |
| `theory/tg_next_order.py` | `tg_next_order.json` |
| `theory/uniqueness_pieces.py` | `uniqueness_pieces.json`, `uniqueness_pieces_F1024.json`, `uniqueness_pieces_F128.json`, `uniqueness_pieces_F2048.json`, `uniqueness_pieces_F256.json`, `uniqueness_pieces_F4096.json`, `uniqueness_pieces_F512.json`, `uniqueness_pieces_F64.json` |
| `theory/verify_cv_bound.py` | `cv_bound_diagnostic.json` |
| `theory/width_sensitivity.py` | `width_sensitivity.json` |
| `theory/window_sweep.py` | `window_sweep.json` |
| no script here names them | `e2_posthoc_depth.json`, `e2_posthoc_depth_L6400.json`, `e3b_analysis.txt`, `e4_analysis.txt`, `e4b_analysis.txt`, `eh_analysis.txt`, `s2p_analysis.txt` |
