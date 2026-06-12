array[(compute_posterior_predictive == 1 || compute_prior_predictive == 1) ? ND : 0] int stool_loose_count_day_rep;
array[(compute_posterior_predictive == 1 || compute_prior_predictive == 1) ? M : 0] int grade_rep;
array[(compute_posterior_predictive == 1 || compute_prior_predictive == 1) ? M : 0] int dysentery_rep;
array[(compute_posterior_predictive == 1 || compute_prior_predictive == 1) ? N_weight_obs : 0] real stool_weight_rep;
array[(compute_posterior_predictive == 1 || compute_prior_predictive == 1) ? S : 0] int direct_growth_rep;
array[(compute_posterior_predictive == 1 || compute_prior_predictive == 1) ? S : 0] int enrichment_growth_rep;
array[(compute_posterior_predictive == 1 || compute_prior_predictive == 1) ? P_ss : 0] int ss_counts_rep;
array[(compute_posterior_predictive == 1 || compute_prior_predictive == 1) ? P_mac : 0] int mac_counts_rep;

vector[compute_log_lik == 1 ? ND : 0] log_lik_stool_count = rep_vector(0.0, compute_log_lik == 1 ? ND : 0);
vector[compute_log_lik == 1 ? M : 0] log_lik_grade = rep_vector(0.0, compute_log_lik == 1 ? M : 0);
vector[compute_log_lik == 1 ? M : 0] log_lik_dysentery = rep_vector(0.0, compute_log_lik == 1 ? M : 0);
vector[compute_log_lik == 1 ? N_weight_obs : 0] log_lik_weight = rep_vector(0.0, compute_log_lik == 1 ? N_weight_obs : 0);
vector[compute_log_lik == 1 ? S : 0] log_lik_cfu_direct = rep_vector(0.0, compute_log_lik == 1 ? S : 0);
vector[compute_log_lik == 1 ? S : 0] log_lik_cfu_enrich = rep_vector(0.0, compute_log_lik == 1 ? S : 0);
vector[compute_log_lik == 1 ? P_ss : 0] log_lik_ss_counts = rep_vector(0.0, compute_log_lik == 1 ? P_ss : 0);
vector[compute_log_lik == 1 ? P_mac : 0] log_lik_mac_counts = rep_vector(0.0, compute_log_lik == 1 ? P_mac : 0);

vector[compute_log_lik == 1 ? N : 0] log_lik = rep_vector(0.0, compute_log_lik == 1 ? N : 0);

vector[compute_expected_values == 1 ? D : 0] expected_loose_count_pbo = rep_vector(0.0, compute_expected_values == 1 ? D : 0);
vector[compute_expected_values == 1 ? D : 0] expected_loose_count_tx = rep_vector(0.0, compute_expected_values == 1 ? D : 0);

matrix[D, N] severity = rep_matrix(0.0, D, N);
matrix[D, N] severity_control_gcomp = rep_matrix(0.0, D, N);
matrix[D, N] severity_treatment_gcomp = rep_matrix(0.0, D, N);

real gcomp_loose_stools_control = 0.0;
real gcomp_loose_stools_treatment = 0.0;
real gcomp_loose_stools_contrast = 0.0;

real gcomp_peak_loose_stools_control = 0.0;
real gcomp_peak_loose_stools_treatment = 0.0;
real gcomp_peak_loose_stools_contrast = 0.0;

vector[3] gcomp_grade_probs_control = rep_vector(0.0, 3);
vector[3] gcomp_grade_probs_treatment = rep_vector(0.0, 3);
vector[3] gcomp_grade_probs_contrast = rep_vector(0.0, 3);

real gcomp_dysenteric_stools_control = 0.0;
real gcomp_dysenteric_stools_treatment = 0.0;
real gcomp_dysenteric_stools_contrast = 0.0;

real gcomp_total_stool_weight_control = 0.0;
real gcomp_total_stool_weight_treatment = 0.0;
real gcomp_total_stool_weight_contrast = 0.0;

real gcomp_peak_stool_weight_control = 0.0;
real gcomp_peak_stool_weight_treatment = 0.0;
real gcomp_peak_stool_weight_contrast = 0.0;

real gcomp_mean_log_cfu_control = 0.0;
real gcomp_mean_log_cfu_treatment = 0.0;
real gcomp_mean_log_cfu_contrast = 0.0;

real gcomp_peak_log_cfu_control = 0.0;
real gcomp_peak_log_cfu_treatment = 0.0;
real gcomp_peak_log_cfu_contrast = 0.0;

real marg_loose_stools_control = 0.0;
real marg_loose_stools_treatment = 0.0;
real marg_loose_stools_contrast = 0.0;

real marg_peak_loose_stools_control = 0.0;
real marg_peak_loose_stools_treatment = 0.0;
real marg_peak_loose_stools_contrast = 0.0;

vector[3] marg_grade_probs_control = rep_vector(0.0, 3);
vector[3] marg_grade_probs_treatment = rep_vector(0.0, 3);
vector[3] marg_grade_probs_contrast = rep_vector(0.0, 3);

real marg_dysenteric_stools_control = 0.0;
real marg_dysenteric_stools_treatment = 0.0;
real marg_dysenteric_stools_contrast = 0.0;

real marg_total_stool_weight_control = 0.0;
real marg_total_stool_weight_treatment = 0.0;
real marg_total_stool_weight_contrast = 0.0;

real marg_peak_stool_weight_control = 0.0;
real marg_peak_stool_weight_treatment = 0.0;
real marg_peak_stool_weight_contrast = 0.0;

real marg_mean_log_cfu_control = 0.0;
real marg_mean_log_cfu_treatment = 0.0;
real marg_mean_log_cfu_contrast = 0.0;

real marg_peak_log_cfu_control = 0.0;
real marg_peak_log_cfu_treatment = 0.0;
real marg_peak_log_cfu_contrast = 0.0;
