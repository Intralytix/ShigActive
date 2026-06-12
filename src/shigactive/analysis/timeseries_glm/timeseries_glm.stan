functions {
  
}
data {
  int<lower=0, upper=1> compute_gq;
  int<lower=0, upper=1> compute_log_lik;
  int<lower=0, upper=1> compute_posterior_predictive;
  int<lower=0, upper=1> compute_prior_predictive;
  int<lower=0, upper=1> compute_expected_values;
  int<lower=0, upper=1> compute_gcomp;
  int<lower=0> gcomp_reps;
  int<lower=1> N;
  int<lower=1> D;
  int<lower=1> ND;
  int<lower=0> T;
  int<lower=1> severity_size;
  vector<lower=0, upper=1>[N] treatment;
  int<lower=1> N_control;
  int<lower=1> N_treatment;
  array[N_control] int<lower=1, upper=N> control_pid_index;
  array[N_treatment] int<lower=1, upper=N> treatment_pid_index;
  
  array[ND] int<lower=0> stool_loose_count_day_flat;
  array[ND] int<lower=1, upper=severity_size> stool_day_severity_index;
  
  int<lower=0> M;
  array[M] int<lower=1, upper=severity_size> stool_severity_index;
  array[M] int<lower=1, upper=3> grade;
  array[M] int<lower=0, upper=1> dysentery;
  
  int<lower=0> N_weight_obs;
  array[N_weight_obs] int<lower=1, upper=severity_size> weight_obs_severity_index;
  vector<lower=0>[N_weight_obs] stool_weight_obs;
  
  int<lower=0> S;
  array[S] int<lower=1, upper=severity_size> cfu_sample_severity_index;
  array[S] int<lower=0, upper=1> direct_growth;
  array[S] int<lower=0, upper=1> enrichment_growth;
  
  int<lower=0> P;
  array[P] int<lower=1, upper=S> plate_sample;
  array[P] int<lower=0> counts;
  vector<lower=0>[P] dilution_factor;
  array[P] int<lower=0, upper=1> agar_is_ss;
  
  real stool_count_intercept_prior_mean;
  real<lower=0> stool_count_intercept_prior_sd;
  real<lower=0> severity_smoothing_sd;
  real<lower=0> severity_smoothing_mean;
  
  real prior_treatment_effect_mean;
  real<lower=0> prior_treatment_effect_sd;
  real<lower=0> prior_severity_sigma_sd;
  real<lower=0> prior_day_residual_sigma_sd;
  
  real average_human_temp_f;
  real<lower=0> fever_severity_smoothing_sd;
  real<lower=0> prior_fever_loading_sd;
  real<lower=0> prior_fever_treatment_effect_sd;
  real<lower=0> prior_fever_severity_sigma_sd;
  real<lower=0> prior_fever_day_residual_sigma_sd;
  real<lower=0> prior_sigma_fever_rate;
  
  real<lower=0> prior_cutpoints_sd;
  real<lower=0> prior_categorical_stool_loading_sd;
  real<lower=0> prior_phi_cnt_rate;
  
  real prior_dysentery_intercept_mean;
  real<lower=0> prior_dysentery_intercept_sd;
  real<lower=0> prior_dysentery_loading_sd;
  
  real prior_w_int_mean;
  real<lower=0> prior_w_int_sd;
  real<lower=0> prior_w_load_sd;
  // real<lower=0> prior_w_sigma_rate;
  real<lower=0> prior_w_shape_rate;
  
  real prior_cfu_int_mean;
  real<lower=0> prior_cfu_int_sd;
  real prior_cfu_load_mean;
  real<lower=0> prior_cfu_load_sd;
  real<lower=0> prior_cfu_sample_sigma_rate;
  
  real prior_conversion_factor_mean;
  real<lower=0> prior_conversion_factor_sd;
  real prior_alpha_direct_mean;
  real<lower=0> prior_alpha_direct_sd;
  real prior_alpha_enrich_mean;
  real<lower=0> prior_alpha_enrich_sd;
  real<lower=0> prior_beta_direct_mean;
  real<lower=0> prior_beta_direct_sd;
  real<lower=0> prior_beta_enrich_mean;
  real<lower=0> prior_beta_enrich_sd;
  
  array[ND] int<lower=1, upper=N> stool_day_pid;
  array[M] int<lower=1, upper=N> stool_event_pid;
  array[N_weight_obs] int<lower=1, upper=N> weight_obs_pid;
  array[S] int<lower=1, upper=N> cfu_sample_pid;
}
transformed data {
  int<lower=0> P_ss = sum(agar_is_ss);
  int<lower=0> P_mac = P - P_ss;
  
  array[P_ss] int<lower=1, upper=S> ss_plate_sample;
  array[P_ss] int<lower=0> ss_counts;
  vector<lower=0>[P_ss] ss_dilution_factor;
  vector[P_ss] log_ss_dilution_factor;
  
  array[P_mac] int<lower=1, upper=S> mac_plate_sample;
  array[P_mac] int<lower=0> mac_counts;
  vector<lower=0>[P_mac] mac_dilution_factor;
  vector[P_mac] log_mac_dilution_factor;
  
  // center treatment
  
  vector[N] treatment_centered = treatment - rep_vector(0.5, N);
  
  {
    int i_ss = 1;
    int i_mac = 1;
    for (p in 1 : P) {
      if (agar_is_ss[p] == 1) {
        ss_plate_sample[i_ss] = plate_sample[p];
        ss_counts[i_ss] = counts[p];
        ss_dilution_factor[i_ss] = dilution_factor[p];
        i_ss += 1;
      } else {
        mac_plate_sample[i_mac] = plate_sample[p];
        mac_counts[i_mac] = counts[p];
        mac_dilution_factor[i_mac] = dilution_factor[p];
        i_mac += 1;
      }
    }
  }
  
  if (P_ss > 0) {
    log_ss_dilution_factor = log(ss_dilution_factor);
  }
  if (P_mac > 0) {
    log_mac_dilution_factor = log(mac_dilution_factor);
  }
}
parameters {
  // real treatment_effect;
  real stool_count_intercept;
  
  real<lower=0> severity_sigma;
  real<lower=0> severity_smoothing;
  
  // real<lower=0> phi_cnt;
  
  real<lower=0> categorical_stool_loading;
  ordered[2] cutpoints;
  
  real dysentery_intercept;
  real dysentery_loading;
  
  real w_int;
  real w_load;
  // real<lower=0> w_sigma;
  real<lower=0> w_shape;
  
  real cfu_int;
  real cfu_load;
  real<lower=0> cfu_sample_sigma;
  
  real conversion_factor;
  real alpha_direct;
  real alpha_enrich;
  real<lower=0> beta_direct;
  real<lower=0> beta_enrich;
  
  vector[D - 2] treatment_effects;
  vector[D - 2] severity_mean_raw;
  real<lower=0> day_residual_sigma;
  sum_to_zero_vector[N_control] z_participant_control_raw;
  sum_to_zero_vector[N_treatment] z_participant_treatment_raw;
  array[T] sum_to_zero_vector[N_control] z_day_control_raw;
  array[T] sum_to_zero_vector[N_treatment] z_day_treatment_raw;
  
  vector[S] log_cfu_ss;
}
transformed parameters {
  vector[D] severity_mean;
  vector[D] treatment_effects_full;
  // vector[D] fever_treatment_effects_full;
  
  severity_mean[1] = 0;
  severity_mean[2] = 0;
  // severity_mean[3:D] = severity_mean_free;
  
  if (D > 2) {
    severity_mean[3 : D] = severity_smoothing
                           * cumulative_sum(severity_mean_raw);
  }
  treatment_effects_full[1] = 0;
  treatment_effects_full[2] = 0;
  treatment_effects_full[3 : D] = treatment_effects;
}
model {
  vector[severity_size] severity;
  vector[N] z_severity_current = rep_vector(0, N);
  
  severity_smoothing ~ normal(severity_smoothing_mean, severity_smoothing_sd);
  
  z_participant_control_raw ~ normal(0, 1);
  z_participant_treatment_raw ~ normal(0, 1);
  
  for (t in 1 : T) {
    z_day_control_raw[t] ~ normal(0, 1);
    z_day_treatment_raw[t] ~ normal(0, 1);
  }
  
  z_severity_current[1 : N_control] = z_participant_control_raw;
  z_severity_current[(N_control + 1) : N] = z_participant_treatment_raw;
  
  severity = rep_vector(0, severity_size);
  
  if (T > 0) {
    for (t in 1 : T) {
      int day_idx = t + 2;
      int block_start = 2 + (t - 1) * N;
      int block_end = 1 + t * N;
      vector[N] z_severity_day_current = rep_vector(0, N);
      z_severity_day_current[1 : N_control] = z_day_control_raw[t];
      z_severity_day_current[(N_control + 1) : N] = z_day_treatment_raw[t];
      
      severity[block_start : block_end] = severity_mean[day_idx]
                                          + treatment_effects_full[day_idx]
                                            * treatment_centered
                                          + severity_sigma
                                            * z_severity_current
                                          + day_residual_sigma
                                            * z_severity_day_current;
    }
  }
  
  severity_mean_raw ~ std_normal();
  treatment_effects ~ normal(prior_treatment_effect_mean,
                             prior_treatment_effect_sd);
  
  stool_count_intercept ~ normal(stool_count_intercept_prior_mean,
                                 stool_count_intercept_prior_sd);
  severity_sigma ~ normal(0, prior_severity_sigma_sd);
  
  day_residual_sigma ~ normal(0, prior_day_residual_sigma_sd);
  
  cutpoints ~ normal(0, prior_cutpoints_sd);
  categorical_stool_loading ~ normal(0, prior_categorical_stool_loading_sd);
  
  dysentery_intercept ~ normal(prior_dysentery_intercept_mean,
                               prior_dysentery_intercept_sd);
  dysentery_loading ~ normal(0, prior_dysentery_loading_sd);
  
  w_int ~ normal(prior_w_int_mean, prior_w_int_sd);
  w_load ~ normal(0, prior_w_load_sd);
  w_shape ~ exponential(prior_w_shape_rate);
  
  cfu_int ~ normal(prior_cfu_int_mean, prior_cfu_int_sd);
  cfu_load ~ normal(prior_cfu_load_mean, prior_cfu_load_sd);
  cfu_sample_sigma ~ exponential(prior_cfu_sample_sigma_rate);
  
  conversion_factor ~ normal(prior_conversion_factor_mean,
                             prior_conversion_factor_sd);
  alpha_direct ~ normal(prior_alpha_direct_mean, prior_alpha_direct_sd);
  alpha_enrich ~ normal(prior_alpha_enrich_mean, prior_alpha_enrich_sd);
  beta_direct ~ normal(prior_beta_direct_mean, prior_beta_direct_sd);
  beta_enrich ~ normal(prior_beta_enrich_mean, prior_beta_enrich_sd);
  
  stool_loose_count_day_flat ~ poisson_log(
                                           stool_count_intercept
                                           + severity[stool_day_severity_index]);
  
  if (M > 0) {
    vector[M] s_stool = severity[stool_severity_index];
    grade ~ ordered_logistic(categorical_stool_loading * s_stool, cutpoints);
    dysentery ~ bernoulli_logit(
                                dysentery_intercept
                                + dysentery_loading * s_stool);
  }
  
  if (N_weight_obs > 0) {
    vector[N_weight_obs] w_mu = exp(
                                    w_int
                                    + w_load
                                      * severity[weight_obs_severity_index]);
    stool_weight_obs ~ gamma(w_shape, w_shape ./ w_mu);
  }
  
  if (S > 0) {
    vector[S] mu_cfu_sample;
    mu_cfu_sample = cfu_int + cfu_load * severity[cfu_sample_severity_index];
    
    log_cfu_ss ~ normal(mu_cfu_sample, cfu_sample_sigma);
    direct_growth ~ bernoulli_logit(alpha_direct + beta_direct * log_cfu_ss);
    enrichment_growth ~ bernoulli_logit(
                                        alpha_enrich
                                        + beta_enrich * log_cfu_ss);
  }
  
  if (P_ss > 0) {
    ss_counts ~ poisson_log(
                            log_cfu_ss[ss_plate_sample]
                            + log_ss_dilution_factor);
  }
  
  if (P_mac > 0) {
    mac_counts ~ poisson_log(
                             (log_cfu_ss[mac_plate_sample]
                              - conversion_factor)
                             + log_mac_dilution_factor);
  }
}
generated quantities {
  #include timeseries_glm_gq_decl.stan
  
  #include timeseries_glm_gq_body.stan
}
