data {
  int<lower=0, upper=1> compute_gq;
  int<lower=1> N;                              // participants
  vector<lower=0, upper=1>[N] treatment;    // 0/1

  // participant-level: total number of loose stools in window
  array[N] int<lower=0> stool_loose_count;

  // event-level (one row per stool)
  int<lower=0> M;                              // total stools (sum of counts)
  array[M] int<lower=1, upper=N> pid;          // participant id for each stool
  array[M] int<lower=1, upper=3> grade;        // 1..3 for grades 3/4/5
  array[M] int<lower=0, upper=1> dysentery;    // loose stool with gross+occult blood

  vector<lower=0>[M] weight;                   // stool weight (must be >0 for observed stools)

  int<lower=0> S;
  array[S] int<lower=1, upper=N> cfu_sample_pid;
  array[S] int<lower=0, upper=1> direct_growth;
  array[S] int<lower=0, upper=1> enrichment_growth;

  int<lower=0> P;
  array[P] int<lower=1, upper=S> plate_sample;
  array[P] int<lower=0> counts;
  vector<lower=0>[P] dilution_factor;
  array[P] int<lower=0, upper=1> agar_is_ss;

  int<lower=0, upper=1> compute_likelihood;

  // Participants with observed onset.
  int<lower=0> N_onset;
  array[N_onset] int<lower=1, upper=N> onset_pid;
  vector<lower=0>[N_onset] onset_time;

  // Participants who never met the endpoint during follow-up.
  int<lower=0> N_never_on;
  array[N_never_on] int<lower=1, upper=N> never_on_pid;
  vector<lower=0>[N_never_on] never_on_followup_time;

  // Participants with observed onset and observed offset.
  int<lower=0> N_offset;
  array[N_offset] int<lower=1, upper=N> offset_pid;
  vector<lower=0>[N_offset] illness_duration;

  real<lower=0> prior_treatment_effect_sd;
  real<lower=0> prior_severity_sigma_sd;
  real<lower=0> prior_cutpoints_sd;
  real<lower=0> prior_categorical_stool_loading_sd;
  real<lower=0> prior_stool_count_intercept_sd;
  real<lower=0> prior_phi_cnt_rate;
  real<lower=0> prior_dysentery_intercept_sd;
  real<lower=0> prior_dysentery_loading_sd;
  real prior_w_int_mean;
  real<lower=0> prior_w_int_sd;
  real<lower=0> prior_w_load_sd;
  real<lower=0> prior_w_sigma_rate;
  real prior_cfu_int_mean;
  real<lower=0> prior_cfu_int_sd;
  real<lower=0> prior_cfu_load_sd;
  real<lower=0> prior_cfu_sample_sigma_rate;

  real<lower=0> prior_conversion_factor_sd;
  real<lower=0> prior_alpha_direct_sd;
  real<lower=0> prior_alpha_enrich_sd;
  real<lower=0> prior_beta_direct_sd;
  real<lower=0> prior_beta_enrich_sd;

  real<lower=0> prior_onset_intercept_sd;
  real<lower=0> prior_onset_loading_sd;
  real<lower=0> prior_offset_intercept_sd;
  real<lower=0> prior_offset_loading_sd;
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
  // compute participant-level total weight from stool-level rows
  vector[N] stool_total_weight = rep_vector(0.0, N);
  array[N] int<lower=0> stool_rows_by_pid = rep_array(0, N);

  for (m in 1:M) {
    stool_total_weight[pid[m]] += weight[m];
    stool_rows_by_pid[pid[m]] += 1;
  }

  // sanity: stool rows should match stool_loose_count
  for (i in 1:N) {
    if (stool_rows_by_pid[i] != stool_loose_count[i]) {
      reject("pid rows mismatch at i=", i,
             ": rows=", stool_rows_by_pid[i],
             " but stool_loose_count=", stool_loose_count[i]);
    }
    if (stool_loose_count[i] == 0 && stool_total_weight[i] != 0) {
      reject("Nonzero total weight with zero count at i=", i,
             ": total_weight=", stool_total_weight[i]);
    }
    if (stool_loose_count[i] > 0 && stool_total_weight[i] <= 0) {
      reject("Nonpositive total weight with positive count at i=", i,
             ": total_weight=", stool_total_weight[i]);
    }

  }

  // indices for participants with any stools (so lognormal is well-defined)
  int<lower=0> N_pos = 0;
  for (i in 1:N)
    if (stool_loose_count[i] > 0) N_pos += 1;

  array[N_pos] int<lower=1, upper=N> idx_pos;
  {
    int pos = 1;
    for (i in 1:N) if (stool_loose_count[i] > 0) {
      idx_pos[pos] = i;
      pos += 1;
    }
  }
  {
    int i_ss = 1;
    int i_mac = 1;
    for (p in 1:P) {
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
  real onset_log_scale_intercept;
  real onset_loading;

  real offset_log_scale_intercept;
  real offset_loading;

  real onset_log_shape;
  real offset_log_shape;

  real<lower=0> cfu_sample_sigma; // log-scale residual SD
  // ordered logistic (event-level)
  real treatment_effect;
  real<lower=0> severity_sigma;

  vector[N] z_severity;

  // NB2 total count (subject-level)
  real<lower=0> phi_cnt;
  real<lower=0> phi_cfu;
  real stool_count_intercept;

  //real stool_count_loading;

  real<lower=0> categorical_stool_loading;
  ordered[2] cutpoints;       // cutpoints for 3 categories

  //dysentery
  real dysentery_intercept;
  real dysentery_loading;


  // per loose stool weight model
  real w_load;
  real w_int;
  real<lower=0> w_sigma;

  // cfu 
  real cfu_int;                   // log-scale intercept
  real cfu_load;                  // loading of severity on log CFU
  real conversion_factor;
  real alpha_direct;
  real alpha_enrich;
  real<lower=0> beta_direct;
  real<lower=0> beta_enrich;
  
  vector[S] log_cfu_ss;
  // vector[S] log_cfu_ss_z;
}

transformed parameters {
  real<lower=0> onset_shape = exp(onset_log_shape);
  real<lower=0> offset_shape = exp(offset_log_shape);

  vector[N] severity = treatment_effect * (treatment - 0.5)
    + severity_sigma * z_severity;

  real stool_count_loading = 1; // fixed on purpose
  // vector[S] log_cfu_ss = (cfu_int + cfu_load * severity[cfu_sample_pid]) + log_cfu_ss_z*cfu_sample_sigma;
}

model {

  vector[N] eta_stool_count = stool_count_intercept + stool_count_loading*severity;
  vector[M] eta_stool_categorical = categorical_stool_loading * severity[pid];
  vector[M] eta_dysentery = dysentery_intercept + dysentery_loading * severity[pid];
  treatment_effect ~ normal(0, prior_treatment_effect_sd);

  onset_log_scale_intercept ~ normal(0, prior_onset_intercept_sd);
  onset_loading ~ normal(0, prior_onset_loading_sd);

  offset_log_scale_intercept ~ normal(0, prior_offset_intercept_sd);
  offset_loading ~ normal(0, prior_offset_loading_sd);

  onset_log_shape ~ normal(0, 0.5);
  offset_log_shape ~ normal(0, 0.5);

  z_severity ~ std_normal();
  severity_sigma ~ normal(0, prior_severity_sigma_sd);

  // stool count/category priors
  cutpoints ~ normal(0, prior_cutpoints_sd);
  categorical_stool_loading ~ normal(0, prior_categorical_stool_loading_sd);
  stool_count_intercept ~ normal(0, prior_stool_count_intercept_sd);
  phi_cnt ~ exponential(prior_phi_cnt_rate);
  phi_cfu ~ inv_gamma(0.4, 0.3);

  //dysentery
  dysentery_intercept ~ normal(0, prior_dysentery_intercept_sd);
  dysentery_loading ~ normal(0, prior_dysentery_loading_sd);

  w_int ~ normal(prior_w_int_mean, prior_w_int_sd);
  w_load ~ normal(0, prior_w_load_sd);
  w_sigma ~ exponential(prior_w_sigma_rate);

  // ordinal likelihood (vectorized over events)
  grade ~ ordered_logistic(eta_stool_categorical, cutpoints);
  dysentery ~ bernoulli_logit(eta_dysentery);

  // count likelihood (vectorized over subjects)
  stool_loose_count ~ neg_binomial_2_log(eta_stool_count, phi_cnt);

  if (N_onset > 0) {
    vector[N_onset] onset_log_scale =
      onset_log_scale_intercept + onset_loading * severity[onset_pid];
    onset_time ~ weibull(onset_shape, exp(onset_log_scale));
  }

  if (N_never_on > 0) {
    vector[N_never_on] never_on_log_scale =
      onset_log_scale_intercept + onset_loading * severity[never_on_pid];
    target += weibull_lccdf(
      never_on_followup_time |
      onset_shape,
      exp(never_on_log_scale)
    );
  }

  if (N_offset > 0) {
    vector[N_offset] offset_log_scale =
      offset_log_scale_intercept + offset_loading * severity[offset_pid];
    illness_duration ~ weibull(offset_shape, exp(offset_log_scale));
  }
  if (N_pos > 0) {
    stool_total_weight[idx_pos] ./ to_vector(stool_loose_count[idx_pos]) ~ lognormal(
      w_int  + w_load * severity[idx_pos],
      w_sigma
    );
  }

  // cfu endpoint  
  cfu_int ~ normal(prior_cfu_int_mean, prior_cfu_int_sd);
  cfu_load ~ normal(0, prior_cfu_load_sd);
  cfu_sample_sigma ~ exponential(prior_cfu_sample_sigma_rate);
  
  conversion_factor ~ normal(0, prior_conversion_factor_sd);
  alpha_direct ~ normal(0, prior_alpha_direct_sd);
  alpha_enrich ~ normal(0, prior_alpha_enrich_sd);
  beta_direct ~ normal(0, prior_beta_direct_sd);
  beta_enrich ~ normal(0, prior_beta_enrich_sd);

  if (S > 0) {
    vector[S] mu_cfu_sample;
     mu_cfu_sample = cfu_int + cfu_load * severity[cfu_sample_pid];

    // log_cfu_ss_z ~ normal(0, 1);
    log_cfu_ss ~ normal(mu_cfu_sample, cfu_sample_sigma);
    direct_growth ~ bernoulli_logit(alpha_direct + beta_direct * log_cfu_ss);
    enrichment_growth ~ bernoulli_logit(alpha_enrich + beta_enrich * log_cfu_ss);
  }

  if (P_ss > 0) {
    //ss_counts ~ neg_binomial_2_log(log_cfu_ss[ss_plate_sample] + log_ss_dilution_factor, phi_cfu);
    ss_counts ~ poisson_log(log_cfu_ss[ss_plate_sample] + log_ss_dilution_factor);
  }

  if (P_mac > 0) {
    //mac_counts ~ neg_binomial_2_log(
      //(log_cfu_ss[mac_plate_sample] - conversion_factor) + log_mac_dilution_factor, phi_cfu
    //);
    mac_counts ~ poisson_log(
      (log_cfu_ss[mac_plate_sample] - conversion_factor) + log_mac_dilution_factor
    );
  }
}

generated quantities {
  #include "aggregate_glm_gq_decl.stan"
  #include "aggregate_glm_gq_body.stan"
}
