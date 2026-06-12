data {
  int<lower=1> S; // Number of stool samples
  int<lower=1> P; // Total number of counted plates
  array[P] int<lower=1, upper=S> plate_sample;
  array[P] int<lower=0> counts;
  vector<lower=0>[P] dilution_factor; // nominal dilution * stool weight_g
  array[P] int<lower=0, upper=1> agar_is_ss;
  
  array[S] int<lower=0, upper=1> direct_growth;
  array[S] int<lower=0, upper=1> enrichment_growth;
  
  int<lower=0> S_pfu;
  array[S_pfu] int<lower=1> pfu_sample_pid;
  array[S_pfu] int pfu_sample_day;
  array[S_pfu] int pfu_sample_day_raw;
  
  int<lower=0> P_pfu_obs;
  array[P_pfu_obs] int<lower=1> pfu_obs_sample;
  array[P_pfu_obs] int<lower=0> pfu_obs_counts;
  vector<lower=0>[P_pfu_obs] pfu_obs_exposure_g;
  
  int<lower=0> P_pfu_right;
  array[P_pfu_right] int<lower=1> pfu_right_sample;
  array[P_pfu_right] int<lower=0> pfu_right_lower;
  vector<lower=0>[P_pfu_right] pfu_right_exposure_g;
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
  // ln(SS) = ln(MAC) + conversion_factor
  real conversion_factor;
  
  // Binary detection parameters
  real alpha_direct;
  real alpha_enrich;
  real<lower=0> beta_direct;
  real<lower=0> beta_enrich;
  // Latent SS-scale burden per sample
  // vector<lower=0>[S] cfu_ss;
  vector[S] log_cfu_ss;
  
  // Latent PFU burden per participant-day sample
  vector[S_pfu] log_pfu_g;
}
transformed parameters {
  // vector[S] log_cfu_ss = log(cfu_ss);
}
model {
  log_cfu_ss ~ normal(-3, 10);
  if (S_pfu > 0) {
    log_pfu_g ~ normal(-1, 5);
  }
  //cfu_ss ~ exponential(0.001);
  
  conversion_factor ~ normal(0, 1);
  
  // Broad binary priors
  alpha_direct ~ normal(0, 5);
  alpha_enrich ~ normal(0, 5);
  beta_direct ~ normal(0, 5);
  beta_enrich ~ normal(0, 5);
  
  // SS is primary measurement scale
  if (P_ss > 0) {
    ss_counts ~ poisson_log(
                            log_cfu_ss[ss_plate_sample]
                            + log_ss_dilution_factor);
  }
  
  // MAC is linked through conversion from SS scale
  if (P_mac > 0) {
    mac_counts ~ poisson_log(
                             (log_cfu_ss[mac_plate_sample]
                              - conversion_factor)
                             + log_mac_dilution_factor);
  }
  
  // Binary growth indicators use SS-scale latent burden as covariate
  direct_growth ~ bernoulli_logit(alpha_direct + beta_direct * log_cfu_ss);
  enrichment_growth ~ bernoulli_logit(
                                      alpha_enrich + beta_enrich * log_cfu_ss);
  
  // PFU observed plate counts
  if (P_pfu_obs > 0) {
    pfu_obs_counts ~ poisson_log(
                                 log_pfu_g[pfu_obs_sample]
                                 + log(pfu_obs_exposure_g));
  }
  
  // PFU right-censored counts (>30 or TNTC) encoded as P(X > 30)
  if (P_pfu_right > 0) {
    for (p in 1 : P_pfu_right) {
      target += poisson_lccdf(pfu_right_lower[p] |
                              exp(
                                  log_pfu_g[pfu_right_sample[p]]
                                  + log(pfu_right_exposure_g[p])));
    }
  }
}
generated quantities {
  vector[S] log10_cfu_g = log_cfu_ss / log(10.0);
  vector[S_pfu] log10_pfu_g;
  
  for (s in 1 : S_pfu) {
    log10_pfu_g[s] = log_pfu_g[s] / log(10.0);
  }
}
