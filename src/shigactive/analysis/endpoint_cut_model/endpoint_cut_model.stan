data {
  int<lower=1> N;
  int<lower=1> D;
  array[N] int<lower=0, upper=1> treatment;
  matrix[N, D] severity_by_day;
  int<lower=1> N_control;
  int<lower=1> N_treatment;
  array[N_control] int<lower=1, upper=N> control_pid_index;
  array[N_treatment] int<lower=1, upper=N> treatment_pid_index;
  vector<lower=0>[D] interval_length_hours;
  matrix<lower=0>[N, D] unqualified_exposure_hours;
  matrix<lower=0>[N, D] qualified_exposure_hours;
  array[N, D] int<lower=0> number_on_events_by_day;
  array[N, D] int<lower=0> number_off_events_by_day;
  real prior_alpha_on_mean;
  real<lower=0> prior_alpha_on_sd;
  real<lower=0> prior_alpha_on_treatment_sd;
  real prior_beta_on_mean;
  real<lower=0> prior_beta_on_sd;
  real prior_alpha_off_mean;
  real<lower=0> prior_alpha_off_sd;
  real<lower=0> prior_alpha_off_treatment_sd;
  real prior_beta_off_mean;
  real<lower=0> prior_beta_off_sd;
}
transformed data {
  int N_on_risk_rows = 0;
  int N_off_risk_rows = 0;
  
  for (participant_index in 1 : N) {
    for (day_index in 1 : D) {
      if (unqualified_exposure_hours[participant_index, day_index] > 0) {
        N_on_risk_rows += 1;
      }
      if (qualified_exposure_hours[participant_index, day_index] > 0) {
        N_off_risk_rows += 1;
      }
      
      if (unqualified_exposure_hours[participant_index, day_index] == 0
          && number_on_events_by_day[participant_index, day_index] > 0) {
        reject("On event with zero unqualified exposure.");
      }
      
      if (qualified_exposure_hours[participant_index, day_index] == 0
          && number_off_events_by_day[participant_index, day_index] > 0) {
        reject("Off event with zero qualified exposure.");
      }
    }
  }
  
  array[N_on_risk_rows] int<lower=0> number_on_events;
  vector[N_on_risk_rows] log_unqualified_exposure_hours;
  vector[N_on_risk_rows] severity_on_risk;
  array[N_on_risk_rows] int<lower=1, upper=N> on_risk_pid;
  vector[N_on_risk_rows] treatment_centered_on_risk;
  
  array[N_off_risk_rows] int<lower=0> number_off_events;
  vector[N_off_risk_rows] log_qualified_exposure_hours;
  vector[N_off_risk_rows] severity_off_risk;
  array[N_off_risk_rows] int<lower=1, upper=N> off_risk_pid;
  vector[N_off_risk_rows] treatment_centered_off_risk;
  vector[N] treatment_centered_vector;
  
  {
    int on_risk_row = 1;
    int off_risk_row = 1;
    
    for (participant_index in 1 : N) {
      treatment_centered_vector[participant_index] = treatment[participant_index]
                                                     - 0.5;
      for (day_index in 1 : D) {
        if (unqualified_exposure_hours[participant_index, day_index] > 0) {
          number_on_events[on_risk_row] = number_on_events_by_day[participant_index, day_index];
          
          log_unqualified_exposure_hours[on_risk_row] = log(
                                                            unqualified_exposure_hours[participant_index, day_index]);
          
          severity_on_risk[on_risk_row] = severity_by_day[participant_index, day_index];
          
          on_risk_pid[on_risk_row] = participant_index;
          treatment_centered_on_risk[on_risk_row] = treatment[participant_index]
                                                    - 0.5;
          
          on_risk_row += 1;
        }
        
        if (qualified_exposure_hours[participant_index, day_index] > 0) {
          number_off_events[off_risk_row] = number_off_events_by_day[participant_index, day_index];
          
          log_qualified_exposure_hours[off_risk_row] = log(
                                                           qualified_exposure_hours[participant_index, day_index]);
          
          severity_off_risk[off_risk_row] = severity_by_day[participant_index, day_index];
          
          off_risk_pid[off_risk_row] = participant_index;
          treatment_centered_off_risk[off_risk_row] = treatment[participant_index]
                                                      - 0.5;
          
          off_risk_row += 1;
        }
      }
    }
  }
}
parameters {
  real alpha_on_control;
  real delta_alpha_on_treatment;
  real beta_on;
  real alpha_off_control;
  real delta_alpha_off_treatment;
  real beta_off;
}
model {
  alpha_on_control ~ normal(prior_alpha_on_mean, prior_alpha_on_sd);
  delta_alpha_on_treatment ~ normal(0, prior_alpha_on_treatment_sd);
  beta_on ~ normal(prior_beta_on_mean, prior_beta_on_sd);
  alpha_off_control ~ normal(prior_alpha_off_mean, prior_alpha_off_sd);
  delta_alpha_off_treatment ~ normal(0, prior_alpha_off_treatment_sd);
  beta_off ~ normal(prior_beta_off_mean, prior_beta_off_sd);

  number_on_events ~ poisson_log(
                                  log_unqualified_exposure_hours
                                  + alpha_on_control
                                  + delta_alpha_on_treatment
                                    * treatment_centered_on_risk
                                  + beta_on * severity_on_risk);
  
  number_off_events ~ poisson_log(
                                   log_qualified_exposure_hours
                                   + alpha_off_control
                                   + delta_alpha_off_treatment
                                     * treatment_centered_off_risk
                                   + beta_off * severity_off_risk);
}
generated quantities {
  vector[N] expected_duration_hours;
  real mean_expected_duration_placebo;
  real mean_expected_duration_treatment;
  real duration_effect_model;
  real raw_mean_duration_obs_placebo = 0;
  real raw_mean_duration_obs_treatment = 0;
  real raw_duration_effect_obs;
  
  {
    vector[N] probability_qualified_start = rep_vector(0.0, N);
    vector[N] total_expected_duration = rep_vector(0.0, N);
    
    for (day_index in 1 : D) {
      vector[N] severity_today = col(severity_by_day, day_index);
      vector[N] hazard_on = exp(
                                 alpha_on_control
                                 + delta_alpha_on_treatment
                                   * treatment_centered_vector
                                 + beta_on * severity_today);
      vector[N] hazard_off = exp(
                                  alpha_off_control
                                  + delta_alpha_off_treatment
                                    * treatment_centered_vector
                                  + beta_off * severity_today);
      vector[N] total_hazard = hazard_on + hazard_off;
      vector[N] stationary_probability = hazard_on ./ total_hazard;
      vector[N] survival_factor = exp(
                                      -total_hazard
                                      * interval_length_hours[day_index]);
      vector[N] expected_qualified_time = stationary_probability
                                          * interval_length_hours[day_index]
                                          + (probability_qualified_start
                                             - stationary_probability)
                                            .* (rep_vector(1.0, N)
                                                - survival_factor)
                                            ./ total_hazard;
      vector[N] probability_qualified_end = stationary_probability
                                            + (probability_qualified_start
                                               - stationary_probability)
                                              .* survival_factor;
      
      total_expected_duration += expected_qualified_time;
      probability_qualified_start = probability_qualified_end;
    }
    
    expected_duration_hours = total_expected_duration;
    mean_expected_duration_placebo = mean(
                                          expected_duration_hours[control_pid_index]);
    mean_expected_duration_treatment = mean(
                                            expected_duration_hours[treatment_pid_index]);
    duration_effect_model = mean_expected_duration_treatment
                            - mean_expected_duration_placebo;
  }
  
  for (participant_index in 1 : N_control) {
    raw_mean_duration_obs_placebo += sum(
                                         qualified_exposure_hours[control_pid_index[participant_index]]);
  }
  raw_mean_duration_obs_placebo /= N_control;
  
  for (participant_index in 1 : N_treatment) {
    raw_mean_duration_obs_treatment += sum(
                                           qualified_exposure_hours[treatment_pid_index[participant_index]]);
  }
  raw_mean_duration_obs_treatment /= N_treatment;
  raw_duration_effect_obs = raw_mean_duration_obs_treatment
                            - raw_mean_duration_obs_placebo;
}
