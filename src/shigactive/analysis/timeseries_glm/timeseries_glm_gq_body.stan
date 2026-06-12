if (compute_log_lik == 1 || compute_expected_values == 1 || compute_gcomp == 1
    || compute_posterior_predictive == 1 || compute_prior_predictive == 1) {
  vector[severity_size] severity_flat = rep_vector(0, severity_size);
  vector[N] z_severity_current = rep_vector(0, N);

  z_severity_current[1 : N_control] = z_participant_control_raw;
  z_severity_current[(N_control + 1) : N] = z_participant_treatment_raw;

  if (T > 0) {
    for (t in 1:T) {
      int day_idx = t + 2;
      int block_start = 2 + (t - 1) * N;
      int block_end = 1 + t * N;
      vector[N] severity_day;
      vector[N] z_severity_day_current = rep_vector(0, N);
      z_severity_day_current[1 : N_control] = z_day_control_raw[t];
      z_severity_day_current[(N_control + 1) : N] = z_day_treatment_raw[t];

      severity_day =
        severity_mean[day_idx]
        + treatment_effects_full[day_idx] * treatment_centered
        + severity_sigma * z_severity_current
        + day_residual_sigma * z_severity_day_current;
      severity_flat[block_start:block_end] = severity_day;
      for (n in 1:N) {
        severity[day_idx, n] = severity_day[n];
      }
    }
  }

  if (compute_posterior_predictive == 1 || compute_prior_predictive == 1) {
    for (i in 1:ND) {
      stool_loose_count_day_rep[i] = poisson_log_rng(
        stool_count_intercept + severity_flat[stool_day_severity_index[i]]
      );
    }

    for (m in 1:M) {
      grade_rep[m] = ordered_logistic_rng(
        categorical_stool_loading * severity_flat[stool_severity_index[m]],
        cutpoints
      );
      dysentery_rep[m] = bernoulli_logit_rng(
        dysentery_intercept + dysentery_loading * severity_flat[stool_severity_index[m]]
      );
    }

    for (i in 1:N_weight_obs) {
      // stool_weight_rep[i] = lognormal_rng(
      //   w_int + w_load * severity_flat[weight_obs_severity_index[i]],
      //   w_sigma
      // );
      real w_mu = exp(w_int + w_load * severity_flat[weight_obs_severity_index[i]]);
      stool_weight_rep[i] = gamma_rng(w_shape, w_shape / w_mu);
    }

    for (s in 1:S) {
      direct_growth_rep[s] = bernoulli_logit_rng(alpha_direct + beta_direct * log_cfu_ss[s]);
      enrichment_growth_rep[s] = bernoulli_logit_rng(alpha_enrich + beta_enrich * log_cfu_ss[s]);
    }

    for (p in 1:P_ss) {
      ss_counts_rep[p] = poisson_log_rng(log_cfu_ss[ss_plate_sample[p]] + log_ss_dilution_factor[p]);
    }

    for (p in 1:P_mac) {
      mac_counts_rep[p] = poisson_log_rng((log_cfu_ss[mac_plate_sample[p]] - conversion_factor) + log_mac_dilution_factor[p]);
    }
  }

  if (compute_log_lik == 1) {
    for (i in 1:ND) {
      log_lik_stool_count[i] = poisson_log_lpmf(stool_loose_count_day_flat[i] | stool_count_intercept + severity_flat[stool_day_severity_index[i]]);
      log_lik[stool_day_pid[i]] += log_lik_stool_count[i];
    }

    for (m in 1:M) {
      log_lik_grade[m] = ordered_logistic_lpmf(grade[m] | categorical_stool_loading * severity_flat[stool_severity_index[m]], cutpoints);
      log_lik[stool_event_pid[m]] += log_lik_grade[m];

      log_lik_dysentery[m] = bernoulli_logit_lpmf(dysentery[m] | dysentery_intercept + dysentery_loading * severity_flat[stool_severity_index[m]]);
      log_lik[stool_event_pid[m]] += log_lik_dysentery[m];
    }

    for (i in 1:N_weight_obs) {
      // log_lik_weight[i] = lognormal_lpdf(stool_weight_obs[i] | w_int + w_load * severity_flat[weight_obs_severity_index[i]], w_sigma);
      real w_mu = exp(w_int + w_load * severity_flat[weight_obs_severity_index[i]]);
      log_lik_weight[i] = gamma_lpdf(stool_weight_obs[i] | w_shape, w_shape / w_mu);
      log_lik[weight_obs_pid[i]] += log_lik_weight[i];
    }

    for (s in 1:S) {
      log_lik_cfu_direct[s] = bernoulli_logit_lpmf(direct_growth[s] | alpha_direct + beta_direct * log_cfu_ss[s]);
      log_lik[cfu_sample_pid[s]] += log_lik_cfu_direct[s];

      log_lik_cfu_enrich[s] = bernoulli_logit_lpmf(enrichment_growth[s] | alpha_enrich + beta_enrich * log_cfu_ss[s]);
      log_lik[cfu_sample_pid[s]] += log_lik_cfu_enrich[s];
    }

    for (p in 1:P_ss) {
      log_lik_ss_counts[p] = poisson_log_lpmf(ss_counts[p] | log_cfu_ss[ss_plate_sample[p]] + log_ss_dilution_factor[p]);
      log_lik[cfu_sample_pid[ss_plate_sample[p]]] += log_lik_ss_counts[p];
    }

    for (p in 1:P_mac) {
      log_lik_mac_counts[p] = poisson_log_lpmf(mac_counts[p] | (log_cfu_ss[mac_plate_sample[p]] - conversion_factor) + log_mac_dilution_factor[p]);
      log_lik[cfu_sample_pid[mac_plate_sample[p]]] += log_lik_mac_counts[p];
    }
  }

  if (compute_expected_values == 1) {
    for (d in 1:D) {
      real sum_pbo = 0;
      real sum_tx = 0;
      vector[N] z_severity_day_current = rep_vector(0, N);

      if (d > 2 && T > 0) {
        z_severity_day_current[1 : N_control] = z_day_control_raw[d - 2];
        z_severity_day_current[(N_control + 1) : N] = z_day_treatment_raw[d - 2];
      }
      for (n in 1:N) {
        real resid_val = 0;
        if (d > 2 && T > 0) {
          resid_val = severity_sigma * z_severity_current[n]
                      + day_residual_sigma * z_severity_day_current[n];
        }

        real sev_pbo = severity_mean[d] - 0.5 * treatment_effects_full[d]
                       + resid_val;
        real sev_tx  = severity_mean[d] + 0.5 * treatment_effects_full[d]
                       + resid_val;

        sum_pbo += exp(stool_count_intercept + sev_pbo);
        sum_tx  += exp(stool_count_intercept + sev_tx);
      }
      expected_loose_count_pbo[d] = sum_pbo / N;
      expected_loose_count_tx[d]  = sum_tx / N;
    }
  }

  if (compute_gcomp == 1) {
    vector[severity_size] severity_control_flat = rep_vector(0, severity_size);
    vector[severity_size] severity_treatment_flat = rep_vector(0, severity_size);

    if (T > 0) {
      for (t in 1:T) {
        int day_idx = t + 2;
        int block_start = 2 + (t - 1) * N;
        int block_end = 1 + t * N;
        vector[N] base_day;
        vector[N] control_day;
        vector[N] treatment_day;
        vector[N] z_severity_day_current = rep_vector(0, N);
        z_severity_day_current[1 : N_control] = z_day_control_raw[t];
        z_severity_day_current[(N_control + 1) : N] = z_day_treatment_raw[t];

        base_day = rep_vector(severity_mean[day_idx], N)
                   + severity_sigma * z_severity_current
                   + day_residual_sigma * z_severity_day_current;
        control_day = base_day - 0.5 * treatment_effects_full[day_idx];
        treatment_day = base_day + 0.5 * treatment_effects_full[day_idx];
        severity_control_flat[block_start:block_end] = control_day;
        severity_treatment_flat[block_start:block_end] = treatment_day;
        for (n in 1:N) {
          severity_control_gcomp[day_idx, n] = control_day[n];
          severity_treatment_gcomp[day_idx, n] = treatment_day[n];
        }
      }
    }

    array[gcomp_reps] real loose_stools_control_rep;
    array[gcomp_reps] real loose_stools_treatment_rep;
    array[gcomp_reps] real loose_stools_contrast_rep;
    array[gcomp_reps] real peak_loose_stools_control_rep;
    array[gcomp_reps] real peak_loose_stools_treatment_rep;
    array[gcomp_reps] real peak_loose_stools_contrast_rep;
    array[gcomp_reps] vector[3] grade_probs_control_rep;
    array[gcomp_reps] vector[3] grade_probs_treatment_rep;
    array[gcomp_reps] vector[3] grade_probs_contrast_rep;
    array[gcomp_reps] real dysenteric_stools_control_rep;
    array[gcomp_reps] real dysenteric_stools_treatment_rep;
    array[gcomp_reps] real dysenteric_stools_contrast_rep;
    array[gcomp_reps] real total_stool_weight_control_rep;
    array[gcomp_reps] real total_stool_weight_treatment_rep;
    array[gcomp_reps] real total_stool_weight_contrast_rep;
    array[gcomp_reps] real peak_stool_weight_control_rep;
    array[gcomp_reps] real peak_stool_weight_treatment_rep;
    array[gcomp_reps] real peak_stool_weight_contrast_rep;
    array[gcomp_reps] real mean_log_cfu_control_rep;
    array[gcomp_reps] real mean_log_cfu_treatment_rep;
    array[gcomp_reps] real mean_log_cfu_contrast_rep;
    array[gcomp_reps] real peak_log_cfu_control_rep;
    array[gcomp_reps] real peak_log_cfu_treatment_rep;
    array[gcomp_reps] real peak_log_cfu_contrast_rep;

    for (r in 1:gcomp_reps) {
      real loose_stools_control_r = 0.0;
      real loose_stools_treatment_r = 0.0;
      real peak_loose_stools_control_r = 0.0;
      real peak_loose_stools_treatment_r = 0.0;
      vector[3] grade_probs_control_r = rep_vector(0.0, 3);
      vector[3] grade_probs_treatment_r = rep_vector(0.0, 3);
      real dysenteric_stools_control_r = 0.0;
      real dysenteric_stools_treatment_r = 0.0;
      real total_stool_weight_control_r = 0.0;
      real total_stool_weight_treatment_r = 0.0;
      real peak_stool_weight_control_r = 0.0;
      real peak_stool_weight_treatment_r = 0.0;
      real mean_log_cfu_control_r = 0.0;
      real mean_log_cfu_treatment_r = 0.0;
      real peak_log_cfu_control_r = 0.0;
      real peak_log_cfu_treatment_r = 0.0;

      for (world in 1:2) {
        array[N] int loose_total_pid = rep_array(0, N);
        array[N] int loose_peak_pid = rep_array(0, N);
        array[N] int dysenteric_stools_pid = rep_array(0, N);
        vector[N] stool_weight_total_pid = rep_vector(0.0, N);
        vector[N] stool_weight_peak_pid = rep_vector(0.0, N);
        vector[N] cfu_sum_pid = rep_vector(0.0, N);
        vector[N] cfu_peak_pid = rep_vector(negative_infinity(), N);
        array[N] int has_cfu_pid = rep_array(0, N);
        array[N] int cfu_count_pid = rep_array(0, N);
        vector[3] grade_counts = rep_vector(0.0, 3);

        real arm_mean_loose = 0;
        real arm_mean_peak_loose = 0;
        real arm_grade_total = 0;
        vector[3] arm_grade_probs = rep_vector(0.0, 3);
        real arm_mean_dysenteric_stools = 0;
        real arm_mean_stool_weight = 0;
        real arm_mean_peak_stool_weight = 0;
        real arm_mean_log_cfu = 0;
        real arm_mean_peak_log_cfu = 0;
        real sum_cfu_participant_means = 0;
        real sum_cfu_participant_peaks = 0;
        int participants_with_cfu = 0;
        int participants_with_cfu_peak = 0;

        for (n in 1:N) {
          for (d in 1:D) {
            int nd_idx = (n - 1) * D + d;
            int severity_idx = stool_day_severity_index[nd_idx];
            real severity_nd;
            int stool_count;

            if (world == 1) {
              severity_nd = severity_control_flat[severity_idx];
            } else {
              severity_nd = severity_treatment_flat[severity_idx];
            }

            stool_count = poisson_log_rng(stool_count_intercept + severity_nd);
            loose_total_pid[n] += stool_count;
            if (stool_count > loose_peak_pid[n]) {
              loose_peak_pid[n] = stool_count;
            }

            if (stool_count > 0) {
              real day_stool_weight = 0.0;
              for (k in 1:stool_count) {
                // day_stool_weight += lognormal_rng(w_int + w_load * severity_nd, w_sigma);
                real w_mu = exp(w_int + w_load * severity_nd);
                day_stool_weight += gamma_rng(w_shape, w_shape / w_mu);
              }
              real p_dysentery = inv_logit(
                dysentery_intercept + dysentery_loading * severity_nd
              );
              stool_weight_total_pid[n] += day_stool_weight;
              if (day_stool_weight > stool_weight_peak_pid[n]) {
                stool_weight_peak_pid[n] = day_stool_weight;
              }

              dysenteric_stools_pid[n] += binomial_rng(stool_count, p_dysentery);

              for (k in 1:stool_count) {
                int grade_draw = ordered_logistic_rng(
                  categorical_stool_loading * severity_nd,
                  cutpoints
                );
                grade_counts[grade_draw] += 1;
              }
            }
          }
        }

        if (S > 0) {
          for (s in 1:S) {
            int pid = cfu_sample_pid[s];
            int severity_idx = cfu_sample_severity_index[s];
            real severity_s;
            real log_cfu_draw;

            if (world == 1) {
              severity_s = severity_control_flat[severity_idx];
            } else {
              severity_s = severity_treatment_flat[severity_idx];
            }

            log_cfu_draw = normal_rng(
              cfu_int + cfu_load * severity_s,
              cfu_sample_sigma
            );
            cfu_sum_pid[pid] += log_cfu_draw;
            cfu_count_pid[pid] += 1;
            has_cfu_pid[pid] = 1;
            if (log_cfu_draw > cfu_peak_pid[pid]) {
              cfu_peak_pid[pid] = log_cfu_draw;
            }
          }
        }

        for (n in 1:N) {
          arm_mean_loose += loose_total_pid[n];
          arm_mean_peak_loose += loose_peak_pid[n];
          arm_mean_dysenteric_stools += dysenteric_stools_pid[n];
          arm_mean_stool_weight += stool_weight_total_pid[n];
          arm_mean_peak_stool_weight += stool_weight_peak_pid[n];

          if (cfu_count_pid[n] > 0) {
            sum_cfu_participant_means += cfu_sum_pid[n] / cfu_count_pid[n];
            participants_with_cfu += 1;
          }
          if (has_cfu_pid[n] == 1) {
            sum_cfu_participant_peaks += cfu_peak_pid[n];
            participants_with_cfu_peak += 1;
          }
        }

        arm_mean_loose /= N;
        arm_mean_peak_loose /= N;
        arm_mean_dysenteric_stools /= N;
        arm_mean_stool_weight /= N;
        arm_mean_peak_stool_weight /= N;

        arm_grade_total = sum(grade_counts);
        if (arm_grade_total > 0) {
          arm_grade_probs = grade_counts / arm_grade_total;
        }

        if (participants_with_cfu > 0) {
          arm_mean_log_cfu = sum_cfu_participant_means / participants_with_cfu;
        }
        if (participants_with_cfu_peak > 0) {
          arm_mean_peak_log_cfu = sum_cfu_participant_peaks / participants_with_cfu_peak;
        }

        if (world == 1) {
          loose_stools_control_r = arm_mean_loose;
          peak_loose_stools_control_r = arm_mean_peak_loose;
          grade_probs_control_r = arm_grade_probs;
          dysenteric_stools_control_r = arm_mean_dysenteric_stools;
          total_stool_weight_control_r = arm_mean_stool_weight;
          peak_stool_weight_control_r = arm_mean_peak_stool_weight;
          mean_log_cfu_control_r = arm_mean_log_cfu;
          peak_log_cfu_control_r = arm_mean_peak_log_cfu;
        } else {
          loose_stools_treatment_r = arm_mean_loose;
          peak_loose_stools_treatment_r = arm_mean_peak_loose;
          grade_probs_treatment_r = arm_grade_probs;
          dysenteric_stools_treatment_r = arm_mean_dysenteric_stools;
          total_stool_weight_treatment_r = arm_mean_stool_weight;
          peak_stool_weight_treatment_r = arm_mean_peak_stool_weight;
          mean_log_cfu_treatment_r = arm_mean_log_cfu;
          peak_log_cfu_treatment_r = arm_mean_peak_log_cfu;
        }
      }

      loose_stools_control_rep[r] = loose_stools_control_r;
      loose_stools_treatment_rep[r] = loose_stools_treatment_r;
      loose_stools_contrast_rep[r] = loose_stools_treatment_r - loose_stools_control_r;
      peak_loose_stools_control_rep[r] = peak_loose_stools_control_r;
      peak_loose_stools_treatment_rep[r] = peak_loose_stools_treatment_r;
      peak_loose_stools_contrast_rep[r] =
        peak_loose_stools_treatment_r - peak_loose_stools_control_r;
      grade_probs_control_rep[r] = grade_probs_control_r;
      grade_probs_treatment_rep[r] = grade_probs_treatment_r;
      grade_probs_contrast_rep[r] = grade_probs_treatment_r - grade_probs_control_r;
      dysenteric_stools_control_rep[r] = dysenteric_stools_control_r;
      dysenteric_stools_treatment_rep[r] = dysenteric_stools_treatment_r;
      dysenteric_stools_contrast_rep[r] =
        dysenteric_stools_treatment_r - dysenteric_stools_control_r;
      total_stool_weight_control_rep[r] = total_stool_weight_control_r;
      total_stool_weight_treatment_rep[r] = total_stool_weight_treatment_r;
      total_stool_weight_contrast_rep[r] =
        total_stool_weight_treatment_r - total_stool_weight_control_r;
      peak_stool_weight_control_rep[r] = peak_stool_weight_control_r;
      peak_stool_weight_treatment_rep[r] = peak_stool_weight_treatment_r;
      peak_stool_weight_contrast_rep[r] =
        peak_stool_weight_treatment_r - peak_stool_weight_control_r;
      mean_log_cfu_control_rep[r] = mean_log_cfu_control_r;
      mean_log_cfu_treatment_rep[r] = mean_log_cfu_treatment_r;
      mean_log_cfu_contrast_rep[r] =
        mean_log_cfu_treatment_r - mean_log_cfu_control_r;
      peak_log_cfu_control_rep[r] = peak_log_cfu_control_r;
      peak_log_cfu_treatment_rep[r] = peak_log_cfu_treatment_r;
      peak_log_cfu_contrast_rep[r] =
        peak_log_cfu_treatment_r - peak_log_cfu_control_r;
    }

    gcomp_loose_stools_control = mean(loose_stools_control_rep);
    gcomp_loose_stools_treatment = mean(loose_stools_treatment_rep);
    gcomp_loose_stools_contrast = mean(loose_stools_contrast_rep);
    gcomp_peak_loose_stools_control = mean(peak_loose_stools_control_rep);
    gcomp_peak_loose_stools_treatment = mean(peak_loose_stools_treatment_rep);
    gcomp_peak_loose_stools_contrast = mean(peak_loose_stools_contrast_rep);
    gcomp_dysenteric_stools_control = mean(dysenteric_stools_control_rep);
    gcomp_dysenteric_stools_treatment = mean(dysenteric_stools_treatment_rep);
    gcomp_dysenteric_stools_contrast = mean(dysenteric_stools_contrast_rep);
    gcomp_total_stool_weight_control = mean(total_stool_weight_control_rep);
    gcomp_total_stool_weight_treatment = mean(total_stool_weight_treatment_rep);
    gcomp_total_stool_weight_contrast = mean(total_stool_weight_contrast_rep);
    gcomp_peak_stool_weight_control = mean(peak_stool_weight_control_rep);
    gcomp_peak_stool_weight_treatment = mean(peak_stool_weight_treatment_rep);
    gcomp_peak_stool_weight_contrast = mean(peak_stool_weight_contrast_rep);
    gcomp_mean_log_cfu_control = mean(mean_log_cfu_control_rep);
    gcomp_mean_log_cfu_treatment = mean(mean_log_cfu_treatment_rep);
    gcomp_mean_log_cfu_contrast = mean(mean_log_cfu_contrast_rep);
    gcomp_peak_log_cfu_control = mean(peak_log_cfu_control_rep);
    gcomp_peak_log_cfu_treatment = mean(peak_log_cfu_treatment_rep);
    gcomp_peak_log_cfu_contrast = mean(peak_log_cfu_contrast_rep);

    for (r in 1:gcomp_reps) {
      gcomp_grade_probs_control += grade_probs_control_rep[r];
      gcomp_grade_probs_treatment += grade_probs_treatment_rep[r];
      gcomp_grade_probs_contrast += grade_probs_contrast_rep[r];
    }
    gcomp_grade_probs_control /= gcomp_reps;
    gcomp_grade_probs_treatment /= gcomp_reps;
    gcomp_grade_probs_contrast /= gcomp_reps;

    {
      array[gcomp_reps] real marg_loose_stools_control_rep;
      array[gcomp_reps] real marg_loose_stools_treatment_rep;
      array[gcomp_reps] real marg_loose_stools_contrast_rep;
      array[gcomp_reps] real marg_peak_loose_stools_control_rep;
      array[gcomp_reps] real marg_peak_loose_stools_treatment_rep;
      array[gcomp_reps] real marg_peak_loose_stools_contrast_rep;
      array[gcomp_reps] vector[3] marg_grade_probs_control_rep;
      array[gcomp_reps] vector[3] marg_grade_probs_treatment_rep;
      array[gcomp_reps] vector[3] marg_grade_probs_contrast_rep;
      array[gcomp_reps] real marg_dysenteric_stools_control_rep;
      array[gcomp_reps] real marg_dysenteric_stools_treatment_rep;
      array[gcomp_reps] real marg_dysenteric_stools_contrast_rep;
      array[gcomp_reps] real marg_total_stool_weight_control_rep;
      array[gcomp_reps] real marg_total_stool_weight_treatment_rep;
      array[gcomp_reps] real marg_total_stool_weight_contrast_rep;
      array[gcomp_reps] real marg_peak_stool_weight_control_rep;
      array[gcomp_reps] real marg_peak_stool_weight_treatment_rep;
      array[gcomp_reps] real marg_peak_stool_weight_contrast_rep;
      array[gcomp_reps] real marg_mean_log_cfu_control_rep;
      array[gcomp_reps] real marg_mean_log_cfu_treatment_rep;
      array[gcomp_reps] real marg_mean_log_cfu_contrast_rep;
      array[gcomp_reps] real marg_peak_log_cfu_control_rep;
      array[gcomp_reps] real marg_peak_log_cfu_treatment_rep;
      array[gcomp_reps] real marg_peak_log_cfu_contrast_rep;

      for (r in 1:gcomp_reps) {
        array[N] int loose_total_pid = rep_array(0, N);
        array[N] int loose_peak_pid = rep_array(0, N);
        array[N] int dysenteric_stools_pid = rep_array(0, N);
        vector[N] stool_weight_total_pid = rep_vector(0.0, N);
        vector[N] stool_weight_peak_pid = rep_vector(0.0, N);
        vector[N] cfu_sum_pid = rep_vector(0.0, N);
        vector[N] cfu_peak_pid = rep_vector(negative_infinity(), N);
        array[N] int has_cfu_pid = rep_array(0, N);
        array[N] int cfu_count_pid = rep_array(0, N);
        vector[3] grade_counts_control = rep_vector(0.0, 3);
        vector[3] grade_counts_treatment = rep_vector(0.0, 3);
        real loose_stools_control_r = 0.0;
        real loose_stools_treatment_r = 0.0;
        real peak_loose_stools_control_r = 0.0;
        real peak_loose_stools_treatment_r = 0.0;
        vector[3] grade_probs_control_r = rep_vector(0.0, 3);
        vector[3] grade_probs_treatment_r = rep_vector(0.0, 3);
        real dysenteric_stools_control_r = 0.0;
        real dysenteric_stools_treatment_r = 0.0;
        real total_stool_weight_control_r = 0.0;
        real total_stool_weight_treatment_r = 0.0;
        real peak_stool_weight_control_r = 0.0;
        real peak_stool_weight_treatment_r = 0.0;
        real mean_log_cfu_control_r = 0.0;
        real mean_log_cfu_treatment_r = 0.0;
        real peak_log_cfu_control_r = 0.0;
        real peak_log_cfu_treatment_r = 0.0;
        real arm_grade_total_control = 0.0;
        real arm_grade_total_treatment = 0.0;
        real sum_cfu_participant_means_control = 0.0;
        real sum_cfu_participant_means_treatment = 0.0;
        real sum_cfu_participant_peaks_control = 0.0;
        real sum_cfu_participant_peaks_treatment = 0.0;
        int participants_with_cfu_control = 0;
        int participants_with_cfu_treatment = 0;
        int participants_with_cfu_peak_control = 0;
        int participants_with_cfu_peak_treatment = 0;

        for (n in 1:N) {
          for (d in 1:D) {
            int nd_idx = (n - 1) * D + d;
            int severity_idx = stool_day_severity_index[nd_idx];
            real severity_nd = severity_flat[severity_idx];
            int stool_count = poisson_log_rng(stool_count_intercept + severity_nd);

            loose_total_pid[n] += stool_count;
            if (stool_count > loose_peak_pid[n]) {
              loose_peak_pid[n] = stool_count;
            }

            if (stool_count > 0) {
              real day_stool_weight = 0.0;
              real p_dysentery = inv_logit(
                dysentery_intercept + dysentery_loading * severity_nd
              );

              for (k in 1:stool_count) {
                int grade_draw;
                real w_mu = exp(w_int + w_load * severity_nd);
                day_stool_weight += gamma_rng(w_shape, w_shape / w_mu);
                grade_draw = ordered_logistic_rng(
                  categorical_stool_loading * severity_nd,
                  cutpoints
                );
                if (treatment[n] < 0.5) {
                  grade_counts_control[grade_draw] += 1;
                } else {
                  grade_counts_treatment[grade_draw] += 1;
                }
              }

              stool_weight_total_pid[n] += day_stool_weight;
              if (day_stool_weight > stool_weight_peak_pid[n]) {
                stool_weight_peak_pid[n] = day_stool_weight;
              }

              dysenteric_stools_pid[n] += binomial_rng(stool_count, p_dysentery);
            }
          }
        }

        if (S > 0) {
          for (s in 1:S) {
            int pid = cfu_sample_pid[s];
            int severity_idx = cfu_sample_severity_index[s];
            real severity_s = severity_flat[severity_idx];
            real log_cfu_draw = normal_rng(
              cfu_int + cfu_load * severity_s,
              cfu_sample_sigma
            );

            cfu_sum_pid[pid] += log_cfu_draw;
            cfu_count_pid[pid] += 1;
            has_cfu_pid[pid] = 1;
            if (log_cfu_draw > cfu_peak_pid[pid]) {
              cfu_peak_pid[pid] = log_cfu_draw;
            }
          }
        }

        for (i in 1:N_control) {
          int n = control_pid_index[i];
          loose_stools_control_r += loose_total_pid[n];
          peak_loose_stools_control_r += loose_peak_pid[n];
          dysenteric_stools_control_r += dysenteric_stools_pid[n];
          total_stool_weight_control_r += stool_weight_total_pid[n];
          peak_stool_weight_control_r += stool_weight_peak_pid[n];

          if (cfu_count_pid[n] > 0) {
            sum_cfu_participant_means_control += cfu_sum_pid[n] / cfu_count_pid[n];
            participants_with_cfu_control += 1;
          }
          if (has_cfu_pid[n] == 1) {
            sum_cfu_participant_peaks_control += cfu_peak_pid[n];
            participants_with_cfu_peak_control += 1;
          }
        }

        for (i in 1:N_treatment) {
          int n = treatment_pid_index[i];
          loose_stools_treatment_r += loose_total_pid[n];
          peak_loose_stools_treatment_r += loose_peak_pid[n];
          dysenteric_stools_treatment_r += dysenteric_stools_pid[n];
          total_stool_weight_treatment_r += stool_weight_total_pid[n];
          peak_stool_weight_treatment_r += stool_weight_peak_pid[n];

          if (cfu_count_pid[n] > 0) {
            sum_cfu_participant_means_treatment += cfu_sum_pid[n] / cfu_count_pid[n];
            participants_with_cfu_treatment += 1;
          }
          if (has_cfu_pid[n] == 1) {
            sum_cfu_participant_peaks_treatment += cfu_peak_pid[n];
            participants_with_cfu_peak_treatment += 1;
          }
        }

        loose_stools_control_r /= N_control;
        loose_stools_treatment_r /= N_treatment;
        peak_loose_stools_control_r /= N_control;
        peak_loose_stools_treatment_r /= N_treatment;
        dysenteric_stools_control_r /= N_control;
        dysenteric_stools_treatment_r /= N_treatment;
        total_stool_weight_control_r /= N_control;
        total_stool_weight_treatment_r /= N_treatment;
        peak_stool_weight_control_r /= N_control;
        peak_stool_weight_treatment_r /= N_treatment;

        arm_grade_total_control = sum(grade_counts_control);
        arm_grade_total_treatment = sum(grade_counts_treatment);
        if (arm_grade_total_control > 0) {
          grade_probs_control_r = grade_counts_control / arm_grade_total_control;
        }
        if (arm_grade_total_treatment > 0) {
          grade_probs_treatment_r = grade_counts_treatment / arm_grade_total_treatment;
        }

        if (participants_with_cfu_control > 0) {
          mean_log_cfu_control_r = (
            sum_cfu_participant_means_control / participants_with_cfu_control
          );
        }
        if (participants_with_cfu_treatment > 0) {
          mean_log_cfu_treatment_r = (
            sum_cfu_participant_means_treatment / participants_with_cfu_treatment
          );
        }
        if (participants_with_cfu_peak_control > 0) {
          peak_log_cfu_control_r = (
            sum_cfu_participant_peaks_control / participants_with_cfu_peak_control
          );
        }
        if (participants_with_cfu_peak_treatment > 0) {
          peak_log_cfu_treatment_r = (
            sum_cfu_participant_peaks_treatment / participants_with_cfu_peak_treatment
          );
        }

        marg_loose_stools_control_rep[r] = loose_stools_control_r;
        marg_loose_stools_treatment_rep[r] = loose_stools_treatment_r;
        marg_loose_stools_contrast_rep[r] = loose_stools_treatment_r - loose_stools_control_r;
        marg_peak_loose_stools_control_rep[r] = peak_loose_stools_control_r;
        marg_peak_loose_stools_treatment_rep[r] = peak_loose_stools_treatment_r;
        marg_peak_loose_stools_contrast_rep[r] = (
          peak_loose_stools_treatment_r - peak_loose_stools_control_r
        );
        marg_grade_probs_control_rep[r] = grade_probs_control_r;
        marg_grade_probs_treatment_rep[r] = grade_probs_treatment_r;
        marg_grade_probs_contrast_rep[r] = grade_probs_treatment_r - grade_probs_control_r;
        marg_dysenteric_stools_control_rep[r] = dysenteric_stools_control_r;
        marg_dysenteric_stools_treatment_rep[r] = dysenteric_stools_treatment_r;
        marg_dysenteric_stools_contrast_rep[r] = (
          dysenteric_stools_treatment_r - dysenteric_stools_control_r
        );
        marg_total_stool_weight_control_rep[r] = total_stool_weight_control_r;
        marg_total_stool_weight_treatment_rep[r] = total_stool_weight_treatment_r;
        marg_total_stool_weight_contrast_rep[r] = (
          total_stool_weight_treatment_r - total_stool_weight_control_r
        );
        marg_peak_stool_weight_control_rep[r] = peak_stool_weight_control_r;
        marg_peak_stool_weight_treatment_rep[r] = peak_stool_weight_treatment_r;
        marg_peak_stool_weight_contrast_rep[r] = (
          peak_stool_weight_treatment_r - peak_stool_weight_control_r
        );
        marg_mean_log_cfu_control_rep[r] = mean_log_cfu_control_r;
        marg_mean_log_cfu_treatment_rep[r] = mean_log_cfu_treatment_r;
        marg_mean_log_cfu_contrast_rep[r] = (
          mean_log_cfu_treatment_r - mean_log_cfu_control_r
        );
        marg_peak_log_cfu_control_rep[r] = peak_log_cfu_control_r;
        marg_peak_log_cfu_treatment_rep[r] = peak_log_cfu_treatment_r;
        marg_peak_log_cfu_contrast_rep[r] = (
          peak_log_cfu_treatment_r - peak_log_cfu_control_r
        );
      }

      marg_loose_stools_control = mean(marg_loose_stools_control_rep);
      marg_loose_stools_treatment = mean(marg_loose_stools_treatment_rep);
      marg_loose_stools_contrast = mean(marg_loose_stools_contrast_rep);
      marg_peak_loose_stools_control = mean(marg_peak_loose_stools_control_rep);
      marg_peak_loose_stools_treatment = mean(marg_peak_loose_stools_treatment_rep);
      marg_peak_loose_stools_contrast = mean(marg_peak_loose_stools_contrast_rep);
      marg_dysenteric_stools_control = mean(marg_dysenteric_stools_control_rep);
      marg_dysenteric_stools_treatment = mean(marg_dysenteric_stools_treatment_rep);
      marg_dysenteric_stools_contrast = mean(marg_dysenteric_stools_contrast_rep);
      marg_total_stool_weight_control = mean(marg_total_stool_weight_control_rep);
      marg_total_stool_weight_treatment = mean(marg_total_stool_weight_treatment_rep);
      marg_total_stool_weight_contrast = mean(marg_total_stool_weight_contrast_rep);
      marg_peak_stool_weight_control = mean(marg_peak_stool_weight_control_rep);
      marg_peak_stool_weight_treatment = mean(marg_peak_stool_weight_treatment_rep);
      marg_peak_stool_weight_contrast = mean(marg_peak_stool_weight_contrast_rep);
      marg_mean_log_cfu_control = mean(marg_mean_log_cfu_control_rep);
      marg_mean_log_cfu_treatment = mean(marg_mean_log_cfu_treatment_rep);
      marg_mean_log_cfu_contrast = mean(marg_mean_log_cfu_contrast_rep);
      marg_peak_log_cfu_control = mean(marg_peak_log_cfu_control_rep);
      marg_peak_log_cfu_treatment = mean(marg_peak_log_cfu_treatment_rep);
      marg_peak_log_cfu_contrast = mean(marg_peak_log_cfu_contrast_rep);

      for (r in 1:gcomp_reps) {
        marg_grade_probs_control += marg_grade_probs_control_rep[r];
        marg_grade_probs_treatment += marg_grade_probs_treatment_rep[r];
        marg_grade_probs_contrast += marg_grade_probs_contrast_rep[r];
      }
      marg_grade_probs_control /= gcomp_reps;
      marg_grade_probs_treatment /= gcomp_reps;
      marg_grade_probs_contrast /= gcomp_reps;
    }
  }
}
