if (compute_gq == 1) {
  for (i in 1:N) {
    stool_loose_count_rep[i] = neg_binomial_2_log_rng(
      stool_count_intercept + stool_count_loading * severity[i],
      phi_cnt
    );
    if (stool_loose_count[i] > 0) {
      weight_mean_rep[i] = lognormal_rng(
        w_int + w_load * severity[i],
        w_sigma
      );
    }
  }

  for (m in 1:M) {
    grade_rep[m] = ordered_logistic_rng(
      categorical_stool_loading * severity[pid[m]],
      cutpoints
    );
    dysentery_rep[m] = bernoulli_logit_rng(
      dysentery_intercept + dysentery_loading * severity[pid[m]]
    );
  }

  if (S > 0) {
    log10_cfu_g = log_cfu_ss / log(10.0);
  }

  if (compute_likelihood == 1) {
    if (N_onset > 0) {
      for (i in 1:N_onset) {
        int participant_index = onset_pid[i];
        real onset_scale = exp(
          onset_log_scale_intercept + onset_loading * severity[participant_index]
        );
        log_lik_onset[i] = weibull_lpdf(onset_time[i] | onset_shape, onset_scale);
        log_lik[participant_index] += log_lik_onset[i];
      }
    }

    if (N_never_on > 0) {
      for (i in 1:N_never_on) {
        int participant_index = never_on_pid[i];
        real onset_scale = exp(
          onset_log_scale_intercept + onset_loading * severity[participant_index]
        );
        log_lik_never_on[i] = weibull_lccdf(
          never_on_followup_time[i] |
          onset_shape,
          onset_scale
        );
        log_lik[participant_index] += log_lik_never_on[i];
      }
    }

    if (N_offset > 0) {
      for (i in 1:N_offset) {
        int participant_index = offset_pid[i];
        real offset_scale = exp(
          offset_log_scale_intercept + offset_loading * severity[participant_index]
        );
        log_lik_offset[i] = weibull_lpdf(
          illness_duration[i] |
          offset_shape,
          offset_scale
        );
        log_lik[participant_index] += log_lik_offset[i];
      }
    }

    if (S > 0) {
      for (i in 1:S) {
        log_lik_cfu_direct[i] = bernoulli_logit_lpmf(
          direct_growth[i] | alpha_direct + beta_direct * log_cfu_ss[i]
        );
        log_lik[cfu_sample_pid[i]] += log_lik_cfu_direct[i];
        log_lik_cfu_enrich[i] = bernoulli_logit_lpmf(
          enrichment_growth[i] | alpha_enrich + beta_enrich * log_cfu_ss[i]
        );
        log_lik[cfu_sample_pid[i]] += log_lik_cfu_enrich[i];
      }
    }

    if (P_ss > 0) {
      for (i in 1:P_ss) {
        log_lik_ss_counts[i] = poisson_log_lpmf(
          ss_counts[i] | log_cfu_ss[ss_plate_sample[i]] + log_ss_dilution_factor[i]
        );
        log_lik[cfu_sample_pid[ss_plate_sample[i]]] += log_lik_ss_counts[i];
      }
    }

    if (P_mac > 0) {
      for (i in 1:P_mac) {
        log_lik_mac_counts[i] = poisson_log_lpmf(
          mac_counts[i] |
          (log_cfu_ss[mac_plate_sample[i]] - conversion_factor) +
          log_mac_dilution_factor[i]
        );
        log_lik[cfu_sample_pid[mac_plate_sample[i]]] += log_lik_mac_counts[i];
      }
    }

    for (i in 1:N) {
      log_lik_stool_loose_count[i] = neg_binomial_2_log_lpmf(
        stool_loose_count[i] |
        stool_count_intercept + stool_count_loading * severity[i],
        phi_cnt
      );
      log_lik[i] += log_lik_stool_loose_count[i];
    }

    for (m in 1:M) {
      log_lik_grade[m] = ordered_logistic_lpmf(
        grade[m] | categorical_stool_loading * severity[pid[m]], cutpoints
      );
      log_lik[pid[m]] += log_lik_grade[m];
      log_lik_dysentery[m] = bernoulli_logit_lpmf(
        dysentery[m] | dysentery_intercept + dysentery_loading * severity[pid[m]]
      );
      log_lik[pid[m]] += log_lik_dysentery[m];
    }

    for (i in 1:N) {
      if (stool_loose_count[i] > 0) {
        log_lik_weight_mean[i] = lognormal_lpdf(
          stool_total_weight[i] / stool_loose_count[i] |
          w_int + w_load * severity[i],
          w_sigma
        );
        log_lik[i] += log_lik_weight_mean[i];
      }
    }
  }
}
