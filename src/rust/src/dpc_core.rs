#![allow(non_snake_case)]

use rayon::prelude::*;

/// 16-point Gauss-Hermite normal distribution quadrature nodes & weights matching statmod::gauss.quad.prob(16, "normal")
pub const GH_16_NODES: [f64; 16] = [
    -6.63087819839313, -5.47222570594935, -4.49295530252001, -3.60087362417155,
    -2.7602450476307,  -1.95198034571633, -1.16382910055496, -0.386760604500557,
     0.386760604500557,  1.16382910055496,  1.95198034571633,  2.7602450476307,
     3.60087362417155,   4.49295530252001,  5.47222570594935,  6.63087819839313,
];

pub const GH_16_WEIGHTS: [f64; 16] = [
    1.49781472316185e-10, 1.30947321628682e-07, 1.53000321624872e-05, 0.000525984926573908,
    0.00726693760118472,  0.0472847523540142,   0.15833837275095,     0.286568521238013,
    0.286568521238012,    0.15833837275095,     0.0472847523540141,   0.00726693760118473,
    0.000525984926573906, 1.53000321624872e-05, 1.30947321628681e-07, 1.49781472316184e-10,
];

/// Struct representing the complete DPC fit matching limpa's dpcCN output
#[derive(Debug, Clone)]
pub struct DpcFitResult {
    pub beta0: f64,
    pub beta1: f64,
    pub mu: Vec<f64>,
    pub sigma: Vec<f64>,
    pub n_detected: Vec<i32>,
    pub nsamples: i32,
}

pub fn validate_matrix_shape(matrix: &[f64], nrows: usize, ncols: usize) -> Result<(), String> {
    if nrows == 0 || ncols == 0 {
        return Err("Matrix dimensions (nrows, ncols) must be greater than zero.".to_string());
    }
    if matrix.len() != nrows * ncols {
        return Err(format!(
            "Matrix buffer length ({}) does not match expected nrows * ncols ({} x {} = {}).",
            matrix.len(), nrows, ncols, nrows * ncols
        ));
    }
    Ok(())
}

#[inline(always)]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline(always)]
pub fn log_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        -(-x).exp().ln_1p()
    } else {
        x - x.exp().ln_1p()
    }
}

#[inline(always)]
pub fn dlogis(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 - s)
}

/// Helper function to compute 90th percentile of a slice matching R quantile type 7
fn quantile_90(slice: &mut [f64]) -> f64 {
    if slice.is_empty() {
        return 1.0;
    }
    slice.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = slice.len();
    if n == 1 {
        return slice[0];
    }
    let index = 0.9 * (n - 1) as f64;
    let lo = index.floor() as usize;
    let hi = index.ceil() as usize;
    let frac = index - lo as f64;
    slice[lo] * (1.0 - frac) + slice[hi] * frac
}

/// Perform missing value imputation matching limpa's exact imputeByExpTilt (by = "both")
pub fn dpc_impute_matrix(
    matrix: &[f64],
    nrows: usize,
    ncols: usize,
    _beta0: f64,
    beta1: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    validate_matrix_shape(matrix, nrows, ncols)?;

    let safe_beta1 = beta1.max(0.0);

    // 1. Global statistics
    let (global_sum, global_count) = matrix
        .iter()
        .filter(|&&val| val.is_finite())
        .fold((0.0, 0usize), |(s, c), &val| (s + val, c + 1));

    if global_count < 2 {
        let mut imputed = matrix.to_vec();
        imputed.iter_mut().for_each(|v| {
            if !v.is_finite() {
                *v = 0.0;
            }
        });
        let se_mat = vec![1.0; nrows * ncols];
        return Ok((imputed, se_mat));
    }

    let global_mu = global_sum / (global_count as f64);
    let global_sq_diff: f64 = matrix.iter().filter(|&&val| val.is_finite()).map(|&v| (v - global_mu).powi(2)).sum();
    let global_sigma2 = (global_sq_diff / ((global_count - 1) as f64)).max(0.001);
    
    let global_nobs = global_count as f64;
    let global_degfree = (global_count.saturating_sub(1)).max(1) as f64;
    let global_mu_missing = global_mu - safe_beta1 * global_sigma2;
    let global_prediction_variance = (global_nobs + 1.0) / global_nobs * global_sigma2 
        + 2.0 / global_degfree * (safe_beta1 * global_sigma2).powi(2);

    // 2. Row statistics (expTiltByRows)
    let mut row_vars: Vec<f64> = matrix
        .par_chunks(ncols)
        .filter_map(|row| {
            let (sum, sq_sum, count) = row.iter().filter(|&&v| v.is_finite()).fold((0.0, 0.0, 0usize), |(s, sq, c), &v| (s + v, sq + v * v, c + 1));
            if count > 1 {
                let var = (sq_sum - sum * sum / (count as f64)) / ((count - 1) as f64);
                Some(var)
            } else {
                None
            }
        })
        .collect();

    let max_nobs_row = matrix
        .par_chunks(ncols)
        .map(|row| row.iter().filter(|&&v| v.is_finite()).count())
        .max()
        .unwrap_or(0);

    let row_sigma2_obs = if max_nobs_row >= 2 && !row_vars.is_empty() {
        quantile_90(&mut row_vars).max(0.001)
    } else {
        std::f64::NAN
    };

    let df_row = (max_nobs_row.saturating_sub(1)).max(1) as f64;

    let (row_mu_mis, row_predvar): (Vec<f64>, Vec<f64>) = matrix
        .par_chunks(ncols)
        .map(|row| {
            let (sum, count) = row.iter().filter(|&&v| v.is_finite()).fold((0.0, 0usize), |(s, c), &v| (s + v, c + 1));
            let nobs = count as f64;
            if count == 0 || row_sigma2_obs.is_nan() {
                (global_mu_missing, global_prediction_variance)
            } else {
                let mean = sum / nobs;
                let mu_m = mean - safe_beta1 * row_sigma2_obs;
                let pv = (nobs + 1.0) / nobs * row_sigma2_obs + 2.0 / df_row * (safe_beta1 * row_sigma2_obs).powi(2);
                (mu_m, pv.max(1e-4))
            }
        })
        .unzip();

    // 3. Column statistics (expTiltByColumns)
    let col_nobs: Vec<usize> = (0..ncols)
        .into_par_iter()
        .map(|col_idx| {
            (0..nrows).filter(|&r_idx| matrix[r_idx * ncols + col_idx].is_finite()).count()
        })
        .collect();

    let max_nobs_col = col_nobs.iter().copied().max().unwrap_or(0);

    let (col_mu_mis, col_predvar): (Vec<f64>, Vec<f64>) = if max_nobs_col < 2 {
        (vec![global_mu_missing; ncols], vec![global_prediction_variance; ncols])
    } else {
        let col_vars: Vec<f64> = (0..ncols)
            .into_par_iter()
            .zip(col_nobs.par_iter())
            .map(|(col_idx, &count)| {
                if count >= 2 {
                    let (sum, sq_sum) = (0..nrows).fold((0.0, 0.0), |(s, sq), r_idx| {
                        let val = matrix[r_idx * ncols + col_idx];
                        if val.is_finite() {
                            (s + val, sq + val * val)
                        } else {
                            (s, sq)
                        }
                    });
                    let nobs = count as f64;
                    let var = (sq_sum - sum * sum / nobs) / (nobs - 1.0);
                    var
                } else {
                    std::f64::NAN
                }
            })
            .collect();

        let mut col_degfree: Vec<f64> = col_nobs.iter().map(|&c| (c.saturating_sub(1)).max(0) as f64).collect();

        let min_degfree = col_degfree.iter().copied().fold(std::f64::INFINITY, f64::min);
        let mut col_sigma2_obs: Vec<f64> = col_vars.iter().map(|&v| {
            if v.is_finite() {
                v.max(0.1)
            } else {
                v
            }
        }).collect();

        if min_degfree < 5.0 {
            let mut valid_col_vars: Vec<f64> = col_sigma2_obs.iter().copied().filter(|v| v.is_finite()).collect();
            let q75 = if !valid_col_vars.is_empty() {
                valid_col_vars.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let n = valid_col_vars.len();
                if n == 1 {
                    valid_col_vars[0]
                } else {
                    let index = 0.75 * (n - 1) as f64;
                    let lo = index.floor() as usize;
                    let hi = index.ceil() as usize;
                    let frac = index - lo as f64;
                    valid_col_vars[lo] * (1.0 - frac) + valid_col_vars[hi] * frac
                }
            } else {
                global_sigma2.max(0.1)
            };

            let max_df = col_degfree.iter().copied().fold(0.0, f64::max);

            col_sigma2_obs = col_sigma2_obs.into_iter().enumerate().map(|(j, var)| {
                if col_degfree[j] < 5.0 || col_nobs[j] < 2 {
                    q75
                } else {
                    var
                }
            }).collect();

            col_degfree = col_degfree.into_iter().map(|df| {
                if df < 5.0 {
                    max_df
                } else {
                    df
                }
            }).collect();
        }

        (0..ncols)
            .into_par_iter()
            .map(|col_idx| {
                let count = col_nobs[col_idx];
                if count < 2 || col_sigma2_obs[col_idx].is_nan() {
                    (global_mu_missing, global_prediction_variance)
                } else {
                    let sum = (0..nrows).fold(0.0, |s, r_idx| {
                        let val = matrix[r_idx * ncols + col_idx];
                        if val.is_finite() { s + val } else { s }
                    });
                    let nobs = count as f64;
                    let mean = sum / nobs;
                    let var = col_sigma2_obs[col_idx];
                    let df = col_degfree[col_idx];
                    let mu_m = mean - safe_beta1 * var;
                    let pv = (nobs + 1.0) / nobs * var + 2.0 / df * (safe_beta1 * var).powi(2);
                    (mu_m, pv.max(1e-4))
                }
            })
            .unzip()
    };

    // 4. Combine Row and Column tilt by inverse variance (by = "both")
    let mut imputed = vec![0.0; nrows * ncols];
    let mut se_mat = vec![0.0; nrows * ncols];

    imputed
        .par_chunks_mut(ncols)
        .zip(se_mat.par_chunks_mut(ncols))
        .zip(matrix.par_chunks(ncols))
        .enumerate()
        .for_each(|(r_idx, ((imp_row, se_row), orig_row))| {
            let r_mumis = row_mu_mis[r_idx];
            let r_pv = row_predvar[r_idx];

            orig_row
                .iter()
                .enumerate()
                .zip(imp_row.iter_mut())
                .zip(se_row.iter_mut())
                .for_each(|(((c_idx, &val), imp), se)| {
                    if val.is_finite() {
                        *imp = val;
                        *se = 0.01;
                    } else {
                        let c_mumis = col_mu_mis[c_idx];
                        let c_pv = col_predvar[c_idx];

                        let w_r = 1.0 / r_pv;
                        let w_c = 1.0 / c_pv;

                        *imp = (r_mumis * w_r + c_mumis * w_c) / (w_r + w_c);
                        *se = (1.0 / (w_r + w_c)).sqrt().max(0.01);
                    }
                });
        });

    Ok((imputed, se_mat))
}

/// Initialize DPC Intercept beta0 matching limpa::estimateDPCIntercept using step-clamped IRLS
pub fn estimate_dpc_intercept(matrix: &[f64], nrows: usize, ncols: usize, beta1: f64) -> f64 {
    let (imputed, _) = dpc_impute_matrix(matrix, nrows, ncols, 0.0, beta1).unwrap();

    let (obs_sum, obs_count) = matrix
        .iter()
        .filter(|&&v| v.is_finite())
        .fold((0.0, 0usize), |(s, c), &v| (s + v, c + 1));

    let mean_obs = if obs_count > 0 { obs_sum / (obs_count as f64) } else { 0.0 };
    let initial_b0 = -beta1 * mean_obs;

    let total_len = imputed.len();
    if total_len > 10000 {
        let min_y = imputed.iter().copied().fold(std::f64::INFINITY, f64::min);
        let max_y = imputed.iter().copied().fold(std::f64::NEG_INFINITY, f64::max);
        let diff_y = max_y - min_y;
        let nb = 300.0;
        let dx = diff_y / nb;
        let break_min = min_y - dx / 1000.0;
        let break_max = max_y + dx / 1000.0;
        let step = (break_max - break_min) / nb;

        let mut bin_n = vec![0.0; 300];
        let mut bin_sum_y = vec![0.0; 300];
        let mut bin_n_obs = vec![0.0; 300];

        imputed.iter().zip(matrix.iter()).for_each(|(&y_imp, &y_orig)| {
            let bin_idx = (((y_imp - break_min) / step).ceil() as usize).saturating_sub(1).min(299);
            bin_n[bin_idx] += 1.0;
            bin_sum_y[bin_idx] += y_imp;
            if y_orig.is_finite() {
                bin_n_obs[bin_idx] += 1.0;
            }
        });

        let valid_indices: Vec<usize> = (0..300).filter(|&b| bin_n[b] > 0.0).collect();
        let mean_y: Vec<f64> = valid_indices.iter().map(|&b| bin_sum_y[b] / bin_n[b]).collect();
        let prop_obs: Vec<f64> = valid_indices.iter().map(|&b| bin_n_obs[b] / bin_n[b]).collect();
        let w_weights: Vec<f64> = valid_indices.iter().map(|&b| bin_n[b]).collect();
        (0..30).fold(initial_b0, |b0, _| {
            let (num_diff, weight_sum) = mean_y
                .iter()
                .zip(prop_obs.iter())
                .zip(w_weights.iter())
                .fold((0.0, 0.0), |(nd, ws), ((&my, &po), &w_bin)| {
                    let eta = b0 + beta1 * my;
                    let p = sigmoid(eta);
                    let w = w_bin * p * (1.0 - p);
                    (nd + w_bin * (po - p), ws + w.max(1e-12))
                });

            if weight_sum.abs() < 1e-12 {
                b0
            } else {
                let raw_delta = num_diff / weight_sum;
                let clamped_delta = raw_delta.clamp(-2.0, 2.0);
                if clamped_delta.abs() < 1e-8 {
                    b0
                } else {
                    b0 + clamped_delta
                }
            }
        })
    } else {
        (0..30).fold(initial_b0, |b0, _| {
            let (num_diff, weight_sum) = imputed
                .iter()
                .zip(matrix.iter())
                .fold((0.0, 0.0), |(nd, ws), (&y_imp, &y_orig)| {
                    let is_obs = if y_orig.is_finite() { 1.0 } else { 0.0 };
                    let eta = b0 + beta1 * y_imp;
                    let p = sigmoid(eta);
                    let w = (p * (1.0 - p)).max(1e-12);
                    (nd + (is_obs - p), ws + w)
                });

            if weight_sum.abs() < 1e-12 {
                b0
            } else {
                let raw_delta = num_diff / weight_sum;
                let clamped_delta = raw_delta.clamp(-2.0, 2.0);
                if clamped_delta.abs() < 1e-8 {
                    b0
                } else {
                    b0 + clamped_delta
                }
            }
        })
    }
}

/// 2D BFGS Optimizer for per-peptide posterior (mu, logsigma) matching R optim vmmin
fn optimize_peptide_posterior(
    row: &[f64],
    beta0: f64,
    beta1: f64,
    mu_init: f64,
    sigma_init: f64,
    mu_mean: f64,
    mu_sd: f64,
    logsigma_mean: f64,
    logsigma_sd: f64,
) -> (f64, f64) {
    let nobs = row.iter().filter(|&&v| v.is_finite()).count() as f64;
    let nmis = (row.len() as f64) - nobs;

    let eval_obj_grad = |par: [f64; 2]| -> (f64, [f64; 2]) {
        let mu = par[0];
        let logsigma = par[1];
        let sigma = logsigma.exp().max(1e-4);

        let inv_mu_sd2 = 1.0 / (mu_sd * mu_sd);
        let inv_ls_sd2 = 1.0 / (logsigma_sd * logsigma_sd);
        let inv_sigma2 = 1.0 / (sigma * sigma);

        let mu_diff = mu - mu_mean;
        let ls_diff = logsigma - logsigma_mean;
        let mut q = mu_diff * mu_diff * inv_mu_sd2 + ls_diff * ls_diff * inv_ls_sd2;
        let mut dq_mu = 2.0 * mu_diff * inv_mu_sd2;
        let mut dq_logsigma = 2.0 * ls_diff * inv_ls_sd2;

        if nobs > 0.0 {
            let (sum_sq_diff, sum_diff) = row.iter().filter(|&&v| v.is_finite()).fold((0.0, 0.0), |(sq, sd), &yo| {
                let d = yo - mu;
                (sq + d * d, sd + d)
            });
            q += 2.0 * (nobs - 1.0) * logsigma + sum_sq_diff * inv_sigma2;
            dq_mu -= 2.0 * sum_diff * inv_sigma2;
            dq_logsigma += 2.0 * (nobs - 1.0) - 2.0 * sum_sq_diff * inv_sigma2;
        }

        if nmis > 0.0 {
            let (g_raw, sum_dlogis, sum_node_dlogis) = GH_16_NODES
                .iter()
                .zip(GH_16_WEIGHTS.iter())
                .fold((0.0, 0.0, 0.0), |(g, sd, snd), (&node, &w)| {
                    let eta = beta0 + beta1 * (mu + sigma * node);
                    let p_mis = sigmoid(-eta);
                    let dl = dlogis(eta);
                    (g + w * p_mis, sd + w * dl, snd + w * node * dl)
                });

            let g = g_raw.max(1e-300);
            q -= 2.0 * nmis * g.ln();
            dq_mu += 2.0 * nmis * beta1 * sum_dlogis / g;
            dq_logsigma += 2.0 * nmis * sigma * beta1 * sum_node_dlogis / g;
        }

        (q, [dq_mu, dq_logsigma])
    };

    let initial_state = (
        [mu_init, sigma_init.max(1e-4).ln()],
        [[1.0, 0.0], [0.0, 1.0]],
        eval_obj_grad([mu_init, sigma_init.max(1e-4).ln()]),
    );

    let (final_par, _, _) = (0..50).fold(initial_state, |(par, inv_h, (obj, grad)), iter| {
        let norm_g = (grad[0] * grad[0] + grad[1] * grad[1]).sqrt();
        if norm_g < 1e-5 {
            return (par, inv_h, (obj, grad));
        }

        let dir = [
            -(inv_h[0][0] * grad[0] + inv_h[0][1] * grad[1]),
            -(inv_h[1][0] * grad[0] + inv_h[1][1] * grad[1]),
        ];

        let gtd = grad[0] * dir[0] + grad[1] * dir[1];
        let ls_res = (0..20).scan(1.0, |step, _| {
            let current_step = *step;
            *step *= 0.5;
            let test_par = [par[0] + current_step * dir[0], par[1] + current_step * dir[1]];
            let (test_obj, test_grad) = eval_obj_grad(test_par);
            Some((current_step, test_par, test_obj, test_grad))
        }).find(|&(step, _, test_obj, _)| {
            let target = obj + 1e-4 * step * gtd;
            test_obj <= target && test_obj.is_finite()
        }).or_else(|| {
            (0..20).scan(1.0, |step, _| {
                let current_step = *step;
                *step *= 0.5;
                let test_par = [par[0] + current_step * dir[0], par[1] + current_step * dir[1]];
                let (test_obj, test_grad) = eval_obj_grad(test_par);
                Some((current_step, test_par, test_obj, test_grad))
            }).find(|&(_, _, test_obj, _)| test_obj < obj && test_obj.is_finite())
        });

        if let Some((used_step, new_par, new_obj, new_grad)) = ls_res {
            let dx = [new_par[0] - par[0], new_par[1] - par[1]];
            let dg = [new_grad[0] - grad[0], new_grad[1] - grad[1]];
            let d1 = dx[0] * dg[0] + dx[1] * dg[1];

            if d1 > 1e-12 {
                let mut next_inv_h = inv_h;
                if iter == 0 {
                    let dg_sq = dg[0] * dg[0] + dg[1] * dg[1];
                    let gamma = ((d1 / used_step.max(1e-6)) / dg_sq.max(1e-12)).clamp(1e-4, 10.0);
                    next_inv_h = [[gamma, 0.0], [0.0, gamma]];
                }

                let hdg = [
                    next_inv_h[0][0] * dg[0] + next_inv_h[0][1] * dg[1],
                    next_inv_h[1][0] * dg[0] + next_inv_h[1][1] * dg[1],
                ];
                let d2 = dg[0] * hdg[0] + dg[1] * hdg[1];

                let coeff = (1.0 + d2 / d1) / d1;
                (0..2).flat_map(|r| (0..2).map(move |c| (r, c))).for_each(|(r, c)| {
                    next_inv_h[r][c] += coeff * dx[r] * dx[c] - (dx[r] * hdg[c] + hdg[r] * dx[c]) / d1;
                });
                (new_par, next_inv_h, (new_obj, new_grad))
            } else {
                (new_par, inv_h, (new_obj, new_grad))
            }
        } else {
            (par, inv_h, (obj, grad))
        }
    });

    (final_par[0], final_par[1].exp())
}

/// 2D BFGS Optimizer for global DPC parameters (beta0, beta1) matching R limpa::dpcCN minusLogLik & dMinusLogLik
fn optimize_global_dpc(
    matrix: &[f64],
    _nrows: usize,
    ncols: usize,
    mu: &[f64],
    sigma: &[f64],
    beta0_init: f64,
    beta1_init: f64,
) -> (f64, f64) {
    let eval_obj_grad = |par: [f64; 2]| -> (f64, [f64; 2]) {
        let beta0 = par[0];
        let par1 = par[1];
        let beta1 = (par1 / 10.0).exp();

        let (total_q, total_dq_b0, total_dq_b1) = matrix
            .par_chunks(ncols)
            .zip(mu.par_iter())
            .zip(sigma.par_iter())
            .map(|((row, &mui), &sigmai)| {
                let obs_count = row.iter().filter(|&&v| v.is_finite()).count();
                let nmis = (row.len() - obs_count) as f64;

                let (row_q_obs, row_dq_b0_obs, row_dq_b1_obs) = row.iter().filter(|&&v| v.is_finite()).fold((0.0, 0.0, 0.0), |(q, b0, b1), &yo| {
                    let eta = beta0 + beta1 * yo;
                    let p_log = log_sigmoid(eta);
                    let s_neg = sigmoid(-eta);
                    (q + p_log, b0 + s_neg, b1 + yo * s_neg)
                });

                if nmis > 0.0 {
                    let (prob_mis_raw, dprob_mis_b0, dprob_mis_b1) = GH_16_NODES
                        .iter()
                        .zip(GH_16_WEIGHTS.iter())
                        .fold((0.0, 0.0, 0.0), |(pm, db0, db1), (&node, &w)| {
                            let z = mui + sigmai * node;
                            let eta = beta0 + beta1 * z;
                            let p_mis = sigmoid(-eta);
                            let dl = dlogis(eta);
                            (pm + w * p_mis, db0 - w * dl, db1 - w * z * dl)
                        });

                    let prob_mis = prob_mis_raw.max(1e-300);
                    (
                        row_q_obs + nmis * prob_mis.ln(),
                        row_dq_b0_obs + nmis * dprob_mis_b0 / prob_mis,
                        row_dq_b1_obs + nmis * dprob_mis_b1 / prob_mis,
                    )
                } else {
                    (row_q_obs, row_dq_b0_obs, row_dq_b1_obs)
                }
            })
            .fold(|| (0.0, 0.0, 0.0), |(q, b0, b1), (rq, rb0, rb1)| (q + rq, b0 + rb0, b1 + rb1))
            .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

        let obj = -2.0 * total_q;
        let dq_b0 = -2.0 * total_dq_b0;
        let dq_par1 = -2.0 * total_dq_b1 * (beta1 / 10.0);

        (obj, [dq_b0, dq_par1])
    };

    let init_par = [beta0_init, (beta1_init.max(0.01)).ln() * 10.0];
    let init_obj_grad = eval_obj_grad(init_par);
    let init_inv_h = [[1.0, 0.0], [0.0, 1.0]];

    let (final_par, _, (_final_obj, _final_grad)) = (0..500).fold((init_par, init_inv_h, init_obj_grad), |(par, inv_h, (obj, grad)), iter| {
        let g_norm = (grad[0].powi(2) + grad[1].powi(2)).sqrt();
        if g_norm < 1e-4 {
            return (par, inv_h, (obj, grad));
        }

        let dir = [
            -(inv_h[0][0] * grad[0] + inv_h[0][1] * grad[1]),
            -(inv_h[1][0] * grad[0] + inv_h[1][1] * grad[1]),
        ];

        let gtd = grad[0] * dir[0] + grad[1] * dir[1];
        
        let (used_step, new_par, new_obj, new_grad) = {
            let (obj1, grad1) = eval_obj_grad([par[0] + dir[0], par[1] + dir[1]]);
            if obj1 < obj && obj1.is_finite() {
                (1.0, [par[0] + dir[0], par[1] + dir[1]], obj1, grad1)
            } else {
                let denom = 2.0 * (obj1 - obj - gtd);
                let s_opt = if denom.abs() > 1e-12 {
                    (-gtd / denom).clamp(1e-7, 5.0)
                } else {
                    0.001
                };
                let (opt_obj, opt_grad) = eval_obj_grad([par[0] + s_opt * dir[0], par[1] + s_opt * dir[1]]);
                if opt_obj < obj && opt_obj.is_finite() {
                    (s_opt, [par[0] + s_opt * dir[0], par[1] + s_opt * dir[1]], opt_obj, opt_grad)
                } else {
                    let ls_res = (0..30).scan(1.0, |step, _| {
                        let current_step = *step;
                        *step *= 0.5;
                        let test_par = [par[0] + current_step * dir[0], par[1] + current_step * dir[1]];
                        let (test_obj, test_grad) = eval_obj_grad(test_par);
                        Some((current_step, test_par, test_obj, test_grad))
                    }).find(|&(_, _, test_obj, _)| test_obj < obj && test_obj.is_finite());
                    
                    match ls_res {
                        Some((s, p, o, g)) => (s, p, o, g),
                        None => (0.0, par, obj, grad),
                    }
                }
            }
        };

        if used_step > 0.0 {
            let dx = [new_par[0] - par[0], new_par[1] - par[1]];
            let dg = [new_grad[0] - grad[0], new_grad[1] - grad[1]];
            let d1 = dx[0] * dg[0] + dx[1] * dg[1];

            if d1 > 1e-12 {
                let mut next_inv_h = inv_h;
                if iter == 0 {
                    let dg_sq = dg[0] * dg[0] + dg[1] * dg[1];
                    let gamma = ((d1 / used_step.max(1e-6)) / dg_sq.max(1e-12)).clamp(1e-4, 10.0);
                    next_inv_h = [[gamma, 0.0], [0.0, gamma]];
                }

                let hdg = [
                    next_inv_h[0][0] * dg[0] + next_inv_h[0][1] * dg[1],
                    next_inv_h[1][0] * dg[0] + next_inv_h[1][1] * dg[1],
                ];
                let d2 = dg[0] * hdg[0] + dg[1] * hdg[1];

                let coeff = (1.0 + d2 / d1) / d1;
                (0..2).flat_map(|r| (0..2).map(move |c| (r, c))).for_each(|(r, c)| {
                    next_inv_h[r][c] += coeff * dx[r] * dx[c] - (dx[r] * hdg[c] + hdg[r] * dx[c]) / d1;
                });
                (new_par, next_inv_h, (new_obj, new_grad))
            } else {
                (new_par, inv_h, (new_obj, new_grad))
            }
        } else {
            (par, inv_h, (obj, grad))
        }
    });
    (final_par[0], (final_par[1] / 10.0).exp())
}

/// Main entry point: fit DPC parameters matching limpa's exact dpcCN Empirical Bayes EM algorithm
pub fn fit_dpc_parameters(
    matrix: &[f64],
    nrows: usize,
    ncols: usize,
    _initial_beta0: f64,
    _initial_beta1: f64,
) -> Result<DpcFitResult, String> {
    validate_matrix_shape(matrix, nrows, ncols)?;

    let init_beta1 = 0.7;
    let init_beta0 = estimate_dpc_intercept(matrix, nrows, ncols, init_beta1);

    let (imputed, _) = dpc_impute_matrix(matrix, nrows, ncols, init_beta0, init_beta1)?;

    let mut mu_vec = vec![0.0; nrows];
    let mut sigma_vec = vec![1.0; nrows];
    let mut ndetect_vec = vec![0i32; nrows];

    imputed
        .par_chunks(ncols)
        .zip(matrix.par_chunks(ncols))
        .zip(mu_vec.par_iter_mut())
        .zip(sigma_vec.par_iter_mut())
        .zip(ndetect_vec.par_iter_mut())
        .for_each(|((((imp_row, orig_row), mu_out), sigma_out), ndetect_out)| {
            let obs_count = orig_row.iter().filter(|&&v| v.is_finite()).count();
            *ndetect_out = obs_count as i32;

            let mean = imp_row.iter().sum::<f64>() / (ncols as f64);
            let var = imp_row.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / ((ncols - 1) as f64).max(1.0);

            *mu_out = mean;
            *sigma_out = var.max(1e-4).sqrt();
        });

    let mu_mean = mu_vec.iter().sum::<f64>() / (nrows as f64);
    let mu_sd = (mu_vec.iter().map(|&v| (v - mu_mean).powi(2)).sum::<f64>() / ((nrows - 1) as f64).max(1.0)).sqrt().max(1e-4);

    let logsigma_vec: Vec<f64> = sigma_vec.iter().map(|&s| (s + 0.001).ln()).collect();
    let logsigma_mean = logsigma_vec.iter().sum::<f64>() / (nrows as f64);
    let logsigma_sd = (logsigma_vec.iter().map(|&v| (v - logsigma_mean).powi(2)).sum::<f64>() / ((nrows - 1) as f64).max(1.0)).sqrt().max(1e-4);

    let (final_b0, final_b1, final_mu, final_sigma) = (0..2).fold(
        (init_beta0, init_beta1, mu_vec, sigma_vec),
        |(current_b0, current_b1, mut mu_in, mut sigma_in), _| {
            // Step A: Parallel update of per-peptide posterior (mu, sigma) BEFORE global optimization
            matrix
                .par_chunks(ncols)
                .zip(mu_in.par_iter_mut())
                .zip(sigma_in.par_iter_mut())
                .for_each(|((row, mu_out), sigma_out)| {
                    let (new_mu, new_sigma) = optimize_peptide_posterior(
                        row,
                        current_b0,
                        current_b1,
                        *mu_out,
                        *sigma_out,
                        mu_mean,
                        mu_sd,
                        logsigma_mean,
                        logsigma_sd,
                    );
                    *mu_out = new_mu;
                    *sigma_out = new_sigma;
                });

            // Step B: Update global DPC parameters (beta0, beta1)
            let (nb0, nb1) = optimize_global_dpc(
                matrix,
                nrows,
                ncols,
                &mu_in,
                &sigma_in,
                current_b0,
                current_b1,
            );

            (nb0, nb1, mu_in, sigma_in)
        },
    );

    Ok(DpcFitResult {
        beta0: final_b0,
        beta1: final_b1,
        mu: final_mu,
        sigma: final_sigma,
        n_detected: ndetect_vec,
        nsamples: ncols as i32,
    })
}

#[inline(always)]
fn cholesky_decompose_direct(a: &[f64], n: usize, l: &mut [f64]) -> bool {
    if n == 0 || a.len() != n * n || l.len() != n * n {
        return false;
    }
    l.fill(0.0);
    let mut success = true;
    (0..n).for_each(|i| {
        if !success { return; }
        (0..=i).for_each(|j| {
            if !success { return; }
            let sum: f64 = (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum();
            if i == j {
                let val = a[i * n + i] - sum;
                if val <= 0.0 {
                    success = false;
                } else {
                    l[i * n + j] = val.sqrt();
                }
            } else {
                let ljj = l[j * n + j];
                if ljj.abs() < 1e-15 {
                    success = false;
                } else {
                    l[i * n + j] = (a[i * n + j] - sum) / ljj;
                }
            }
        });
    });
    success
}

#[inline(always)]
fn cholesky_solve_direct(l: &[f64], b: &[f64], n: usize, x: &mut [f64], y: &mut [f64]) {
    if n == 0 || l.len() != n * n || b.len() != n || x.len() != n || y.len() != n {
        return;
    }
    (0..n).for_each(|i| {
        let sum: f64 = (0..i).map(|k| l[i * n + k] * y[k]).sum();
        let lii = l[i * n + i];
        y[i] = if lii.abs() < 1e-15 { 0.0 } else { (b[i] - sum) / lii };
    });
    (0..n).rev().for_each(|i| {
        let sum: f64 = ((i + 1)..n).map(|k| l[k * n + i] * x[k]).sum();
        let lii = l[i * n + i];
        x[i] = if lii.abs() < 1e-15 { 0.0 } else { (y[i] - sum) / lii };
    });
}

#[inline(always)]
fn cholesky_invert_direct(l: &[f64], n: usize, inv: &mut [f64], e: &mut [f64], col: &mut [f64], y_temp: &mut [f64]) {
    if n == 0 || l.len() != n * n || inv.len() != n * n || e.len() != n || col.len() != n || y_temp.len() != n {
        return;
    }
    inv.fill(0.0);
    (0..n).for_each(|j| {
        e.fill(0.0);
        e[j] = 1.0;
        cholesky_solve_direct(l, e, n, col, y_temp);
        (0..n).for_each(|i| {
            inv[i * n + j] = col[i];
        });
    });
}

#[inline(always)]
fn compute_mu_direct(beta: &[f64], nsamples: usize, npeptides: usize, mu: &mut [f64]) {
    let expected_len = nsamples + if npeptides > 1 { npeptides - 1 } else { 0 };
    if beta.len() < expected_len || nsamples == 0 || npeptides == 0 || mu.len() < npeptides * nsamples {
        return;
    }
    if npeptides == 1 {
        (0..nsamples).for_each(|s| {
            mu[s] = beta[s];
        });
    } else {
        let b_last = -(0..(npeptides - 1)).map(|p| beta[nsamples + p]).sum::<f64>();
        (0..npeptides).for_each(|p| {
            let bp = if p < npeptides - 1 {
                beta[nsamples + p]
            } else {
                b_last
            };
            (0..nsamples).for_each(|s| {
                mu[p * nsamples + s] = beta[s] + bp;
            });
        });
    }
}

fn peptides_to_protein_obj_grad_hess_direct(
    beta: &[f64],
    y: &[f64],
    nsamples: usize,
    npeptides: usize,
    sigma: f64,
    beta0: f64,
    beta1: f64,
    prior_mean: f64,
    prior_sd: f64,
    prior_logFC: f64,
    compute_hess: bool,
    mu: &mut [f64],
    grad: &mut [f64],
    hess: &mut [f64],
    d: &mut [f64],
    h: &mut [f64],
) -> f64 {
    let safe_sigma = sigma.max(1e-4);
    let safe_prior_sd = prior_sd.max(1e-4);
    let safe_prior_logFC = prior_logFC.max(1e-4);
    let inv_sigma2 = 1.0 / (safe_sigma * safe_sigma);
    let inv_prior_sd2 = 1.0 / (safe_prior_sd * safe_prior_sd);
    let inv_prior_logFC2 = 1.0 / (safe_prior_logFC * safe_prior_logFC);
    let beta1_sq = beta1 * beta1;
    
    compute_mu_direct(beta, nsamples, npeptides, mu);
    
    let mut q = 0.0;
    let nbeta = nsamples + if npeptides > 1 { npeptides - 1 } else { 0 };
    grad[0..nbeta].fill(0.0);
    if compute_hess {
        hess[0..nbeta * nbeta].fill(0.0);
    }
    
    (0..npeptides).for_each(|p| {
        (0..nsamples).for_each(|s| {
            let idx = p * nsamples + s;
            let val = y[idx];
            let mu_val = mu[idx];
            
            if val.is_finite() {
                let diff = val - mu_val;
                q += diff * diff * inv_sigma2;
                d[idx] = -2.0 * diff * inv_sigma2;
                h[idx] = 2.0 * inv_sigma2;
            } else {
                let (g, g_prime, g_second) = (0..16).fold((0.0, 0.0, 0.0), |(acc_g, acc_gp, acc_g2), k| {
                    let zk = GH_16_NODES[k];
                    let wk = GH_16_WEIGHTS[k];
                    let eta = beta0 + beta1 * (mu_val + safe_sigma * zk);
                    let s = sigmoid(eta);
                    let p_mis = 1.0 - s;
                    let dl = s * p_mis;
                    let d_tanh = 2.0 * s - 1.0;
                    (
                        acc_g + wk * p_mis,
                        acc_gp - beta1 * wk * dl,
                        acc_g2 + beta1_sq * wk * dl * d_tanh,
                    )
                });
                
                let g_clamped = g.max(1e-300);
                q -= 2.0 * g_clamped.ln();
                d[idx] = -2.0 * g_prime / g_clamped;
                h[idx] = 2.0 * (g_prime * g_prime - g_clamped * g_second) / (g_clamped * g_clamped);
            }
        });
    });
    
    (0..nsamples).for_each(|s| {
        grad[s] = (0..npeptides).map(|p| d[p * nsamples + s]).sum();
    });
    
    if npeptides > 1 {
        (0..(npeptides - 1)).for_each(|j| {
            grad[nsamples + j] = (0..nsamples).map(|s| d[j * nsamples + s] - d[(npeptides - 1) * nsamples + s]).sum();
        });
    }
    
    let theta_sum: f64 = beta[0..nsamples].iter().sum();
    let theta_mean = theta_sum / (nsamples as f64);
    
    let theta_diff = theta_mean - prior_mean;
    q += theta_diff * theta_diff * inv_prior_sd2;
    (0..nsamples).for_each(|s| {
        let d = beta[s] - theta_mean;
        q += d * d * inv_prior_logFC2;
    });
    
    let nsamples_f = nsamples as f64;
    let prior_grad_mean = 2.0 * theta_diff / (nsamples_f * safe_prior_sd * safe_prior_sd);
    (0..nsamples).for_each(|s| {
        let dq_prior = prior_grad_mean + 2.0 * (beta[s] - theta_mean) * inv_prior_logFC2;
        grad[s] += dq_prior;
    });
    
    if compute_hess {
        let inv_n2_psd2 = 2.0 / (nsamples_f * nsamples_f * safe_prior_sd * safe_prior_sd);
        let prior_term_diag = inv_n2_psd2
            + 2.0 * (1.0 - 1.0 / nsamples_f) * inv_prior_logFC2;
        let prior_term_off = inv_n2_psd2
            - 2.0 / (nsamples_f * safe_prior_logFC * safe_prior_logFC);
            
        (0..nsamples).for_each(|a| {
            (0..nsamples).for_each(|b| {
                let h_sum = if a == b {
                    (0..npeptides).map(|p| h[p * nsamples + a]).sum::<f64>() + prior_term_diag
                } else {
                    prior_term_off
                };
                hess[a * nbeta + b] = h_sum;
            });
        });
        
        if npeptides > 1 {
            let last_p = npeptides - 1;
            
            (0..nsamples).for_each(|s| {
                (0..(npeptides - 1)).for_each(|j| {
                    let val = h[j * nsamples + s] - h[last_p * nsamples + s];
                    hess[s * nbeta + (nsamples + j)] = val;
                    hess[(nsamples + j) * nbeta + s] = val;
                });
            });
            
            let sum_h_last: f64 = (0..nsamples).map(|s| h[last_p * nsamples + s]).sum();
            
            (0..(npeptides - 1)).for_each(|i| {
                (0..(npeptides - 1)).for_each(|j| {
                    let h_val = if i == j {
                        (0..nsamples).map(|s| h[i * nsamples + s]).sum::<f64>() + sum_h_last
                    } else {
                        sum_h_last
                    };
                    hess[(nsamples + i) * nbeta + (nsamples + j)] = h_val;
                });
            });
        }
    }
    
    q
}

fn optimize_protein_group(
    y: &[f64],
    nsamples: usize,
    npeptides: usize,
    sigma: f64,
    beta0: f64,
    beta1: f64,
    prior_mean: f64,
    prior_sd: f64,
    prior_logFC: f64,
    newton_polish: bool,
    beta: &mut [f64],
    next_beta: &mut [f64],
    mu: &mut [f64],
    grad: &mut [f64],
    hess: &mut [f64],
    d: &mut [f64],
    h: &mut [f64],
    l: &mut [f64],
    y_temp: &mut [f64],
    x_temp: &mut [f64],
    inv: &mut [f64],
    e_temp: &mut [f64],
    col_temp: &mut [f64],
    expr_out: &mut [f64],
    se_out: &mut [f64],
    compute_se: bool,
) {
    let nbeta = nsamples + if npeptides > 1 { npeptides - 1 } else { 0 };
    
    for _iter in 0..15 {
        let obj = peptides_to_protein_obj_grad_hess_direct(
            beta,
            y,
            nsamples,
            npeptides,
            sigma,
            beta0,
            beta1,
            prior_mean,
            prior_sd,
            prior_logFC,
            true,
            mu,
            grad,
            hess,
            d,
            h,
        );
        
        let grad_norm = grad[0..nbeta].iter().map(|&x| x.powi(2)).sum::<f64>().sqrt();
        if grad_norm < 1e-6 {
            break;
        }
        
        let mut decomp_ok = cholesky_decompose_direct(hess, nbeta, l);
        if !decomp_ok {
            let max_diag = (0..nbeta).map(|i| hess[i * nbeta + i]).fold(0.0, f64::max);
            let eps = max_diag * 1e-8;
            (0..nbeta).for_each(|i| {
                hess[i * nbeta + i] += eps;
            });
            decomp_ok = cholesky_decompose_direct(hess, nbeta, l);
        }
        
        if decomp_ok {
            cholesky_solve_direct(l, grad, nbeta, x_temp, y_temp);
            let mut alpha = 1.0;
            let mut line_search_success = false;
            for _ in 0..10 {
                (0..nbeta).for_each(|i| {
                    next_beta[i] = beta[i] - alpha * x_temp[i];
                });
                let test_obj = peptides_to_protein_obj_grad_hess_direct(
                    next_beta,
                    y,
                    nsamples,
                    npeptides,
                    sigma,
                    beta0,
                    beta1,
                    prior_mean,
                    prior_sd,
                    prior_logFC,
                    false,
                    mu,
                    grad,
                    hess,
                    d,
                    h,
                );
                
                if test_obj < obj && test_obj.is_finite() {
                    beta[0..nbeta].copy_from_slice(&next_beta[0..nbeta]);
                    line_search_success = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !line_search_success {
                break;
            }
        } else {
            break;
        }
    }
    
    let _ = peptides_to_protein_obj_grad_hess_direct(
        beta,
        y,
        nsamples,
        npeptides,
        sigma,
        beta0,
        beta1,
        prior_mean,
        prior_sd,
        prior_logFC,
        true,
        mu,
        grad,
        hess,
        d,
        h,
    );
    
    if compute_se || newton_polish {
        let mut decomp_ok = cholesky_decompose_direct(hess, nbeta, l);
        if !decomp_ok {
            let max_diag = (0..nbeta).map(|i| hess[i * nbeta + i]).fold(0.0, f64::max);
            let eps = max_diag * 1e-8;
            (0..nbeta).for_each(|i| {
                hess[i * nbeta + i] += eps;
            });
            decomp_ok = cholesky_decompose_direct(hess, nbeta, l);
        }
        
        if decomp_ok {
            if newton_polish {
                cholesky_solve_direct(l, grad, nbeta, x_temp, y_temp);
                (0..nbeta).for_each(|i| {
                    beta[i] -= x_temp[i];
                });
            }
            
            if compute_se {
                cholesky_invert_direct(l, nbeta, inv, e_temp, col_temp, y_temp);
                (0..nsamples).for_each(|s| {
                    se_out[s] = (2.0 * inv[s * nbeta + s]).max(0.0).sqrt();
                });
            }
        } else if compute_se {
            se_out.fill(1.0);
        }
    }
    
    expr_out.copy_from_slice(&beta[0..nsamples]);
}

#[inline(always)]
fn compute_starting_values_direct(yimp_slice: &[f64], nsamples: usize, npeptides: usize, beta: &mut [f64], b_scratch: &mut [f64]) {
    (0..nsamples).for_each(|s| {
        let sum: f64 = (0..npeptides).map(|p| yimp_slice[p * nsamples + s]).sum();
        beta[s] = sum / (npeptides as f64);
    });
    
    if npeptides > 1 {
        (0..npeptides).for_each(|p| {
            let sum: f64 = (0..nsamples).map(|s| yimp_slice[p * nsamples + s]).sum();
            b_scratch[p] = sum / (nsamples as f64);
        });
        let b_sum: f64 = b_scratch[0..npeptides].iter().sum();
        let b_mean = b_sum / (npeptides as f64);
        (0..(npeptides - 1)).for_each(|p| {
            beta[nsamples + p] = b_scratch[p] - b_mean;
        });
    }
}

pub fn rust_peptides_to_proteins_core(
    matrix: &[f64],
    nsamples: usize,
    protein_start_rows: &[i32],
    protein_npeptides: &[i32],
    sigma_vec: &[f64],
    dpc: &[f64],
    prior_mean: f64,
    prior_sd: f64,
    prior_logFC: f64,
    standard_errors: bool,
    newton_polish: bool,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let nproteins = protein_start_rows.len();
    if nproteins != protein_npeptides.len() || nproteins != sigma_vec.len() {
        return Err("Length mismatch between protein_start_rows, protein_npeptides, and sigma_vec".to_string());
    }
    if matrix.is_empty() || nsamples == 0 {
        return Err("Empty input matrix or zero samples".to_string());
    }
    if dpc.len() < 2 {
        return Err("DPC parameter vector must have length at least 2".to_string());
    }
    
    let beta0 = dpc[0];
    let beta1 = dpc[1];
    
    let (yimp, _) = dpc_impute_matrix(matrix, matrix.len() / nsamples, nsamples, beta0, beta1)?;
    
    let mut protein_expr = vec![0.0; nproteins * nsamples];
    let mut stderr_expr = vec![0.0; nproteins * nsamples];
    
    protein_expr.par_chunks_mut(nsamples)
        .with_min_len(128)
        .zip(stderr_expr.par_chunks_mut(nsamples).with_min_len(128))
        .enumerate()
        .for_each(|(i, (expr_slice, se_slice))| {
            let start_row = protein_start_rows[i] as usize;
            let npeptides = protein_npeptides[i] as usize;
            let sigma = sigma_vec[i];
            
            let start_idx = start_row * nsamples;
            let end_idx = (start_row + npeptides) * nsamples;
            
            if end_idx > matrix.len() {
                expr_slice.fill(0.0);
                se_slice.fill(1.0);
                return;
            }
            
            let y_slice = &matrix[start_idx..end_idx];
            let yimp_slice = &yimp[start_idx..end_idx];
            
            let nbeta = nsamples + if npeptides > 1 { npeptides - 1 } else { 0 };
            
            let mut beta_stack = [0.0; 64];
            let mut next_beta_stack = [0.0; 64];
            let mut mu_stack = [0.0; 512];
            let mut grad_stack = [0.0; 64];
            let mut hess_stack = [0.0; 4096];
            let mut d_stack = [0.0; 512];
            let mut h_stack = [0.0; 512];
            let mut l_stack = [0.0; 4096];
            let mut y_temp_stack = [0.0; 64];
            let mut x_temp_stack = [0.0; 64];
            let mut inv_stack = [0.0; 4096];
            let mut e_temp_stack = [0.0; 64];
            let mut col_temp_stack = [0.0; 64];
            let mut b_scratch_stack = [0.0; 512];
            
            let mut beta_heap;
            let mut next_beta_heap;
            let mut mu_heap;
            let mut grad_heap;
            let mut hess_heap;
            let mut d_heap;
            let mut h_heap;
            let mut l_heap;
            let mut y_temp_heap;
            let mut x_temp_heap;
            let mut inv_heap;
            let mut e_temp_heap;
            let mut col_temp_heap;
            let mut b_scratch_heap;
            
            let (
                beta,
                next_beta,
                mu,
                grad,
                hess,
                d,
                h,
                l,
                y_temp,
                x_temp,
                inv,
                e_temp,
                col_temp,
                b_scratch,
            ) = if nbeta <= 64 && npeptides * nsamples <= 512 {
                (
                    &mut beta_stack[0..nbeta],
                    &mut next_beta_stack[0..nbeta],
                    &mut mu_stack[0..npeptides * nsamples],
                    &mut grad_stack[0..nbeta],
                    &mut hess_stack[0..nbeta * nbeta],
                    &mut d_stack[0..npeptides * nsamples],
                    &mut h_stack[0..npeptides * nsamples],
                    &mut l_stack[0..nbeta * nbeta],
                    &mut y_temp_stack[0..nbeta],
                    &mut x_temp_stack[0..nbeta],
                    &mut inv_stack[0..nbeta * nbeta],
                    &mut e_temp_stack[0..nbeta],
                    &mut col_temp_stack[0..nbeta],
                    &mut b_scratch_stack[0..npeptides],
                )
            } else {
                beta_heap = vec![0.0; nbeta];
                next_beta_heap = vec![0.0; nbeta];
                mu_heap = vec![0.0; npeptides * nsamples];
                grad_heap = vec![0.0; nbeta];
                hess_heap = vec![0.0; nbeta * nbeta];
                d_heap = vec![0.0; npeptides * nsamples];
                h_heap = vec![0.0; npeptides * nsamples];
                l_heap = vec![0.0; nbeta * nbeta];
                y_temp_heap = vec![0.0; nbeta];
                x_temp_heap = vec![0.0; nbeta];
                inv_heap = vec![0.0; nbeta * nbeta];
                e_temp_heap = vec![0.0; nbeta];
                col_temp_heap = vec![0.0; nbeta];
                b_scratch_heap = vec![0.0; npeptides];
                (
                    &mut beta_heap[..],
                    &mut next_beta_heap[..],
                    &mut mu_heap[..],
                    &mut grad_heap[..],
                    &mut hess_heap[..],
                    &mut d_heap[..],
                    &mut h_heap[..],
                    &mut l_heap[..],
                    &mut y_temp_heap[..],
                    &mut x_temp_heap[..],
                    &mut inv_heap[..],
                    &mut e_temp_heap[..],
                    &mut col_temp_heap[..],
                    &mut b_scratch_heap[..],
                )
            };
            
            compute_starting_values_direct(yimp_slice, nsamples, npeptides, beta, b_scratch);
            
            optimize_protein_group(
                y_slice,
                nsamples,
                npeptides,
                sigma,
                beta0,
                beta1,
                prior_mean,
                prior_sd,
                prior_logFC,
                newton_polish,
                beta,
                next_beta,
                mu,
                grad,
                hess,
                d,
                h,
                l,
                y_temp,
                x_temp,
                inv,
                e_temp,
                col_temp,
                expr_slice,
                se_slice,
                standard_errors,
            );
        });
    
    Ok((protein_expr, stderr_expr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sigmoid_numerical_stability() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert_eq!(sigmoid(1000.0), 1.0);
        assert!(sigmoid(-1000.0) < 1e-12);
        assert!((log_sigmoid(0.0) - (-1.0f64.ln_1p())).abs() < 1e-6);
        assert!(log_sigmoid(20.0) < 0.0);
        assert!(log_sigmoid(-20.0) < 0.0);
    }

    #[test]
    fn test_shape_validation() {
        let mat = vec![1.0, 2.0, 3.0];
        assert!(validate_matrix_shape(&mat, 2, 2).is_err());
        assert!(validate_matrix_shape(&mat, 0, 3).is_err());
        assert!(validate_matrix_shape(&mat, 1, 3).is_ok());
    }

    #[test]
    fn test_all_missing_row() {
        let mat = vec![f64::NAN, f64::NAN, f64::NAN, f64::NAN];
        let (imp, se) = dpc_impute_matrix(&mat, 1, 4, 0.0, 0.5).unwrap();
        assert_eq!(imp.len(), 4);
        imp.iter().for_each(|&val| {
            assert!(!val.is_nan());
            assert!(val.is_finite());
        });
        se.iter().for_each(|&s| {
            assert!(s > 0.0);
        });
    }

    #[test]
    fn test_constant_row_zero_variance() {
        let mat = vec![5.0, 5.0, 5.0, f64::NAN];
        let (imp, se) = dpc_impute_matrix(&mat, 1, 4, 0.0, 0.5).unwrap();
        assert_eq!(imp[0], 5.0);
        assert!(!imp[3].is_nan());
        assert!(imp[3].is_finite());
        assert!(se[3] > 0.0);
    }

    #[test]
    fn test_infinite_inputs_handling() {
        let mat = vec![f64::INFINITY, f64::NEG_INFINITY, 10.0, f64::NAN];
        let (imp, se) = dpc_impute_matrix(&mat, 1, 4, 0.0, 0.5).unwrap();
        assert!(!imp[3].is_nan());
        assert!(imp[3].is_finite());
        assert!(se[3] > 0.0);
    }

    #[test]
    fn test_single_observed_value() {
        let mat = vec![8.5, f64::NAN, f64::NAN, f64::NAN];
        let (imp, se) = dpc_impute_matrix(&mat, 1, 4, 0.0, 0.5).unwrap();
        assert_eq!(imp[0], 8.5);
        assert!(!imp[1].is_nan());
        assert!(se[1] > 0.0);
    }

    #[test]
    fn test_negative_slope_safety() {
        let mat = vec![10.0, 10.5, f64::NAN, 10.2];
        let res = dpc_impute_matrix(&mat, 1, 4, 0.0, -0.5);
        assert!(res.is_ok());
    }

    #[test]
    fn test_peptide_posterior_fit() {
        let mut row = vec![std::f64::NAN; 108];
        row[66] = 27.1915; // 0-indexed column 67 in R is 66

        let beta0 = -18.655555;
        let beta1 = 0.7;
        let mu_init: f64 = 19.17864;
        let sigma_init: f64 = 1.32907;
        let mu_mean = 19.14153;
        let mu_sd = 0.02798449;
        let logsigma_mean = 0.1768943;
        let logsigma_sd = 0.09963991;

        // Print initial objective and gradient
        let obs: Vec<f64> = row.iter().copied().filter(|v| v.is_finite()).collect();
        let nobs = obs.len() as f64;
        let nmis = (row.len() - obs.len()) as f64;
        let par_start = [mu_init, sigma_init.ln()];

        let eval_obj_grad = |par: [f64; 2]| -> (f64, [f64; 2]) {
            let mu = par[0];
            let logsigma = par[1];
            let sigma = logsigma.exp().max(1e-4);

            let mut q = ((mu - mu_mean) / mu_sd).powi(2) + ((logsigma - logsigma_mean) / logsigma_sd).powi(2);
            let mut dq_mu = 2.0 * (mu - mu_mean) / (mu_sd * mu_sd);
            let mut dq_logsigma = 2.0 * (logsigma - logsigma_mean) / (logsigma_sd * logsigma_sd);

            if nobs > 0.0 {
                let sum_sq_diff: f64 = obs.iter().map(|&yo| (yo - mu).powi(2)).sum();
                let sum_diff: f64 = obs.iter().map(|&yo| yo - mu).sum();
                q += 2.0 * (nobs - 1.0) * logsigma + sum_sq_diff / (sigma * sigma);
                dq_mu -= 2.0 * sum_diff / (sigma * sigma);
                dq_logsigma += 2.0 * (nobs - 1.0) - 2.0 * sum_sq_diff / (sigma * sigma);
            }

            if nmis > 0.0 {
                let (g_raw, sum_dlogis, sum_node_dlogis) = GH_16_NODES
                    .iter()
                    .zip(GH_16_WEIGHTS.iter())
                    .fold((0.0, 0.0, 0.0), |(g, sd, snd), (&node, &w)| {
                        let eta = beta0 + beta1 * (mu + sigma * node);
                        let p_mis = sigmoid(-eta);
                        let dl = dlogis(eta);
                        (g + w * p_mis, sd + w * dl, snd + w * node * dl)
                    });

                let g = g_raw.max(1e-300);
                q -= 2.0 * nmis * g.ln();
                dq_mu += 2.0 * nmis * beta1 * sum_dlogis / g;
                dq_logsigma += 2.0 * nmis * sigma * beta1 * sum_node_dlogis / g;
            }

            (q, [dq_mu, dq_logsigma])
        };

        let (obj, grad) = eval_obj_grad(par_start);
        println!("RUST START OBJ: {}, GRAD: {:?}", obj, grad);

        let (new_mu, new_sigma) = optimize_peptide_posterior(
            &row,
            beta0,
            beta1,
            mu_init,
            sigma_init,
            mu_mean,
            mu_sd,
            logsigma_mean,
            logsigma_sd,
        );

        println!("RUST PEPTIDE 1 OPTIMIZATION RESULT: mu={}, sigma={}", new_mu, new_sigma);
    }
}
