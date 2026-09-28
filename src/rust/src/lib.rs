#![allow(non_snake_case)]

pub mod dpc_core;

use extendr_api::prelude::*;

#[extendr]
/// Fit DPC parameters (beta0, beta1) and peptide-level parameters (mu, sigma) matching limpa's dpcCN object
fn rust_fit_dpc(matrix: Doubles, nrows: i32, ncols: i32, init_b0: f64, init_b1: f64) -> std::result::Result<List, String> {
    let vec_data: Vec<f64> = matrix.iter().map(|x| x.inner()).collect();
    let nr = nrows as usize;
    let nc = ncols as usize;

    let fit = dpc_core::fit_dpc_parameters(&vec_data, nr, nc, init_b0, init_b1)?;

    let dpc_vec = Doubles::from_values(vec![fit.beta0, fit.beta1]);
    let mu_r = Doubles::from_values(fit.mu);
    let sigma_r = Doubles::from_values(fit.sigma);
    let ndet_r = Integers::from_values(fit.n_detected);

    let res = list!(
        beta0 = fit.beta0,
        beta1 = fit.beta1,
        dpc = dpc_vec,
        mu = mu_r,
        sigma = sigma_r,
        n_detected = ndet_r,
        nsamples = fit.nsamples
    );

    Ok(res)
}

#[extendr]
/// Impute missing values and compute standard error estimates using Rust DPC
fn rust_dpc_impute(matrix: Doubles, nrows: i32, ncols: i32, beta0: f64, beta1: f64) -> std::result::Result<List, String> {
    let vec_data: Vec<f64> = matrix.iter().map(|x| x.inner()).collect();
    let nr = nrows as usize;
    let nc = ncols as usize;

    let (imputed, standard_errors) = dpc_core::dpc_impute_matrix(&vec_data, nr, nc, beta0, beta1)?;

    let imp_r = Doubles::from_values(imputed);
    let se_r = Doubles::from_values(standard_errors);

    Ok(list!(imputed = imp_r, standard_errors = se_r))
}

#[extendr]
/// Perform parallel peptide-to-protein group rollup (dpcQuant rollup)
fn rust_peptides_to_proteins(
    matrix: Doubles,
    nsamples: i32,
    protein_start_rows: Integers,
    protein_npeptides: Integers,
    sigma_vec: Doubles,
    dpc: Doubles,
    prior_mean: f64,
    prior_sd: f64,
    prior_logFC: f64,
    standard_errors: bool,
    newton_polish: bool,
) -> std::result::Result<List, String> {
    let vec_matrix: Vec<f64> = matrix.iter().map(|x| x.inner()).collect();
    let ns = nsamples as usize;
    let vec_start_rows: Vec<i32> = protein_start_rows.iter().map(|x| x.inner()).collect();
    let vec_npeptides: Vec<i32> = protein_npeptides.iter().map(|x| x.inner()).collect();
    let vec_sigma: Vec<f64> = sigma_vec.iter().map(|x| x.inner()).collect();
    let vec_dpc: Vec<f64> = dpc.iter().map(|x| x.inner()).collect();
    
    let (expr, se) = dpc_core::rust_peptides_to_proteins_core(
        &vec_matrix,
        ns,
        &vec_start_rows,
        &vec_npeptides,
        &vec_sigma,
        &vec_dpc,
        prior_mean,
        prior_sd,
        prior_logFC,
        standard_errors,
        newton_polish,
    )?;
    
    let expr_r = Doubles::from_values(expr);
    let se_r = Doubles::from_values(se);
    
    Ok(list!(
        E = expr_r,
        standard_error = se_r
    ))
}

// C-FFI exports for direct .C() / dyn.load() execution in R
#[no_mangle]
pub extern "C" fn c_rust_fit_dpc(
    matrix_ptr: *const f64,
    nrows: i32,
    ncols: i32,
    init_b0: f64,
    init_b1: f64,
    out_b0: *mut f64,
    out_b1: *mut f64,
) -> i32 {
    let nr = nrows as usize;
    let nc = ncols as usize;
    if matrix_ptr.is_null() || out_b0.is_null() || out_b1.is_null() {
        return -1;
    }
    let slice = unsafe { std::slice::from_raw_parts(matrix_ptr, nr * nc) };
    match dpc_core::fit_dpc_parameters(slice, nr, nc, init_b0, init_b1) {
        Ok(fit) => {
            unsafe {
                *out_b0 = fit.beta0;
                *out_b1 = fit.beta1;
            }
            0
        }
        Err(_) => -1,
    }
}

// Macro to define exports to R
extendr_module! {
    mod fastlimpadpc;
    fn rust_fit_dpc;
    fn rust_dpc_impute;
    fn rust_peptides_to_proteins;
}
