use fast_limpa_dpc::dpc_core::{dpc_impute_matrix, fit_dpc_parameters};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    let file_path = args.get(1).map(|s| s.as_str()).unwrap_or("");

    println!("Fast Limpa DPC Rust CLI (Defensive)");
    println!("-----------------------");

    let (matrix, nrows, ncols) = if !file_path.is_empty() && std::path::Path::new(file_path).exists() {
        println!("Loading matrix from TSV: {}", file_path);
        let file = File::open(file_path).expect("Unable to open file");
        let reader = BufReader::new(file);

        let lines: Vec<String> = reader
            .lines()
            .map_while(Result::ok)
            .filter(|l| !l.trim().is_empty())
            .collect();

        let detected_ncols = lines.first().map(|l| l.split(&['\t', ','][..]).count()).unwrap_or(0);
        let detected_nrows = lines.len();

        let parsed_matrix: Vec<f64> = lines
            .into_iter()
            .flat_map(|line_str| {
                let parts: Vec<f64> = line_str
                    .split(&['\t', ','][..])
                    .map(|p| p.trim().parse::<f64>().unwrap_or(f64::NAN))
                    .collect();
                (0..detected_ncols)
                    .map(|c| parts.get(c).copied().unwrap_or(f64::NAN))
                    .collect::<Vec<f64>>()
            })
            .collect();

        println!(
            "Loaded matrix: {} features x {} samples ({} elements)",
            detected_nrows,
            detected_ncols,
            parsed_matrix.len()
        );
        (parsed_matrix, detected_nrows, detected_ncols)
    } else {
        let r_count = 5000;
        let c_count = 12;
        println!("Generating test dataset: {} features x {} samples...", r_count, c_count);

        let generated_matrix: Vec<f64> = (0..r_count)
            .flat_map(|r| {
                let row_mean = 8.0 + (r % 100) as f64 * 0.05;
                (0..c_count)
                    .map(move |c| {
                        if (r + c) % 5 == 0 {
                            f64::NAN
                        } else {
                            row_mean + (c as f64) * 0.1 - 0.2
                        }
                    })
                    .collect::<Vec<f64>>()
            })
            .collect();

        (generated_matrix, r_count, c_count)
    };

    let start_fit = Instant::now();
    let fit = fit_dpc_parameters(&matrix, nrows, ncols, 0.5, 0.8).expect("Fit failed");
    let fit_duration = start_fit.elapsed();

    let b0 = fit.beta0;
    let b1 = fit.beta1;

    println!("DPC Parameter Estimation:");
    println!("  beta0 (intercept): {:.4}", b0);
    println!("  beta1 (slope):     {:.4}", b1);
    println!("  Fit Time:          {:?}", fit_duration);

    let start_imp = Instant::now();
    let (imputed, standard_errors) = dpc_impute_matrix(&matrix, nrows, ncols, b0, b1).unwrap_or((vec![], vec![]));
    let imp_duration = start_imp.elapsed();

    println!("\nDPC Missing Value Imputation:");
    println!("  Imputed Matrix Size: {} elements", imputed.len());
    println!("  SE Matrix Size:      {} elements", standard_errors.len());
    println!("  Imputation Time:     {:?}", imp_duration);
    println!("Total Execution Time:  {:?}", fit_duration + imp_duration);
}
