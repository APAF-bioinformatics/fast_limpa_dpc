# Test & compare R peptides2Proteins vs Rust rust_peptides_to_proteins
# APAF Bioinformatics | tests/compare_rollup.R | 2026-07-18
# Updated: Uses installed fastlimpadpc package wrappers (no hardcoded paths)

library(limpa)
library(fastlimpadpc)
library(tictoc)

# Generate synthetic peptide dataset
set.seed(42)
nsamples <- 12
npeptides_total <- 150
nproteins <- 30

protein_groups <- paste0("Protein_", formatC(sample(1:nproteins, npeptides_total, replace = TRUE), width = 2, flag = "0"))
protein_groups <- sort(protein_groups)

# Generate log-intensities with missing values (NA)
y <- matrix(rnorm(npeptides_total * nsamples, mean = 20, sd = 3), npeptides_total, nsamples)
missing_mask <- matrix(runif(npeptides_total * nsamples) < 0.2, npeptides_total, nsamples)
y[missing_mask] <- NA
rownames(y) <- paste0("Pep_", 1:npeptides_total)
colnames(y) <- paste0("Sample_", 1:nsamples)

# Set up DPC parameters
dpc <- c(beta0 = -18.5, beta1 = 0.8)

# Calculate hyperparameters in R
message("Estimating hyperparameters using R...")
h <- limpa::dpcQuantHyperparam(y, protein.id = protein_groups, dpc.slope = dpc[2], robust = FALSE)

# ---- R-level peptides2Proteins ----
message("Running R limpa::peptides2Proteins...")
tic()
elist_r <- limpa::peptides2Proteins(
  y = y,
  protein.id = protein_groups,
  sigma = h$sigma,
  dpc = dpc,
  prior.mean = h$prior.mean,
  prior.sd = h$prior.sd,
  prior.logFC = h$prior.logFC,
  standard.errors = TRUE,
  newton.polish = TRUE,
  verbose = FALSE
)
t_r <- toc(quiet = TRUE)
message("R finished in ", formatC(t_r$toc - t_r$tic), " seconds.")

# ---- Rust-backed peptides2Proteins via fastlimpadpc wrapper ----
message("Running fastlimpadpc::peptides2Proteins (Rust backend)...")
tic()
elist_rust <- fastlimpadpc::peptides2Proteins(
  y = y,
  protein.id = protein_groups,
  sigma = h$sigma,
  dpc = dpc,
  prior.mean = h$prior.mean,
  prior.sd = h$prior.sd,
  prior.logFC = h$prior.logFC,
  standard.errors = TRUE,
  newton.polish = TRUE,
  verbose = FALSE
)
t_rust <- toc(quiet = TRUE)
message("Rust finished in ", formatC(t_rust$toc - t_rust$tic), " seconds.")

# ---- Compare values ----
E_diff <- abs(elist_r$E - elist_rust$E)
SE_diff <- abs(elist_r$other$standard.error - elist_rust$other$standard.error)

max_E_diff <- max(E_diff, na.rm = TRUE)
max_SE_diff <- max(SE_diff, na.rm = TRUE)

message("Max Absolute Difference in expression: ", formatC(max_E_diff))
message("Max Absolute Difference in standard errors: ", formatC(max_SE_diff))

speedup <- (t_r$toc - t_r$tic) / (t_rust$toc - t_rust$tic)
message("Speedup: ", formatC(speedup, format = "f", digits = 1), "x")

if (max_E_diff < 1e-4 && max_SE_diff < 1e-4) {
  message("SUCCESS: R and Rust outputs match perfectly (tolerance < 1e-4)!")
} else {
  stop("FAILURE: Discrepancy between R and Rust outputs exceeds tolerance!")
}
# <!-- APAF Bioinformatics | compare_rollup.R | Approved | 2026-07-19 -->
