# Test & compare R peptides2Proteins vs Rust rust_peptides_to_proteins
# APAF Bioinformatics | tests/compare_rollup.R | 2026-07-18

library(limpa)
library(tictoc)

# Load Rust library
dylib_path <- "/Users/ignatiuspang/Workings/2026/fast_limpa_dpc/target/release/libfast_limpa_dpc.dylib"
if (file.exists(dylib_path)) {
  try(dyn.unload(dylib_path), silent=TRUE)
  dyn.load(dylib_path)
  message("Loaded Rust dylib from: ", dylib_path)
} else {
  stop("Rust dynamic library not found.")
}

# Generate synthetic peptide dataset
set.seed(42)
nsamples <- 12
npeptides_total <- 150
nproteins <- 30

protein_groups <- paste0("Protein_", formatC(sample(1:nproteins, npeptides_total, replace=TRUE), width=2, flag="0"))
protein_groups <- sort(protein_groups) # Ensure sorted

# Generate log-intensities with missing values (NA)
y <- matrix(rnorm(npeptides_total * nsamples, mean=20, sd=3), npeptides_total, nsamples)
missing_mask <- matrix(runif(npeptides_total * nsamples) < 0.2, npeptides_total, nsamples)
y[missing_mask] <- NA
rownames(y) <- paste0("Pep_", 1:npeptides_total)
colnames(y) <- paste0("Sample_", 1:nsamples)

# Set up DPC parameters
dpc <- c(beta0 = -18.5, beta1 = 0.8)

# Calculate hyperparameters in R
message("Estimating hyperparameters using R...")
h <- limpa::dpcQuantHyperparam(y, protein.id=protein_groups, dpc.slope=dpc[2], robust=FALSE)

# Run R-level peptides2Proteins
message("Running R peptides2Proteins...")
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

# Prepare inputs for Rust
# y needs to be row-major flat vector
y_flat <- as.double(t(y))
y_flat[is.na(y_flat)] <- NaN

# Get boundaries
d <- which(!duplicated(protein_groups))
protein_unique <- protein_groups[d]
d_boundaries <- c(d, npeptides_total + 1)
protein_npeptides <- diff(d_boundaries)
protein_start_rows <- d - 1 # 0-indexed

# Run Rust rollup via direct C FFI .Call
message("Running Rust rust_peptides_to_proteins...")
tic()
rust_res <- .Call(
  "wrap__rust_peptides_to_proteins",
  y_flat,
  as.integer(nsamples),
  as.integer(protein_start_rows),
  as.integer(protein_npeptides),
  as.double(h$sigma),
  as.double(dpc),
  as.double(h$prior.mean),
  as.double(h$prior.sd),
  as.double(h$prior.logFC),
  TRUE, # standard_errors
  TRUE  # newton_polish
)
t_rust <- toc(quiet = TRUE)
message("Rust finished in ", formatC(t_rust$toc - t_rust$tic), " seconds.")

# Convert Rust output vector to matrix
E_rust <- matrix(rust_res$E, nrow=nproteins, ncol=nsamples, byrow=TRUE)
SE_rust <- matrix(rust_res$standard_error, nrow=nproteins, ncol=nsamples, byrow=TRUE)

rownames(E_rust) <- protein_unique
colnames(E_rust) <- colnames(y)
rownames(SE_rust) <- protein_unique
colnames(SE_rust) <- colnames(y)

# Compare values
E_diff <- abs(elist_r$E - E_rust)
SE_diff <- abs(elist_r$other$standard.error - SE_rust)

max_E_diff <- max(E_diff, na.rm=TRUE)
max_SE_diff <- max(SE_diff, na.rm=TRUE)

message("Max Absolute Difference in expression: ", formatC(max_E_diff))
message("Max Absolute Difference in standard errors: ", formatC(max_SE_diff))

if (max_E_diff < 1e-4 && max_SE_diff < 1e-4) {
  message("SUCCESS: R and Rust outputs match perfectly (tolerance < 1e-4)!")
} else {
  stop("FAILURE: Discrepancy between R and Rust outputs exceeds tolerance!")
}
