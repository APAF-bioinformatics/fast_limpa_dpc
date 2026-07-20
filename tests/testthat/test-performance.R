# testthat test to verify fastlimpadpc performance and large-scale alignment
# APAF Bioinformatics | tests/testthat/test-performance.R | Approved | 2026-07-20

library(testthat)
library(fastlimpadpc)
library(limpa)

test_that("Rust peptides2Proteins matches R on a larger scale dataset", {
  set.seed(42)
  nsamples <- 8
  npeptides_total <- 1000
  nproteins <- 200

  protein_groups <- paste0("Protein_", formatC(sample(1:nproteins, npeptides_total, replace = TRUE), width = 3, flag = "0"))
  protein_groups <- sort(protein_groups)

  # Generate log-intensities with missing values (NA)
  y <- matrix(rnorm(npeptides_total * nsamples, mean = 20, sd = 3), npeptides_total, nsamples)
  missing_mask <- matrix(runif(npeptides_total * nsamples) < 0.2, npeptides_total, nsamples)
  y[missing_mask] <- NA
  rownames(y) <- paste0("Pep_", 1:npeptides_total)
  colnames(y) <- paste0("Sample_", 1:nsamples)

  # Set some dummy DPC parameters
  dpc <- c(beta0 = -18.5, beta1 = 0.8)

  # Calculate hyperparameters in R
  h <- limpa::dpcQuantHyperparam(y, protein.id = protein_groups, dpc.slope = dpc[2], robust = FALSE)

  # Run R reference
  t_r <- system.time({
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
  })

  # Run Rust optimized version
  t_rust <- system.time({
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
  })

  # Verify mathematical equivalence
  expect_equal(elist_rust$E, elist_r$E, tolerance = 1e-3)
  expect_equal(elist_rust$other$standard.error, elist_r$other$standard.error, tolerance = 1e-3)

  # Report performance speedup
  speedup <- t_r["elapsed"] / t_rust["elapsed"]
  cat(sprintf("\n[Performance test] R time: %.3f s | Rust time: %.3f s | Speedup: %.1fx\n", 
              t_r["elapsed"], t_rust["elapsed"], speedup))
})
