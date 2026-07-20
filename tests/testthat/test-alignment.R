# testthat tests for fastlimpadpc R-wrapped functions vs limpa reference implementations
# APAF Bioinformatics | tests/testthat/test-alignment.R | Approved | 2026-07-19

library(testthat)
library(fastlimpadpc)
library(limpa)

test_that("dpcCN matches limpa reference implementation", {
  set.seed(42)
  nsamples <- 6
  npeptides <- 100
  y <- matrix(rnorm(npeptides * nsamples, mean=20, sd=3), npeptides, nsamples)
  y[sample(seq_along(y), 50)] <- NA
  rownames(y) <- paste0("Pep_", 1:npeptides)
  colnames(y) <- paste0("Sample_", 1:nsamples)

  # Check default fits
  fit_r <- limpa::dpcCN(y, dpc.start = NULL, subset = 100, verbose = FALSE)
  fit_rust <- fastlimpadpc::dpcCN(y, dpc.start = NULL, subset = 100, verbose = FALSE)

  expect_equal(as.numeric(fit_rust$dpc["beta0"]), as.numeric(fit_r$dpc["beta0"]), tolerance = 1e-3)
  expect_equal(as.numeric(fit_rust$dpc["beta1"]), as.numeric(fit_r$dpc["beta1"]), tolerance = 1e-3)
  message("names(fit_rust$mu): ", paste(head(names(fit_rust$mu)), collapse=" "))
  message("names(fit_r$mu): ", paste(head(names(fit_r$mu)), collapse=" "))

  expect_equal(fit_rust$mu, fit_r$mu, tolerance = 1e-3)
  expect_equal(fit_rust$sigma, fit_r$sigma, tolerance = 1e-3)
  expect_equal(fit_rust$nsamples, fit_r$nsamples)
})

test_that("dpcQuant matches limpa reference implementation with same DPC", {
  set.seed(42)
  nsamples <- 6
  npeptides <- 100
  nproteins <- 10
  y <- matrix(rnorm(npeptides * nsamples, mean=20, sd=3), npeptides, nsamples)
  y[sample(seq_along(y), 50)] <- NA
  rownames(y) <- paste0("Pep_", 1:npeptides)
  colnames(y) <- paste0("Sample_", 1:nsamples)
  protein_groups <- sort(paste0("Prot_", sample(1:nproteins, npeptides, replace=TRUE)))

  elist <- new("EList", list(E = y, genes = data.frame(Protein.Group = protein_groups)))
  dpc_param <- c(beta0 = -18.5, beta1 = 0.8)

  # Run rollups using the exact same DPC parameter to isolate rollup math alignment
  res_r <- limpa::dpcQuant(elist, protein.id = "Protein.Group", dpc = dpc_param, verbose = FALSE)
  res_rust <- fastlimpadpc::dpcQuant(elist, protein.id = "Protein.Group", dpc = dpc_param, verbose = FALSE)

  expect_equal(res_rust$E, res_r$E, tolerance = 1e-3)
  expect_equal(res_rust$other$standard.error, res_r$other$standard.error, tolerance = 1e-3)
})

test_that("dpcCN edge cases: NA matrix returns clean error", {
  # 1. Matrix of all NA values
  na_mat <- matrix(NA_real_, nrow = 10, ncol = 5)
  expect_error(
    fastlimpadpc::dpcCN(na_mat, subset = 100),
    regexp = "DPC fitting failed|No finite values|converge|error"
  )

  # 2. Too few rows of data
  small_mat <- matrix(rnorm(6), nrow = 2, ncol = 3)
  expect_error(
    fastlimpadpc::dpcCN(small_mat),
    regexp = "Too few rows of data"
  )
})
