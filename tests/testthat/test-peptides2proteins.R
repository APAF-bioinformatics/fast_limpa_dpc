# testthat tests for fastlimpadpc::peptides2Proteins
# APAF Bioinformatics | tests/testthat/test-peptides2proteins.R | Approved | 2026-07-19

library(testthat)
library(fastlimpadpc)
library(limpa)

# ---- Shared test fixtures ----
setup_peptide_data <- function(npeptides = 100, nsamples = 8, nproteins = 15, seed = 123) {
  set.seed(seed)
  y <- matrix(rnorm(npeptides * nsamples, mean = 20, sd = 3), npeptides, nsamples)
  y[sample(seq_along(y), round(0.15 * length(y)))] <- NA
  rownames(y) <- paste0("Pep_", seq_len(npeptides))
  colnames(y) <- paste0("S", seq_len(nsamples))
  protein_groups <- sort(paste0("Prot_", sample(seq_len(nproteins), npeptides, replace = TRUE)))
  list(y = y, protein_groups = protein_groups, nproteins = length(unique(protein_groups)))
}

# ---- Output structure tests ----
test_that("peptides2Proteins returns an EList with correct slots", {
  dat <- setup_peptide_data()
  h <- limpa::dpcQuantHyperparam(dat$y, protein.id = dat$protein_groups, dpc.slope = 0.8, robust = FALSE)
  res <- fastlimpadpc::peptides2Proteins(
    y = dat$y, protein.id = dat$protein_groups, sigma = h$sigma,
    dpc = c(beta0 = -18.5, beta1 = 0.8),
    prior.mean = h$prior.mean, prior.sd = h$prior.sd, prior.logFC = h$prior.logFC,
    standard.errors = TRUE, newton.polish = TRUE, verbose = FALSE
  )

  expect_s4_class(res, "EList")
  expect_true("E" %in% names(res))
  expect_true("genes" %in% names(res))
  expect_true("other" %in% names(res))
  expect_true("standard.error" %in% names(res$other))
  expect_true("n.observations" %in% names(res$other))
})

# ---- Dimension correctness ----
test_that("peptides2Proteins output dimensions are correct", {
  dat <- setup_peptide_data(npeptides = 200, nsamples = 12, nproteins = 25)
  h <- limpa::dpcQuantHyperparam(dat$y, protein.id = dat$protein_groups, dpc.slope = 0.8, robust = FALSE)
  res <- fastlimpadpc::peptides2Proteins(
    y = dat$y, protein.id = dat$protein_groups, sigma = h$sigma,
    dpc = c(beta0 = -18.5, beta1 = 0.8),
    prior.mean = h$prior.mean, prior.sd = h$prior.sd, prior.logFC = h$prior.logFC,
    standard.errors = TRUE, verbose = FALSE
  )

  expect_equal(nrow(res$E), dat$nproteins)
  expect_equal(ncol(res$E), 12L)
  expect_equal(nrow(res$other$standard.error), dat$nproteins)
  expect_equal(ncol(res$other$standard.error), 12L)
  expect_equal(nrow(res$other$n.observations), dat$nproteins)
  expect_equal(colnames(res$E), colnames(dat$y))
  expect_equal(rownames(res$E), unique(sort(dat$protein_groups)))
})

# ---- standard.errors = FALSE ----
test_that("peptides2Proteins omits SE when standard.errors = FALSE", {
  dat <- setup_peptide_data()
  h <- limpa::dpcQuantHyperparam(dat$y, protein.id = dat$protein_groups, dpc.slope = 0.8, robust = FALSE)
  res <- fastlimpadpc::peptides2Proteins(
    y = dat$y, protein.id = dat$protein_groups, sigma = h$sigma,
    dpc = c(beta0 = -18.5, beta1 = 0.8),
    prior.mean = h$prior.mean, prior.sd = h$prior.sd, prior.logFC = h$prior.logFC,
    standard.errors = FALSE, verbose = FALSE
  )

  expect_null(res$other$standard.error)
  expect_true(!is.null(res$E))
})

# ---- Single-peptide protein groups ----
test_that("peptides2Proteins handles single-peptide protein groups", {
  set.seed(99)
  nsamples <- 6
  npeptides <- 10
  y <- matrix(rnorm(npeptides * nsamples, mean = 20, sd = 2), npeptides, nsamples)
  rownames(y) <- paste0("Pep_", seq_len(npeptides))
  colnames(y) <- paste0("S", seq_len(nsamples))
  # Each peptide is its own protein (10 singletons)
  protein_groups <- paste0("SingleProt_", seq_len(npeptides))

  # Pass constants instead of dpcQuantHyperparam, since singleton groups have 0 df for variance
  res_rust <- fastlimpadpc::peptides2Proteins(
    y = y, protein.id = protein_groups, sigma = rep(0.5, npeptides),
    dpc = c(beta0 = -18.5, beta1 = 0.8),
    prior.mean = 20, prior.sd = 2, prior.logFC = 2,
    standard.errors = TRUE, verbose = FALSE
  )
  res_r <- limpa::peptides2Proteins(
    y = y, protein.id = protein_groups, sigma = rep(0.5, npeptides),
    dpc = c(beta0 = -18.5, beta1 = 0.8),
    prior.mean = 20, prior.sd = 2, prior.logFC = 2,
    standard.errors = TRUE, verbose = FALSE
  )

  expect_equal(nrow(res_rust$E), npeptides)
  expect_equal(res_rust$E, res_r$E, tolerance = 1e-3)
})

# ---- Unsorted protein IDs ----
test_that("peptides2Proteins handles unsorted protein IDs correctly", {
  set.seed(77)
  nsamples <- 6
  npeptides <- 50
  y <- matrix(rnorm(npeptides * nsamples, mean = 20, sd = 3), npeptides, nsamples)
  rownames(y) <- paste0("Pep_", seq_len(npeptides))
  colnames(y) <- paste0("S", seq_len(nsamples))
  # Deliberately unsorted protein groups
  protein_groups <- paste0("Prot_", sample(1:8, npeptides, replace = TRUE))

  h <- limpa::dpcQuantHyperparam(y, protein.id = sort(protein_groups), dpc.slope = 0.8, robust = FALSE)
  res_rust <- fastlimpadpc::peptides2Proteins(
    y = y, protein.id = protein_groups, sigma = h$sigma,
    dpc = c(beta0 = -18.5, beta1 = 0.8),
    prior.mean = h$prior.mean, prior.sd = h$prior.sd, prior.logFC = h$prior.logFC,
    standard.errors = TRUE, verbose = FALSE
  )
  res_r <- limpa::peptides2Proteins(
    y = y, protein.id = protein_groups, sigma = h$sigma,
    dpc = c(beta0 = -18.5, beta1 = 0.8),
    prior.mean = h$prior.mean, prior.sd = h$prior.sd, prior.logFC = h$prior.logFC,
    standard.errors = TRUE, verbose = FALSE
  )

  expect_equal(res_rust$E, res_r$E, tolerance = 1e-3)
})

# ---- Input validation ----
test_that("peptides2Proteins rejects invalid inputs", {
  dat <- setup_peptide_data()

  # NA in protein IDs
  bad_ids <- dat$protein_groups
  bad_ids[5] <- NA
  expect_error(
    fastlimpadpc::peptides2Proteins(
      y = dat$y, protein.id = bad_ids, sigma = 0.5,
      dpc = c(-18.5, 0.8), prior.mean = 6, prior.sd = 10, prior.logFC = 2
    ),
    regexp = "NAs not allowed"
  )

  # Mismatched length
  expect_error(
    fastlimpadpc::peptides2Proteins(
      y = dat$y, protein.id = dat$protein_groups[1:5], sigma = 0.5,
      dpc = c(-18.5, 0.8), prior.mean = 6, prior.sd = 10, prior.logFC = 2
    ),
    regexp = "length of protein.id"
  )
})
# <!-- APAF Bioinformatics | test-peptides2proteins.R | Approved | 2026-07-19 -->
