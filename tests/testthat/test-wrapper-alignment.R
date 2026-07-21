# testthat tests for fastlimpadpc R-wrapper alignment vs limpa reference implementations
# APAF Bioinformatics | tests/testthat/test-wrapper-alignment.R | Approved | 2026-07-21

library(testthat)
library(fastlimpadpc)
library(limpa)

test_that("dpcCN produces identical list names, structure and element names", {
  set.seed(42)
  nsamples <- 5
  npeptides <- 50
  y <- matrix(rnorm(npeptides * nsamples, mean=20, sd=3), npeptides, nsamples)
  y[sample(seq_along(y), 20)] <- NA
  rownames(y) <- paste0("Pep_", 1:npeptides)
  colnames(y) <- paste0("S_", 1:nsamples)

  fit_r <- limpa::dpcCN(y, subset = 50, verbose = FALSE)
  fit_rust <- fastlimpadpc::dpcCN(y, subset = 50, verbose = FALSE)

  expect_equal(names(fit_rust), names(fit_r))
  expect_equal(names(fit_rust$dpc), names(fit_r$dpc))
  expect_equal(names(fit_rust$mu), names(fit_r$mu))
  expect_equal(names(fit_rust$sigma), names(fit_r$sigma))
  expect_equal(names(fit_rust$n.detected), names(fit_r$n.detected))
  expect_equal(fit_rust$nsamples, fit_r$nsamples)

  # Check values matching within tolerance
  expect_equal(as.numeric(fit_rust$dpc), as.numeric(fit_r$dpc), tolerance = 1e-3)
  expect_equal(fit_rust$mu, fit_r$mu, tolerance = 1e-3)
  expect_equal(fit_rust$sigma, fit_r$sigma, tolerance = 1e-3)
})

test_that("peptides2Proteins produces identical EList structure and $genes column names", {
  set.seed(42)
  nsamples <- 4
  npeptides <- 20
  y <- matrix(rnorm(npeptides * nsamples, mean=20, sd=2), npeptides, nsamples)
  rownames(y) <- paste0("Pep_", 1:npeptides)
  colnames(y) <- paste0("S_", 1:nsamples)
  protein_groups <- sort(paste0("Prot_", rep(1:5, each=4)))

  res_r <- limpa::peptides2Proteins(y, protein.id = protein_groups, standard.errors = TRUE, verbose = FALSE)
  res_rust <- fastlimpadpc::peptides2Proteins(y, protein.id = protein_groups, standard.errors = TRUE, verbose = FALSE)

  expect_equal(names(res_rust), names(res_r))
  expect_equal(colnames(res_rust$genes), c("NPeptides", "PropObs"))
  expect_equal(colnames(res_r$genes), c("NPeptides", "PropObs"))
  expect_equal(res_rust$genes$NPeptides, res_r$genes$NPeptides)
  expect_equal(res_rust$E, res_r$E, tolerance = 1e-3)
  expect_equal(res_rust$other$n.observations, res_r$other$n.observations)
  expect_equal(res_rust$other$standard.error, res_r$other$standard.error, tolerance = 1e-3)
})

test_that("dpcQuant produces identical EList structure with matching components and annotations", {
  set.seed(42)
  npeptides <- 20
  nsamples <- 4
  y <- matrix(rnorm(npeptides * nsamples, mean=20, sd=2), npeptides, nsamples)
  rownames(y) <- paste0("Pep_", 1:npeptides)
  colnames(y) <- paste0("S_", 1:nsamples)
  protein_groups <- sort(paste0("Prot_", rep(1:5, each=4)))
  el <- new("EList", list(E=y, genes=data.frame(Protein.Group=protein_groups)))

  dpc_param <- c(beta0 = -18.5, beta1 = 0.8)

  q_r <- limpa::dpcQuant(el, dpc = dpc_param, verbose = FALSE)
  q_rust <- fastlimpadpc::dpcQuant(el, dpc = dpc_param, verbose = FALSE)

  expect_equal(names(q_rust), names(q_r))
  expect_equal(colnames(q_rust$genes), colnames(q_r$genes))
  expect_equal(q_rust$E, q_r$E, tolerance = 1e-3)
  expect_equal(q_rust$dpc, q_r$dpc)
})

test_that("dpcQuant handles single-peptide proteins via dpcQuantByRow fallback", {
  set.seed(123)
  npeptides <- 6
  nsamples <- 4
  y <- matrix(rnorm(npeptides * nsamples, mean=20, sd=2), npeptides, nsamples)
  rownames(y) <- paste0("Pep_", 1:npeptides)
  colnames(y) <- paste0("S_", 1:nsamples)
  protein_groups <- paste0("Prot_", 1:npeptides) # Every protein has 1 peptide

  el <- new("EList", list(E=y, genes=data.frame(Protein.Group=protein_groups)))
  dpc_param <- c(beta0 = -18.5, beta1 = 0.8)

  q_r <- limpa::dpcQuant(el, dpc = dpc_param, verbose = FALSE)
  q_rust <- fastlimpadpc::dpcQuant(el, dpc = dpc_param, verbose = FALSE)

  expect_equal(names(q_rust), names(q_r))
  expect_equal(q_rust$E, q_r$E, tolerance = 1e-3)
})

test_that("dpc wrapper dispatches model='cn' correctly", {
  set.seed(42)
  nsamples <- 5
  npeptides <- 30
  y <- matrix(rnorm(npeptides * nsamples, mean=20, sd=3), npeptides, nsamples)
  rownames(y) <- paste0("Pep_", 1:npeptides)

  dpc_direct <- fastlimpadpc::dpcCN(y, subset = 30)
  dpc_wrapped <- fastlimpadpc::dpc(y, model = "cn", subset = 30)

  expect_equal(dpc_wrapped$dpc, dpc_direct$dpc)
  expect_equal(dpc_wrapped$mu, dpc_direct$mu)
})

test_that("fastlimpadpc outputs compatible objects for limpa plotting functions", {
  set.seed(42)
  npeptides <- 30
  nsamples <- 6
  y <- matrix(rnorm(npeptides * nsamples, mean=20, sd=2), npeptides, nsamples)
  rownames(y) <- paste0("Pep_", 1:npeptides)
  colnames(y) <- paste0("S_", 1:nsamples)
  protein_groups <- sort(paste0("Prot_", rep(1:6, each=5)))
  el <- new("EList", list(E=y, genes=data.frame(Protein.Group=protein_groups)))

  dpc_fit <- fastlimpadpc::dpcCN(y, subset = 30)
  q_fit <- fastlimpadpc::dpcQuant(el, dpc = dpc_fit$dpc, verbose = FALSE)

  pdf(tempfile())
  res_plot_dpc <- limpa::plotDPC(dpc_fit)
  res_plot_prot <- limpa::plotProtein(q_fit, "Prot_1")
  res_plot_mds <- limpa::plotMDSUsingSEs(q_fit, plot = FALSE)
  dev.off()

  expect_true(is.numeric(res_plot_dpc$x))
  expect_equal(length(res_plot_prot$y), nsamples)
  expect_s4_class(res_plot_mds, "MDS")
})
