# R wrappers for Rust functions matching limpa signatures
# APAF Bioinformatics | R/wrappers.R | Approved | 2026-07-21

#' Fit DPC parameters using Rust core engine
#'
#' @param y matrix of log-intensities
#' @param dpc.start starting values for DPC parameters
#' @param dpc.slope.start starting value for beta1 if dpc.start is NULL
#' @param iterations number of iterations (ignored since Rust fits to convergence)
#' @param subset systematic subset limit
#' @param verbose logical
#' @return list matching dpcCN output
#' @importFrom limpa estimateDPCIntercept
#' @export
dpcCN <- function(y, dpc.start=NULL, dpc.slope.start=0.7, iterations=2L, subset=2000L, verbose=FALSE) {
  y <- as.matrix(y)
  npeptides <- nrow(y)
  nsamples <- ncol(y)
  if (npeptides < 3) stop("Too few rows of data")
  if (nsamples < 2) stop("Too few samples")

  # Subset if necessary (systematic subset matching limpa)
  if (npeptides > subset) {
    NMis <- rowSums(is.na(y))
    Ave <- rowMeans(y, na.rm=TRUE)
    o <- order(NMis, Ave)
    i <- round(((1:subset) - 0.5) * npeptides / subset)
    y_sub <- y[o[i], , drop=FALSE]
    npeptides_sub <- subset
  } else {
    y_sub <- y
    npeptides_sub <- npeptides
  }

  if (all(is.na(y_sub))) stop("No finite values to fit DPC model")

  if (is.null(dpc.start)) {
    beta1 <- dpc.slope.start
    beta0 <- limpa::estimateDPCIntercept(y_sub, dpc.slope=beta1)
  } else {
    beta0 <- dpc.start[1]
    beta1 <- dpc.start[2]
  }

  y_flat <- as.double(t(y_sub))
  y_flat[is.na(y_flat)] <- NaN

  # Call extendr function from fastlimpadpc
  rust_res <- rust_fit_dpc(y_flat, as.integer(npeptides_sub), as.integer(nsamples), as.double(beta0), as.double(beta1))

  # Reconstruct the output to match dpcCN exactly
  out <- list()
  out$dpc <- c(beta0 = rust_res$beta0, beta1 = rust_res$beta1)
  out$mu <- rust_res$mu
  out$sigma <- rust_res$sigma
  names(out$mu) <- rownames(y_sub)
  names(out$sigma) <- rownames(y_sub)
  out$n.detected <- rust_res$n_detected
  names(out$n.detected) <- rownames(y_sub)
  out$nsamples <- rust_res$nsamples

  if (verbose) message("dpc = ", format(out$dpc))

  return(out)
}

#' Fit detection probability curve (DPC) matching limpa::dpc
#'
#' @param y matrix of log-intensities
#' @param model model type, either "cn" or "on"
#' @param dpc.start starting values for DPC parameters
#' @param dpc.slope.start starting value for beta1 if dpc.start is NULL
#' @param iterations number of iterations
#' @param subset systematic subset limit
#' @param robust logical
#' @param verbose logical
#' @return dpc fit list object
#' @export
dpc <- function(y, model="cn", dpc.start=NULL, dpc.slope.start=0.7, iterations=2L, subset=2000L, robust=TRUE, verbose=FALSE) {
  model <- match.arg(model, c("cn", "on"))
  switch(model,
    cn = dpcCN(y=y,
      dpc.start=dpc.start,
      dpc.slope.start=dpc.slope.start,
      iterations=iterations,
      subset=subset,
      verbose=verbose),
    on = limpa::dpcON(y=y,
      dpc.start=dpc.start,
      dpc.slope.start=dpc.slope.start,
      robust=robust,
      verbose=verbose)
  )
}

#' Summarize peptide to protein log-expression using Rust core engine
#'
#' @param y matrix of peptide log-intensities
#' @param protein.id vector of protein/group IDs
#' @param sigma hyperparameter sigma
#' @param dpc DPC parameters (intercept, slope)
#' @param prior.mean prior mean for mu
#' @param prior.sd prior sd for mu
#' @param prior.logFC prior logFC
#' @param standard.errors logical
#' @param newton.polish logical
#' @param verbose logical
#' @param chunk chunk size
#' @return EList object
#' @importFrom methods new
#' @export
peptides2Proteins <- function(y, protein.id, sigma=0.5, dpc=c(-4,0.7), prior.mean=6, prior.sd=10, prior.logFC=2, standard.errors=FALSE, newton.polish=FALSE, verbose=FALSE, chunk=1000L) {
  y <- as.matrix(y)
  NRows <- nrow(y)
  nsamples <- ncol(y)

  if (anyNA(protein.id)) stop("NAs not allowed in protein.id")
  if (!identical(NRows, length(protein.id))) stop("length of protein.id must agree with row dimension of y")

  if (is.unsorted(protein.id)) {
    o <- order(protein.id)
    protein.id <- protein.id[o]
    y <- y[o, , drop=FALSE]
  }

  d <- which(!duplicated(protein.id))
  nproteins <- length(d)
  protein.id.unique <- protein.id[d]
  d_boundaries <- c(d, NRows + 1)
  protein_npeptides <- diff(d_boundaries)
  protein_start_rows <- d - 1

  if (length(sigma) == 1) {
    sigma <- rep(sigma, nproteins)
  } else {
    if (!identical(length(sigma), nproteins)) stop("Length of sigma must equal number of unique proteins")
  }

  y_flat <- as.double(t(y))
  y_flat[is.na(y_flat)] <- NaN

  # Ensure dpc parameter format
  if (hasName(dpc, "beta0") && hasName(dpc, "beta1")) {
    dpc <- c(dpc[["beta0"]], dpc[["beta1"]])
  }

  # Call extendr function from fastlimpadpc
  rust_res <- rust_peptides_to_proteins(
    y_flat,
    as.integer(nsamples),
    as.integer(protein_start_rows),
    as.integer(protein_npeptides),
    as.double(sigma),
    as.double(dpc),
    as.double(prior.mean),
    as.double(prior.sd),
    as.double(prior.logFC),
    as.logical(standard.errors),
    as.logical(newton.polish)
  )

  z <- matrix(rust_res$E, nrow = nproteins, ncol = nsamples, byrow = TRUE)
  rownames(z) <- protein.id.unique
  colnames(z) <- colnames(y)

  # Calculate nobs using lapply (avoiding imperative loops)
  nobs_list <- lapply(seq_len(nproteins), function(i.protein) {
    start <- protein_start_rows[i.protein] + 1
    end <- start + protein_npeptides[i.protein] - 1
    colSums(!is.na(y[start:end, , drop = FALSE]))
  })
  nobs <- do.call(rbind, nobs_list)
  rownames(nobs) <- protein.id.unique
  colnames(nobs) <- colnames(y)

  if (verbose) {
    message("Proteins: ", nproteins, " Peptides: ", NRows)
  }

  out <- list(E = z)
  out$genes <- data.frame(NPeptides = protein_npeptides, PropObs = rowMeans(nobs) / protein_npeptides)
  out$other$n.observations <- nobs

  if (standard.errors) {
    stderr <- matrix(rust_res$standard_error, nrow = nproteins, ncol = nsamples, byrow = TRUE)
    rownames(stderr) <- protein.id.unique
    colnames(stderr) <- colnames(y)
    out$other$standard.error <- stderr
  }

  y.protein <- new("EList", out)
  if (!is.null(attr(y, "targets"))) {
    y.protein$targets <- attr(y, "targets")
  }
  y.protein
}

#' Quantify protein expression values using DPC
#'
#' @param y matrix or EList object
#' @param ... arguments passed to methods
#' @export
dpcQuant <- function(y, ...) {
  UseMethod("dpcQuant")
}

#' @rdname dpcQuant
#' @export
dpcQuant.default <- function(y, protein.id, dpc=NULL, dpc.slope=0.8, verbose=TRUE, chunk=1000L, ...) {
  y <- as.matrix(y)
  if (missing(protein.id)) stop("Need protein ID")
  if (!identical(nrow(y), length(protein.id))) stop("length(protein.id) must match nrows(y)")
  z <- new("EList", list(E=y, genes=data.frame(Protein=protein.id)))
  dpcQuant(z, protein.id=protein.id, dpc=dpc, dpc.slope=dpc.slope, verbose=verbose, chunk=chunk, ...)
}

#' @rdname dpcQuant
#' @export
dpcQuant.EList <- function(y, protein.id="Protein.Group", dpc=NULL, dpc.slope=0.8, verbose=TRUE, chunk=1000L, ...) {
  if (is.list(dpc)) dpc <- dpc$dpc
  if (is.null(dpc)) {
    beta0 <- limpa::estimateDPCIntercept(y, dpc.slope=dpc.slope)
    if (verbose) message("DPC intercept estimated as ", formatC(beta0))
    dpc <- c(beta0=beta0, beta1=dpc.slope)
  }

  protein.id <- as.character(protein.id)
  if (identical(length(protein.id), 1L)) {
    ColName <- protein.id
    protein.id <- y$genes[[ColName]]
    if (is.null(protein.id)) stop("Column \"", ColName, "\" not found in y$genes")
  } else {
    if (!identical(nrow(y), length(protein.id))) stop("length(protein.id) must match nrows(y)")
  }

  # If all proteins have just one peptide, call dpcQuantByRow instead
  a <- anyDuplicated(protein.id)
  if (identical(a, 0L)) {
    if (verbose) message("All proteins have exactly one peptide: calling dpcImpute() instead")
    return(dpcQuantByRow(y, dpc=dpc, verbose=verbose, chunk=chunk, ...))
  }

  # Sort peptides in protein order
  o <- order(protein.id)
  protein.id <- protein.id[o]
  y <- y[o, ]

  if (verbose) message("Estimating hyperparameters ...")
  h <- limpa::dpcQuantHyperparam(y, protein.id=protein.id, dpc.slope=dpc[2], ...)
  h$prior.sd <- max(h$prior.sd, 1)
  h$prior.logFC <- max(h$prior.logFC, 1)

  if (verbose) message("Quantifying proteins ...")
  y.protein <- peptides2Proteins(y$E,
                                  protein.id = protein.id,
                                  dpc = dpc,
                                  sigma = h$sigma,
                                  prior.mean = h$prior.mean,
                                  prior.sd = h$prior.sd,
                                  prior.logFC = h$prior.logFC,
                                  standard.errors = TRUE,
                                  verbose = verbose,
                                  chunk = chunk)

  # Add back original annotation
  d <- !duplicated(protein.id)
  if (!is.null(y$genes)) {
    extra_anno <- which(!(colnames(y$genes) %in% colnames(y.protein$genes)))
    genes <- y$genes[, extra_anno, drop = FALSE]
    dup_protein.id <- duplicated(protein.id)
    kp_cols <- vapply(seq_len(ncol(genes)), function(ii) {
      dup_ii <- duplicated(genes[, ii])
      all(dup_ii[dup_protein.id])
    }, logical(1L))
    genes <- genes[d, kp_cols, drop = FALSE]
    row.names(genes) <- row.names(y.protein)
    y.protein$genes <- data.frame(genes, y.protein$genes)
  }
  y.protein$targets <- y$targets
  y.protein$dpc <- dpc
  y.protein
}

#' Quantify protein expression by row (single-peptide protein groups)
#'
#' @param y matrix or EList object
#' @param ... arguments passed to methods
#' @export
dpcQuantByRow <- function(y, ...) {
  UseMethod("dpcQuantByRow")
}

#' @rdname dpcQuantByRow
#' @export
dpcQuantByRow.default <- function(y, dpc=NULL, dpc.slope=0.8, verbose=TRUE, chunk=1000L, ...) {
  y <- as.matrix(y)
  z <- new("EList", list(E=y))
  dpcQuantByRow(z, dpc=dpc, dpc.slope=dpc.slope, verbose=verbose, chunk=chunk, ...)
}

#' @rdname dpcQuantByRow
#' @export
dpcQuantByRow.EList <- function(y, dpc=NULL, dpc.slope=0.8, verbose=TRUE, chunk=1000L, ...) {
  if (is.list(dpc)) dpc <- dpc$dpc
  if (is.null(dpc)) {
    beta0 <- limpa::estimateDPCIntercept(y, dpc.slope=dpc.slope)
    if (verbose) message("DPC intercept estimated as ", formatC(beta0))
    dpc <- c(beta0=beta0, beta1=dpc.slope)
  }

  if (verbose) message("Estimating hyperparameters ...")
  h <- limpa::dpcImputeHyperparam(y, dpc.slope=dpc[2], ...)

  if (verbose) message("Imputing peptides ...")
  protein.id <- seq_len(nrow(y))
  y.protein <- peptides2Proteins(y,
                                  protein.id = protein.id,
                                  dpc = dpc,
                                  sigma = 0.01,
                                  prior.mean = h$prior.mean,
                                  prior.sd = h$prior.sd,
                                  prior.logFC = h$prior.logFC,
                                  standard.errors = TRUE,
                                  verbose = verbose,
                                  chunk = chunk)

  if (!is.null(y$genes)) y.protein$genes <- data.frame(y$genes, y.protein$genes)

  rownames(y.protein) <- rownames(y)
  y.protein$targets <- y$targets
  y.protein$dpc <- dpc
  y.protein
}

#' Deprecated alias for dpcQuantByRow
#'
#' @param ... arguments passed to dpcQuantByRow
#' @export
dpcImpute <- function(...) {
  dpcQuantByRow(...)
}
