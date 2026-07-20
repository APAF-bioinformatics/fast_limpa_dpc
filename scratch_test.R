library(fastlimpadpc)
library(limpa)

set.seed(42)
nsamples <- 6
npeptides <- 100
y <- matrix(rnorm(npeptides * nsamples, mean=20, sd=3), npeptides, nsamples)
y[sample(seq_along(y), 50)] <- NA
rownames(y) <- paste0("Pep_", 1:npeptides)
colnames(y) <- paste0("Sample_", 1:nsamples)

fit_r <- limpa::dpcCN(y, dpc.start = NULL, subset = 100, verbose = FALSE)
fit_rust <- fastlimpadpc::dpcCN(y, dpc.start = NULL, subset = 100, verbose = FALSE)

print("--- Names for R fit_r ---")
print(head(names(fit_r$mu)))
print(head(names(fit_r$sigma)))

print("--- Names for Rust fit_rust ---")
print(head(names(fit_rust$mu)))
print(head(names(fit_rust$sigma)))
