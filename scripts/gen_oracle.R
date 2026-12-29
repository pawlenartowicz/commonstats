#!/usr/bin/env Rscript
# Layer-2 cross-check engine: the scipy+R recompute leg of the three-source gate.
# Reads a job manifest written by gen_oracle.py, computes each quantity once with
# base R `stats`, writes the values back as JSON. One batch invocation per run —
# never called per value, and never a test-time dependency.
#
#   Rscript gen_oracle.R <manifest.json> <out.json>
#
# Manifest: a JSON array of {"func": <name>, "args": [<f64>...]}. Output: a JSON
# array of values in the same order (non-finite / errored → null).
#
# Convention note: every `func` here must mirror the matched parameterization in
# gen_oracle.py.

# Alternative codes of the htest_fits area: 0 less, 1 greater, 2 two-sided.
ALT <- c("less", "greater", "two.sided")

lmfit <- function(a, k) {
  n <- a[1]; p <- a[2]; e <- a[seq_len(k) + 2]
  y <- a[(3 + k):(2 + k + n)]; X <- matrix(a[(3 + k + n):(2 + k + n + n * p)], n, p)
  list(fit = lm(y ~ 0 + X), X = X, y = y, e = e)
}

# As lmfit, for a logistic regression. The second fit starts at the first one's
# solution: a glm object keeps the weights of the step before the last, which
# moves the score z by up to 2e-7.
logitfit <- function(a, k) {
  f <- lmfit(a, k); X <- f$X; y <- f$y
  ctl <- glm.control(epsilon = 1e-14, maxit = 100)
  m <- glm(y ~ 0 + X, family = binomial, control = ctl)
  list(fit = glm(y ~ 0 + X, family = binomial, control = ctl, start = coef(m)), e = f$e)
}

dispatch <- function(func, a) {
  switch(func,
    # logsumexp: stable log-sum-exp over all args (no separate base R fn; manual stable).
    "logsumexp"  = { m <- max(a); if (!is.finite(m)) NA_real_ else m + log(sum(exp(a - m))) },

    "pnorm"    = pnorm(a[1], a[2], a[3]),

    # --- descriptives area. Each unary function receives the data vector as all args.
    # Binary functions (cov/pearson) receive [n, x1…xn, y1…yn] and split at index n.
    # R has no built-in skewness/kurtosis; those two are scipy-only (R n/a).
    "desc_mean"    = mean(a),
    "desc_var"     = var(a),     # sample, ddof=1
    "desc_sd"      = sd(a),      # sample, ddof=1
    "desc_median"  = median(a),
    "desc_quantile" = quantile(a[-1], a[1], type = 7, names = FALSE),
    "desc_cov"     = { n <- as.integer(a[1]); cov(a[2:(n+1)], a[(n+2):(2*n+1)]) },
    "desc_pearson" = { n <- as.integer(a[1]); cor(a[2:(n+1)], a[(n+2):(2*n+1)]) },

    # --- transform area ---
    # qnorm: standard-normal quantile function (for normal_scores cross-check).
    "qnorm"    = qnorm(a[1]),

    # rank_avg/min/max: base R rank() for scalar cross-check. Args carry the whole
    # data vector plus a trailing 0-based target index, since _run_r returns one
    # scalar per job. R base has no dense/ordinal — those are R n/a in gen_oracle.py.
    "rank_avg" = rank(a[-length(a)], ties.method = "average")[a[length(a)] + 1],
    "rank_min" = rank(a[-length(a)], ties.method = "min")[a[length(a)] + 1],
    "rank_max" = rank(a[-length(a)], ties.method = "max")[a[length(a)] + 1],

    # --- density area ---
    # kde_manual: exact Gaussian KDE sum (NOT density(), which is FFT-binned).
    # Args: [x_eval, h, data_1, ..., data_n]. One job per grid point.
    "kde_manual" = {
      x_eval <- a[1]; h <- a[2]; data_pts <- a[-(1:2)]; n <- length(data_pts)
      sum(dnorm((x_eval - data_pts) / h)) / (n * h)
    },

    # --- htest area. Vector payloads are length-tagged because _run_r returns one
    # scalar per job; one job per component. Two-sample layout: [na, nb, x..., y...].
    "ttest_one_t"      = { mu<-a[1]; x<-a[-1]; unname(t.test(x, mu=mu)$statistic) },
    "ttest_one_p"      = { mu<-a[1]; x<-a[-1]; t.test(x, mu=mu)$p.value },
    "ttest_student_t"  = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; unname(t.test(x,y,var.equal=TRUE)$statistic) },
    "ttest_student_p"  = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; t.test(x,y,var.equal=TRUE)$p.value },
    "ttest_welch_t"    = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; unname(t.test(x,y,var.equal=FALSE)$statistic) },
    "ttest_welch_p"    = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; t.test(x,y,var.equal=FALSE)$p.value },
    "ttest_welch_df"   = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; unname(t.test(x,y,var.equal=FALSE)$parameter) },
    "ttest_welch_cilo" = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; t.test(x,y,var.equal=FALSE)$conf.int[1] },
    "ttest_welch_cihi" = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; t.test(x,y,var.equal=FALSE)$conf.int[2] },
    "ttest_one_cilo"   = { mu<-a[1]; x<-a[-1]; t.test(x, mu=mu)$conf.int[1] },
    "ttest_one_cihi"   = { mu<-a[1]; x<-a[-1]; t.test(x, mu=mu)$conf.int[2] },
    "ttest_student_cilo" = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; t.test(x,y,var.equal=TRUE)$conf.int[1] },
    "ttest_student_cihi" = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; t.test(x,y,var.equal=TRUE)$conf.int[2] },
    "ttest_paired_cilo"  = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; t.test(x,y,paired=TRUE)$conf.int[1] },
    "ttest_paired_cihi"  = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; t.test(x,y,paired=TRUE)$conf.int[2] },
    "ttest_paired_t"   = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; unname(t.test(x,y,paired=TRUE)$statistic) },
    "ttest_paired_p"   = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; t.test(x,y,paired=TRUE)$p.value },
    "anova_f"          = { ng<-a[1]; sizes<-a[2:(1+ng)]; vals<-a[(2+ng):length(a)]; g<-factor(rep(seq_len(ng), sizes)); unname(oneway.test(vals~g, var.equal=TRUE)$statistic) },
    "anova_p"          = { ng<-a[1]; sizes<-a[2:(1+ng)]; vals<-a[(2+ng):length(a)]; g<-factor(rep(seq_len(ng), sizes)); oneway.test(vals~g, var.equal=TRUE)$p.value },
    "anova_eta2"       = { ng<-a[1]; sizes<-a[2:(1+ng)]; vals<-a[(2+ng):length(a)]; g<-factor(rep(seq_len(ng), sizes)); ss<-summary(aov(vals~g))[[1]][["Sum Sq"]]; ss[1]/sum(ss) },
    "chisq_gof_chi2"   = { k<-a[1]; obs<-a[2:(1+k)]; exp<-a[(2+k):(1+2*k)]; unname(chisq.test(obs, p=exp/sum(exp))$statistic) },
    "chisq_gof_p"      = { k<-a[1]; obs<-a[2:(1+k)]; exp<-a[(2+k):(1+2*k)]; chisq.test(obs, p=exp/sum(exp))$p.value },
    "chisq_ind_chi2"   = { nr<-a[1]; nc<-a[2]; m<-matrix(a[3:length(a)], nrow=nr, byrow=TRUE); unname(chisq.test(m, correct=FALSE)$statistic) },
    "chisq_ind_p"      = { nr<-a[1]; nc<-a[2]; m<-matrix(a[3:length(a)], nrow=nr, byrow=TRUE); chisq.test(m, correct=FALSE)$p.value },
    "cor_r"            = { n<-a[1]; x<-a[2:(1+n)]; y<-a[(2+n):(1+2*n)]; unname(cor.test(x,y,method="pearson")$estimate) },
    "cor_t"            = { n<-a[1]; x<-a[2:(1+n)]; y<-a[(2+n):(1+2*n)]; unname(cor.test(x,y,method="pearson")$statistic) },
    "cor_p"            = { n<-a[1]; x<-a[2:(1+n)]; y<-a[(2+n):(1+2*n)]; cor.test(x,y,method="pearson")$p.value },
    "vartest_f"        = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; unname(var.test(x,y)$statistic) },
    "vartest_p"        = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; var.test(x,y)$p.value },
    # --- htest_fits area: one-sided p-values, the exact binomial test and the
    # effect sizes of the fit types. a[1] codes the alternative (ALT below).
    # Two-sample layout after the leading args: [na, nb, x..., y...].
    "ttest_one_alt"    = { x<-a[-(1:2)]; t.test(x, mu=a[2], alternative=ALT[a[1]+1])$p.value },
    "ttest_two_alt"    = { na<-a[3]; nb<-a[4]; x<-a[5:(4+na)]; y<-a[(5+na):(4+na+nb)]; t.test(x, y, var.equal=(a[2]==1), alternative=ALT[a[1]+1])$p.value },
    "ttest_paired_alt" = { na<-a[2]; nb<-a[3]; x<-a[4:(3+na)]; y<-a[(4+na):(3+na+nb)]; t.test(x, y, paired=TRUE, alternative=ALT[a[1]+1])$p.value },
    "vartest_alt"      = { na<-a[2]; nb<-a[3]; x<-a[4:(3+na)]; y<-a[(4+na):(3+na+nb)]; var.test(x, y, alternative=ALT[a[1]+1])$p.value },
    "cor_alt"          = { n<-a[2]; x<-a[3:(2+n)]; y<-a[(3+n):(2+2*n)]; cor.test(x, y, method="pearson", alternative=ALT[a[1]+1])$p.value },
    # [alt, x, n, p0]
    # Two-sided: twice the smaller tail, not binom.test's sum over the less likely outcomes.
    "binom_alt"        = { one <- function(k) binom.test(a[2], a[3], a[4], alternative=ALT[k])$p.value; if (a[1] < 2) one(a[1]+1) else min(1, 2*min(one(1), one(2))) },
    # [alt, x, n, p0, correct]
    "prop_alt"         = suppressWarnings(prop.test(a[2], a[3], p=a[4], alternative=ALT[a[1]+1], correct=a[5]==1))$p.value,
    # [end (1 lower, 2 upper), x, n, level]. The interval does not use p; at p = x/n
    # binom.test skips the two-sided p-value, a vector of n/2 masses.
    "binom_ci"         = binom.test(a[2], a[3], a[2]/a[3], conf.level=a[4])$conf.int[a[1]],
    # [end (1 lower, 2 upper), x, n, level, correct]: the Wilson score interval. prop.test
    # shrinks the correction where x is within 1/2 of n*p, so p is set far from x/n.
    "wilson_ci"        = suppressWarnings(prop.test(a[2], a[3], p=if (a[2]/a[3] < 0.5) 0.999 else 0.001, conf.level=a[4], correct=a[5]==1))$conf.int[a[1]],
    # effectsize package: hedges_g with the exact J, glass_delta unadjusted (sd of y).
    "es_hedges_one"    = { effectsize::hedges_g(a[-1], mu=a[1], verbose=FALSE)$Hedges_g },
    "es_hedges_paired" = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; effectsize::hedges_g(x, y, paired=TRUE, verbose=FALSE)$Hedges_g },
    "es_hedges_two"    = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; effectsize::hedges_g(x, y, pooled_sd=TRUE, verbose=FALSE)$Hedges_g },
    "es_glass_two"     = { na<-a[1]; nb<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):(2+na+nb)]; effectsize::glass_delta(x, y, adjust=FALSE, verbose=FALSE)$Glass_delta },
    "es_omega"         = { ng<-a[1]; sizes<-a[2:(1+ng)]; vals<-a[(2+ng):length(a)]; g<-factor(rep(seq_len(ng), sizes)); effectsize::omega_squared(aov(vals~g), partial=FALSE, verbose=FALSE)$Omega2 },
    "es_cohens_w"      = { k<-a[1]; obs<-a[2:(1+k)]; exp<-a[(2+k):(1+2*k)]; effectsize::cohens_w(obs, p=exp/sum(exp), verbose=FALSE)$Cohens_w },
    # --- linalg / htest_ols areas: lm(y ~ 0 + X) on a given design, no term
    # added. Args: [n, p, e_1..e_k, y (n), X (n*p, column-major)], with k extra
    # arguments per func; `lmfit` reads them.
    "lm_coef"          = { f <- lmfit(a, 1); coef(f$fit)[f$e[1]] },
    "lm_se"            = { f <- lmfit(a, 1); summary(f$fit)$coefficients[f$e[1], 2] },
    "lm_t"             = { f <- lmfit(a, 1); summary(f$fit)$coefficients[f$e[1], 3] },
    "lm_p"             = { f <- lmfit(a, 1); summary(f$fit)$coefficients[f$e[1], 4] },
    # [j, alt]: one-sided p of t_j, alt as ALT (1 less, 2 greater).
    "lm_p_alt"         = { f <- lmfit(a, 2); t <- summary(f$fit)$coefficients[f$e[1], 3]; pt(t, f$fit$df.residual, lower.tail = f$e[2] == 1) },
    # R² with the intercept as R's own term when X has a constant column
    # (centred), else of y ~ 0 + X (uncentred).
    "lm_r2"            = { f <- lmfit(a, 0); y <- f$y; k <- apply(f$X, 2, function(c) all(c == c[1])); W <- f$X[, !k, drop = FALSE]
                           summary(if (any(k)) lm(y ~ W) else f$fit)$r.squared },
    # [j, level, 1 lower | 2 upper]
    "lm_ci"            = { f <- lmfit(a, 3); confint(f$fit, level = f$e[2])[f$e[1], f$e[3]] },
    # [mask (p), 1 F | 2 p]: partial F of the columns with mask 1.
    "lm_partial_f"     = { f <- lmfit(a, a[2] + 1); m <- f$e[1:a[2]]; y <- f$y; X <- f$X; Z <- X[, m == 0, drop = FALSE]; av <- anova(lm(y ~ 0 + Z), lm(y ~ 0 + X)); if (f$e[a[2] + 1] == 1) av$F[2] else av$`Pr(>F)`[2] },
    # --- htest_logistic area: args as lmfit, y of 0 and 1. [j], [i] and the n
    # entries of the added column.
    "logit_coef"       = { f <- logitfit(a, 1); coef(f$fit)[f$e[1]] },
    "logit_mu"         = { f <- logitfit(a, 1); fitted(f$fit)[f$e[1]] },
    "logit_z"          = { f <- logitfit(a, a[1]); statmod::glm.scoretest(f$fit, f$e) },
    # --- htest_rank area. [alt, nA, a..., b...] and [nA, a..., b...].
    "wilcox_stat"      = { na<-a[1]; x<-a[2:(1+na)]; y<-a[(2+na):length(a)]; unname(wilcox.test(x, y)$statistic) },
    "wilcox_alt"       = { na<-a[3]; x<-a[4:(3+na)]; y<-a[(4+na):length(a)]; wilcox.test(x, y, alternative=ALT[a[1]+1], exact=a[2]==1)$p.value },
    # htest_signedrank area: [alt, d...].
    "signed_rank"      = wilcox.test(a[-1], alternative=ALT[a[1]+1], exact=TRUE)$p.value,
    # Brunner-Munzel: R is called with (b, a), so its estimate is this crate's
    # p_hat. R's less/greater are this crate's greater/less (statistic sign).
    "bm_alt"           = { na<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):length(a)]; brunnermunzel::brunnermunzel.test(y, x, alternative=ALT[a[1]+1])$p.value },
    "bm_ci_lo"         = { na<-a[1]; x<-a[2:(1+na)]; y<-a[(2+na):length(a)]; brunnermunzel::brunnermunzel.test(y, x, alpha=0.05)$conf.int[1] },
    "bm_ci_hi"         = { na<-a[1]; x<-a[2:(1+na)]; y<-a[(2+na):length(a)]; brunnermunzel::brunnermunzel.test(y, x, alpha=0.05)$conf.int[2] },
    # Two-sample KS: [alt, nA, a..., b...], the p-value with [exact 0/1] after alt;
    # R's sides are this crate's.
    "ks2_stat"         = { na<-a[2]; x<-a[3:(2+na)]; y<-a[(3+na):length(a)]; unname(suppressWarnings(ks.test(x, y, alternative=ALT[a[1]+1]))$statistic) },
    "ks2_alt"          = { na<-a[3]; x<-a[4:(3+na)]; y<-a[(4+na):length(a)]; suppressWarnings(ks.test(x, y, alternative=ALT[a[1]+1], exact=a[2]==1))$p.value },
    # [alt, 0 for D or 1 for the exact p, k, A counts of the k levels, B counts].
    "ks2_steps"        = { x<-a[5]*(seq_len(a[3])-1); y<-a[6]*(seq_len(a[4])-1)+0.5+a[7]; r<-ks.test(x, y, alternative=ALT[a[1]+1], exact=a[2]==1); if (a[2]==1) r$p.value else unname(r$statistic) },
    "ks2_counts"       = { k<-a[3]; n<-a[-(1:3)]; r<-suppressWarnings(ks.test(rep(1:k, n[1:k]), rep(1:k, n[(k+1):(2*k)]), alternative=ALT[a[1]+1], exact=a[2]==1)); if (a[2]==1) r$p.value else unname(r$statistic) },
    # --- htest_rankcor area. [k, 0, x..., y...] the estimate and
    # [k, 1, alt, exact 0/1, x..., y...] the p, k = 1 Spearman, 2 Kendall, no
    # continuity correction. [S, n]: exact P(sum of squared rank differences ≤ S).
    "rankcor"          = {
      kind <- c("spearman", "kendall")[a[1]]
      v <- if (a[2] == 0) a[-(1:2)] else a[-(1:4)]
      n <- length(v) / 2; x <- v[1:n]; y <- v[(n + 1):(2 * n)]
      if (a[2] == 0) cor(x, y, method = kind)
      else suppressWarnings(cor.test(x, y, method = kind, alternative = ALT[a[3] + 1], exact = a[4] == 1))$p.value
    },
    "spearman_exact"   = pspearman::pspearman(a[1], a[2], approximation = "exact"),
    # Fisher's exact test of the 2×2 table [[a, b], [c, d]]: [alt, a, b, c, d]
    # or [a, b, c, d]; the CI at level 0.95, two-sided. The two-sided p is twice the
    # smaller tail, not fisher.test's sum over the less likely outcomes.
    "fisher_alt"       = { one <- function(k) fisher.test(matrix(a[2:5], 2, byrow = TRUE), alternative = ALT[k])$p.value; if (a[1] < 2) one(a[1] + 1) else min(1, 2 * min(one(1), one(2))) },
    "fisher_or"        = unname(fisher.test(matrix(a, 2, byrow = TRUE))$estimate),
    "fisher_ci_lo"     = fisher.test(matrix(a, 2, byrow = TRUE))$conf.int[1],
    "fisher_ci_hi"     = fisher.test(matrix(a, 2, byrow = TRUE))$conf.int[2],
    # The χ² tests of a 2×2 table: [correct, alt, a, b, c, d].
    "table2_chi2"      = suppressWarnings(chisq.test(matrix(a[3:6], 2, byrow = TRUE), correct = a[1] == 1))$statistic[[1]],
    "table2_p"         = if (ALT[a[2] + 1] == "two.sided") suppressWarnings(chisq.test(matrix(a[3:6], 2, byrow = TRUE), correct = a[1] == 1))$p.value
      else suppressWarnings(prop.test(c(a[3], a[5]), c(a[3] + a[4], a[5] + a[6]), alternative = ALT[a[2] + 1], correct = a[1] == 1))$p.value,
    "p_superiority"    = { na<-a[1]; x<-a[2:(1+na)]; y<-a[(2+na):length(a)]; effectsize::p_superiority(x, y, parametric=FALSE)$p_superiority },
    "rank_biserial"    = { na<-a[1]; x<-a[2:(1+na)]; y<-a[(2+na):length(a)]; effectsize::rank_biserial(x, y)$r_rank_biserial },
    # --- multi area. Args: [i, p_1..p_m]; the i-th BH-adjusted p. ---
    "p_adjust_bh"      = p.adjust(a[-1], "BH")[a[1]],
    # --- transform area: quantile normalization with missing values ---
    # Bioconductor preprocessCore::normalize.quantiles (missing-at-random path,
    # qnorm.c determine_target/using_target). Not a base-R package: optional;
    # absent, the job errors to null and the gate skips it. One job per cell.
    # Args: [nr, nc, i, j, mask (nr*nc, 1 = NA), vals (nr*nc)], column-major.
    "qn_ppc" = {
      nr <- a[1]; nc <- a[2]; k <- nr * nc
      mask <- a[5:(4 + k)]; v <- a[(5 + k):(4 + 2 * k)]; v[mask == 1] <- NA
      preprocessCore::normalize.quantiles(matrix(v, nr, nc))[a[3], a[4]]
    },
    stop(paste("gen_oracle.R: unknown func", func))
  )
}

argv <- commandArgs(trailingOnly = TRUE)
if (length(argv) != 2) stop("usage: gen_oracle.R <manifest.json> <out.json>")
manifest_path <- argv[1]; out_path <- argv[2]

# simplifyVector=FALSE keeps each job a plain list (no data.frame coercion of the
# ragged args column), so 1/2/3-arg quantities coexist in one manifest.
jobs <- jsonlite::fromJSON(manifest_path, simplifyVector = FALSE)

vals <- vapply(jobs, function(j) {
  v <- tryCatch(dispatch(j$func, as.numeric(unlist(j$args))),
                error = function(e) NA_real_)
  if (length(v) != 1 || !is.finite(v)) NA_real_ else as.numeric(v)
}, numeric(1))

# digits=NA → full 17-sig-digit round-trippable output; NA → JSON null.
writeLines(jsonlite::toJSON(vals, digits = NA, na = "null"), out_path)
cat(sprintf("gen_oracle.R: wrote %d values to %s\n", length(vals), out_path))
