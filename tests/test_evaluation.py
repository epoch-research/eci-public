"""
Tests for the Bayesian fit's evaluation suite.

Run on the same synthetic data as the fit tests, so the model is correctly
specified: the diagnostics should come back clean, which is what makes them
worth trusting when a real fit comes back dirty.
"""

import numpy as np
import pandas as pd
import pytensor.tensor as pt
import pytest
from scipy import stats

pytest.importorskip("pymc", reason="PyMC is required; reinstall with pip install -e .")

from eci.bayesian import fit_bayesian_eci  # noqa: E402
from eci.censoring import DEFAULT_CENSOR, log_beta_cdf, log_beta_lower_tail  # noqa: E402
from eci.evaluation import (  # noqa: E402
    _crps,
    _thin,
    compare_predictive_scores,
    evaluate_fit,
    loo_diagnostics,
    ppc_statistics,
    predictive_scores,
    save_evaluation,
    summarise_evaluation,
)

from .test_bayesian import ANCHOR_HIGH, ANCHOR_LOW, N_BENCHMARKS, SAMPLING, truth  # noqa: F401


@pytest.fixture(scope="module")
def fitted(truth):
    """Fit with the evaluation suite switched on, once, for the whole module."""
    _, _, draws = fit_bayesian_eci(truth["df"], evaluate=True, **SAMPLING)
    return draws, truth["df"]


@pytest.fixture(scope="module")
def evaluated(fitted):
    draws, df = fitted
    return draws["evaluation"], df


class TestEvaluationWiring:
    """The evaluate flag has to produce the groups the suite needs."""

    def test_evaluate_populates_the_trace(self, evaluated):
        results, _ = evaluated
        assert set(results) == {
            "sampler_summary", "sampler_parameters", "accuracy", "loo_summary",
            "loo_observations", "ppc", "calibration", "pit", "forest", "qq", "metrics",
        }

    def test_fit_without_evaluate_has_no_evaluation(self, truth):
        _, _, draws = fit_bayesian_eci(truth["df"], **SAMPLING)
        assert "evaluation" not in draws
        assert "log_likelihood" not in draws["trace"]

    def test_evaluate_fit_needs_the_extra_groups(self, truth):
        """Calling the suite on a plain trace says what is missing."""
        _, _, draws = fit_bayesian_eci(truth["df"], **SAMPLING)
        with pytest.raises(ValueError, match="log_likelihood"):
            evaluate_fit(draws["trace"], truth["df"])


class TestCensoredScoring:
    def test_censored_rows_are_counted(self, evaluated):
        results, df = evaluated
        metrics = results["metrics"].set_index("metric")["value"]
        y = df["performance"]
        assert metrics["n_obs_censored_low"] == (y <= DEFAULT_CENSOR[0]).sum() > 0
        assert metrics["n_obs_censored_high"] == (y >= DEFAULT_CENSOR[1]).sum() > 0
        assert "rmse_uncensored" in metrics

    def test_pit_covers_exactly_the_uncensored_rows(self, evaluated):
        results, df = evaluated
        pit = results["pit"]
        y = pit["performance"]
        inside = (y > DEFAULT_CENSOR[0]) & (y < DEFAULT_CENSOR[1])
        assert pit.loc[~inside, ["pit", "pit_loo"]].isna().all().all()
        assert pit.loc[inside, ["pit", "pit_loo"]].notna().all().all()
        overall = results["calibration"].set_index("benchmark").loc["OVERALL"]
        assert overall["n_pit"] == inside.sum()

    def test_censored_shares_match_the_model(self, evaluated):
        """On data drawn from the model, as many rows land on each bound as
        the model expects."""
        results, df = evaluated
        overall = results["calibration"].set_index("benchmark").loc["OVERALL"]
        y = df["performance"]
        assert overall["censored_low"] == (y <= DEFAULT_CENSOR[0]).sum()
        for side in ("low", "high"):
            assert abs(overall[f"censored_{side}_z_loo"]) < 3
            assert overall[f"censored_{side}_expected_loo"] > 0

    def test_clipped_fit_still_evaluates(self, truth):
        _, _, draws = fit_bayesian_eci(truth["df"], censor=None, evaluate=True, **SAMPLING)
        metrics = draws["evaluation"]["metrics"].set_index("metric")
        assert "n_obs_clipped" in metrics.index
        assert "ppp_frac_below_0.05" in metrics.index


class TestSamplerDiagnostics:
    def test_summary_is_one_row_with_the_headline_numbers(self, evaluated):
        results, _ = evaluated
        summary = results["sampler_summary"]
        assert len(summary) == 1
        assert {"divergences", "max_r_hat", "min_ess_bulk", "min_ess_tail",
                "min_bfmi"} <= set(summary.columns)

    def test_parameters_are_ranked_worst_r_hat_first(self, evaluated):
        results, _ = evaluated
        r_hat = results["sampler_parameters"]["r_hat"]
        assert r_hat.is_monotonic_decreasing
        assert (results["sampler_parameters"]["ess_bulk"] > 0).all()

    def test_a_correctly_specified_fit_converges(self, evaluated):
        """The data came from this very model, so nothing should be wrong."""
        results, _ = evaluated
        summary = results["sampler_summary"].iloc[0]
        assert summary["max_r_hat"] < 1.05
        assert summary["divergence_rate"] < 0.05
        assert summary["min_bfmi"] > 0.2



class TestMetricsTable:
    def test_every_section_is_present(self, evaluated):
        results, df = evaluated
        metrics = results["metrics"].set_index("metric")["value"]
        assert set(results["metrics"]["section"]) == {
            "data", "sampling", "accuracy", "loo", "calibration",
            "ppc_pooled", "ppc_per_benchmark",
        }
        assert metrics["n_obs"] == len(df)
        assert metrics["n_benchmarks"] == N_BENCHMARKS

    def test_metric_names_are_unique(self, evaluated):
        """The name is the lookup key, so a collision silently turns a scalar
        into a Series for every caller."""
        results, _ = evaluated
        metrics = results["metrics"]["metric"]
        assert not metrics.duplicated().any(), list(metrics[metrics.duplicated()])

    def test_headline_errors_are_plausible(self, evaluated):
        """MAE cannot exceed RMSE, and the in-sample fit cannot beat
        leave-one-out."""
        results, _ = evaluated
        metrics = results["metrics"].set_index("metric")["value"]
        assert metrics["mae"] <= metrics["rmse"] + 1e-12
        assert metrics["rmse"] <= metrics["rmse_loo"] + 1e-9
        assert 0 < metrics["rmse"] < 0.5
        assert abs(metrics["bias"]) < 0.05


class TestAccuracy:
    def test_one_row_per_benchmark_no_pooled_row(self, evaluated):
        """The per-benchmark table carries no OVERALL row: the pooled numbers
        live in the metrics table."""
        results, _ = evaluated
        accuracy = results["accuracy"]
        assert len(accuracy) == N_BENCHMARKS
        assert "OVERALL" not in set(accuracy["benchmark"])

    def test_reports_the_ratio_not_raw_rmse(self, evaluated):
        """Raw per-benchmark RMSE is a restatement of sigma, so it is not
        reported; the ratio against the model's own predicted SD is."""
        results, _ = evaluated
        accuracy = results["accuracy"]
        assert "rmse" not in accuracy.columns
        assert {"predicted_sd", "rmse_ratio", "bias"} <= set(accuracy.columns)
        assert (accuracy["predicted_sd"] > 0).all()
        assert (accuracy["rmse_ratio"] > 0).all()
        assert accuracy["rmse_ratio"].is_monotonic_decreasing

    def test_ratio_is_near_one_when_the_model_is_right(self, evaluated):
        """The data are Beta draws with the model's own noise, so each
        benchmark should scatter about as much as the model claims."""
        results, _ = evaluated
        ratio = results["accuracy"]["rmse_ratio"]
        assert 0.5 < ratio.median() < 1.5


class TestLoo:
    def test_summary_counts_every_observation_into_a_pareto_band(self, evaluated):
        results, df = evaluated
        summary = results["loo_summary"].iloc[0]
        bands = ["pareto_k_good", "pareto_k_ok", "pareto_k_bad", "pareto_k_very_bad"]
        assert sum(int(summary[b]) for b in bands) == len(df)
        assert summary["n_obs"] == len(df)

    def test_pointwise_table_is_ranked_by_pareto_k(self, evaluated):
        results, df = evaluated
        observations = results["loo_observations"]
        assert len(observations) == len(df)
        assert observations["pareto_k"].is_monotonic_decreasing
        assert {"Model", "benchmark", "performance", "elpd_i"} <= set(observations.columns)

    def test_well_specified_fit_has_reliable_importance_sampling(self, evaluated):
        results, df = evaluated
        summary = results["loo_summary"].iloc[0]
        assert summary["pareto_k_very_bad"] / len(df) < 0.05


class TestPosteriorPredictiveChecks:
    def test_every_statistic_is_checked_for_every_benchmark(self, evaluated):
        results, _ = evaluated
        ppc = results["ppc"]
        statistics = ppc_statistics(DEFAULT_CENSOR)
        assert set(ppc["statistic"]) == set(statistics)
        assert len(ppc) == (N_BENCHMARKS + 1) * len(statistics)
        assert ppc["ppp"].between(0, 1).all()

    def test_tail_shares_are_kept_while_the_bounds_leave_them_visible(self):
        assert "frac_below_0.05" not in ppc_statistics(DEFAULT_CENSOR)
        assert {"frac_below_0.05", "frac_above_0.95"} <= set(ppc_statistics((0.01, 0.99)))

    def test_spread_is_reproduced_when_the_model_is_right(self, evaluated):
        """The data are Beta draws around the curve, so each benchmark's
        spread should be reproduced. Checked per benchmark: pooled across
        benchmarks the statistic measures the spread of the fitted curve,
        which partial pooling shrinks, and runs low even for a correct fit.
        """
        results, _ = evaluated
        ppc = results["ppc"]
        per_benchmark = ppc[ppc["benchmark"] != "OVERALL"]
        for statistic in ("variance", "iqr"):
            values = per_benchmark.loc[per_benchmark["statistic"] == statistic, "ppp"]
            assert 0.15 < values.median() < 0.85
            assert ((values < 0.05) | (values > 0.95)).mean() < 0.35

    def test_pooled_mean_is_reproduced(self, evaluated):
        results, _ = evaluated
        ppc = results["ppc"]
        overall = ppc[ppc["benchmark"] == "OVERALL"].set_index("statistic")["ppp"]
        assert 0.02 < overall["mean"] < 0.98


class TestCalibration:
    def test_pit_is_a_probability_per_observation(self, evaluated):
        results, df = evaluated
        pit = results["pit"]
        assert len(pit) == len(df)
        assert pit["pit"].dropna().between(0, 1).all()
        assert pit["pit_loo"].dropna().between(0, 1).all()

    def test_loo_pit_is_not_the_in_sample_pit(self, evaluated):
        """The LOO weights have to reach the PIT: identical columns would mean
        the weighting silently fell back to the plain mean."""
        results, _ = evaluated
        pit = results["pit"]
        assert not np.allclose(pit["pit"], pit["pit_loo"], equal_nan=True)

    def test_loo_coverage_is_close_to_nominal(self, evaluated):
        results, _ = evaluated
        overall = results["calibration"]
        overall = overall[overall["benchmark"] == "OVERALL"].iloc[0]
        assert abs(overall["coverage_0.9_loo"] - 0.90) < 0.07
        assert abs(overall["coverage_0.5_loo"] - 0.50) < 0.12
        assert abs(overall["mean_pit_loo"] - 0.5) < 0.07

    def test_coverage_is_close_to_nominal(self, evaluated):
        """The intervals should be the width they claim; this is the check
        that would catch an over-confident posterior."""
        results, _ = evaluated
        overall = results["calibration"]
        overall = overall[overall["benchmark"] == "OVERALL"].iloc[0]
        assert abs(overall["coverage_0.9"] - 0.90) < 0.07
        assert abs(overall["coverage_0.5"] - 0.50) < 0.12
        assert abs(overall["mean_pit"] - 0.5) < 0.07

    def test_qq_arrays_line_up(self, evaluated):
        results, df = evaluated
        qq = results["qq"]
        n_pit = results["calibration"].set_index("benchmark").loc["OVERALL", "n_pit"]
        assert len(qq["pit_sorted"]) == len(qq["pit_uniform"]) == n_pit
        assert np.all(np.diff(qq["pit_sorted"]) >= 0)
        assert len(qq["pit_loo_sorted"]) == n_pit
        assert np.all(np.diff(qq["pit_loo_sorted"]) >= 0)
        assert (qq["replicated_ci_low"] <= qq["replicated_ci_high"]).all()
        assert len(qq["observed_quantiles"]) == len(qq["quantile_levels"])


class TestForest:
    def test_one_row_per_benchmark_sorted_by_difficulty(self, evaluated):
        results, _ = evaluated
        forest = results["forest"]
        assert len(forest) == N_BENCHMARKS
        assert forest["difficulty_mean"].is_monotonic_increasing

    def test_intervals_bracket_the_mean(self, evaluated):
        results, _ = evaluated
        forest = results["forest"]
        assert (forest["sigma_lo"] <= forest["sigma_mean"]).all()
        assert (forest["sigma_mean"] <= forest["sigma_hi"]).all()
        assert (forest["difficulty_lo"] <= forest["difficulty_mean"]).all()
        assert (forest["difficulty_mean"] <= forest["difficulty_hi"]).all()
        assert ((forest["sigma_lo"] > 0) & (forest["sigma_hi"] < 0.5)).all()  # sigma's support


class TestSaving:
    def test_writes_only_the_pdf_report(self, evaluated, tmp_path):
        results, _ = evaluated
        written = save_evaluation(results, tmp_path)
        names = {path.name for path in written}
        assert names == {"evaluation_report.pdf"}
        assert all(path.exists() and path.stat().st_size > 0 for path in written)

    def test_summary_mentions_each_section(self, evaluated):
        results, _ = evaluated
        text = summarise_evaluation(results)
        for heading in ("Sampling", "Predictive accuracy", "Leave-one-out",
                        "Calibration", "Posterior predictive p-values"):
            assert heading in text


class TestPredictiveScores:
    def test_log_beta_cdf_matches_scipy_and_stays_finite(self):
        a = np.array([[2.0, 50.0, 400.0]])
        b = np.array([[3.0, 5.0, 2.0]])
        ours = log_beta_cdf(0.05, a, b)
        assert np.isfinite(ours).all()
        exact = stats.beta.logcdf(0.05, a, b)
        finite = np.isfinite(exact) & (exact > -300)
        np.testing.assert_allclose(ours[finite], exact[finite], rtol=1e-6)

    def test_log_beta_cdf_matches_the_fit_likelihood(self):
        """The scores and the fit's own censored tail must agree, deep tail included."""
        a = np.array([[0.5, 20.0, 300.0, 900.0]])
        b = np.array([[4.0, 20.0, 10.0, 1.0]])
        fit_side = log_beta_lower_tail(0.05, pt.as_tensor(a), pt.as_tensor(b)).eval()
        np.testing.assert_allclose(log_beta_cdf(0.05, a, b), fit_side, rtol=1e-9)

    def test_crps_matches_the_pairwise_definition(self):
        rng = np.random.default_rng(1)
        a, b = rng.uniform(1, 9, (40, 3)), rng.uniform(1, 9, (40, 3))
        y = np.array([0.01, 0.4, 0.97])
        weights = rng.dirichlet(np.ones(40), size=3)  # (n_obs, n_draws)
        censor = (0.05, 0.95)
        ours = _crps(a, b, y, censor, weights, seed=3)
        x = np.clip(np.random.default_rng(3).beta(a, b).T, *censor)
        yc = np.clip(y, *censor)
        for i in range(3):
            w = weights[i]
            pairwise = (w[:, None] * w[None, :] * np.abs(x[i][:, None] - x[i][None, :])).sum()
            expected = (w * np.abs(x[i] - yc[i])).sum() - 0.5 * pairwise
            assert ours[i] == pytest.approx(expected, rel=1e-10)

    def test_own_scale_log_score_is_elpd_loo(self, fitted):
        """Scored on its own censoring with its own LOO weights, a fit's summed
        log score is the elpd_loo arviz reports."""
        draws, df = fitted
        thinned = _thin(draws["trace"], 2000)
        summary, _, weights = loo_diagnostics(thinned, df)
        scores = predictive_scores(thinned, df, DEFAULT_CENSOR, weights)
        assert scores["log_score"].sum() == pytest.approx(summary["elpd_loo"].iloc[0], abs=1e-6)
        assert (scores["crps"] >= 0).all()
        assert (scores["censored"] == "low").sum() == (df["performance"] <= DEFAULT_CENSOR[0]).sum()

    def test_comparison_is_paired_and_checks_rows(self, fitted):
        draws, df = fitted
        thinned = _thin(draws["trace"], 2000)
        _, _, weights = loo_diagnostics(thinned, df)
        loo = predictive_scores(thinned, df, DEFAULT_CENSOR, weights)
        in_sample = predictive_scores(thinned, df, DEFAULT_CENSOR)
        table = compare_predictive_scores({"loo": loo, "in": in_sample}, reference="loo")
        table = table.set_index("fit")
        assert table.loc["loo", "log_score_diff"] == 0
        # In-sample scores are optimistic.
        assert table.loc["in", "log_score_diff"] > 0
        assert table.loc["in", "log_score_diff_se"] > 0
        with pytest.raises(ValueError, match="same rows"):
            compare_predictive_scores({"loo": loo, "short": loo.iloc[1:]}, reference="loo")
        wider = predictive_scores(thinned, df, (0.2, 0.8), weights)
        with pytest.raises(ValueError, match="bounds"):
            compare_predictive_scores({"loo": loo, "wider": wider}, reference="loo")

    def test_scores_need_bounds(self, fitted):
        draws, df = fitted
        with pytest.raises(ValueError):
            predictive_scores(draws["trace"], df, None)
