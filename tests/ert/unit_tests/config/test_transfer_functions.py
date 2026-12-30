from warnings import filterwarnings

import numpy as np
import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st
from scipy.stats import beta as beta_distribution
from scipy.stats import norm

from ert.config.distribution import TransSettingsValidation, get_distribution
from fmudesign.design_distributions import to_probabilit


def transform_scalar(distribution: TransSettingsValidation, x: float) -> float:
    return float(distribution.transform_numpy(np.asarray([x], dtype=np.float64))[0])


@pytest.fixture(autouse=True)
def filter_warnings():
    filterwarnings(
        "ignore",
        message=".*trans_derff suffered from catastrophic loss of precision.*",
        category=UserWarning,
    )
    filterwarnings(
        "ignore", message=".*overflow encountered in.*", category=RuntimeWarning
    )


def nice_floats(*args, **kwargs):
    return st.floats(*args, allow_nan=False, allow_infinity=False, **kwargs)


def valid_truncated_normal_params():
    mean_min_max_strategy = nice_floats().flatmap(
        lambda m: st.tuples(
            st.just(m),
            st.floats(m - 2, m - 1),
            st.floats(m + 1, m + 2).filter(
                lambda x: x > m
            ),  # _max, ensuring it's strictly greater than _mean
        )
    )

    return mean_min_max_strategy.flatmap(
        lambda triplet: st.tuples(
            st.just(triplet[0]),  # _mean
            # Limits 1-2 units from the mean must have distinct probabilities.
            nice_floats(min_value=0.01, max_value=1e12),
            st.just(triplet[1]),  # _min
            st.just(triplet[2]),  # _max
        )
    )


@pytest.mark.parametrize("distribution", ["TRUNCATED_NORMAL", "CLAMPED_NORMAL"])
@given(x=nice_floats(), arg=valid_truncated_normal_params())
def test_that_bounded_normals_stay_within_bounds(distribution, x, arg):
    dist = get_distribution(distribution, arg)
    assert arg[2] <= transform_scalar(dist, x) <= arg[3]


@pytest.mark.parametrize("limits", [(9, 14), (26, 28), (90, 92), (-72, -70)])
def test_that_truncated_normal_matches_fmudesign_at_the_same_quantiles(limits):
    args = [10, 2, *limits]
    quantiles = np.array([0.01, 0.25, 0.5, 0.75, 0.99])
    expected = to_probabilit("normal", list(map(str, args))).sample_from_quantiles(
        quantiles[:, None]
    )
    actual = get_distribution("TRUNCATED_NORMAL", args).transform_numpy(
        norm.ppf(quantiles)
    )
    np.testing.assert_allclose(actual, expected)


def test_that_wide_truncation_limits_preserve_values_far_into_both_normal_tails():
    dist = get_distribution("TRUNCATED_NORMAL", [1, 0.05, -10, 10])
    latents = np.array([-40.0, -9.0, 8.3, 20.0, 40.0])
    np.testing.assert_allclose(dist.transform_numpy(latents), 1 + 0.05 * latents)


@given(valid_truncated_normal_params())
@example((0, 1e12, -1, 1))
def test_that_truncated_normal_is_non_decreasing_across_both_tails(arg):
    dist = get_distribution("TRUNCATED_NORMAL", arg)
    positive = np.geomspace(1e-6, 8, 100)
    values = dist.transform_numpy(np.concatenate((-positive[::-1], [0], positive)))
    assert np.all(np.diff(values) >= 0)


@pytest.mark.filterwarnings("error")
def test_that_truncated_normal_keeps_nan_without_warning():
    dist = get_distribution("TRUNCATED_NORMAL", [0, 1, -1, 1])
    assert np.isnan(transform_scalar(dist, np.nan))


def test_that_clamped_normal_sets_out_of_range_values_to_the_nearest_limit():
    dist = get_distribution("CLAMPED_NORMAL", [10, 2, 9, 14])
    np.testing.assert_array_equal(
        dist.transform_numpy(np.array([-2, 1, 3])), [9, 12, 14]
    )


@given(
    st.tuples(
        nice_floats(max_value=1e10),
        nice_floats(max_value=1e10),
    ).map(sorted),
    valid_truncated_normal_params(),
)
def test_that_clamped_normal_is_monotonic(x1x2, arg):
    x1, x2 = x1x2
    assume((x2 - x1) > abs(arg[0] / 1e13) + 1e-13)  # tolerance relative to mean
    dist = get_distribution("CLAMPED_NORMAL", arg)
    result1 = transform_scalar(dist, x1)
    result2 = transform_scalar(dist, x2)
    # Results should be different unless clamped
    assert (
        result1 < result2
        or (result1 == arg[2] and result2 == arg[2])
        or (result1 == arg[3] and result2 == arg[3])
    )


@given(valid_truncated_normal_params())
def test_that_clamped_normal_is_standardized(arg):
    """If `x` is 0 (i.e., the mean of the standard normal distribution),
    the output should be close to `_mean`.
    """
    dist = get_distribution("CLAMPED_NORMAL", arg)
    assert np.isclose(transform_scalar(dist, 0.0), arg[0])


def valid_derrf_parameters():
    """All elements in R, min<max, and width>0"""
    steps = st.integers(min_value=2, max_value=1000)
    min_max = (
        st.tuples(
            nice_floats(min_value=-1e6, max_value=1e6),
            nice_floats(min_value=-1e6, max_value=1e6),
        )
        .map(sorted)
        .filter(lambda x: x[0] < x[1])  # filter out edge case of equality
    )
    skew = nice_floats()
    width = st.floats(
        min_value=0.01, max_value=1e6, allow_nan=False, allow_infinity=False
    )
    return min_max.flatmap(
        lambda min_max: st.tuples(
            steps, st.just(min_max[0]), st.just(min_max[1]), skew, width
        )
    )


@given(nice_floats(), valid_derrf_parameters())
def test_that_derrf_is_within_bounds(x, arg):
    """The result should always be between (or equal) min and max"""
    dist = get_distribution("DERRF", arg)
    assert arg[1] <= transform_scalar(dist, x) <= arg[2]


@given(
    st.lists(nice_floats(), min_size=2),
    valid_derrf_parameters(),
)
def test_that_derrf_creates_at_least_steps_or_less_distinct_values(xlist, arg):
    """derrf cannot create more than steps distinct values"""
    dist = get_distribution("DERRF", arg)
    assert len({transform_scalar(dist, x) for x in xlist}) <= arg[0]


@given(nice_floats(), valid_derrf_parameters())
def test_that_derrf_corresponds_scaled_binned_normal_cdf(x, arg):
    """Check correspondence to normal cdf with -mu=_skew and sd=_width"""
    steps, min_, max_, skew, width = arg
    q_values = np.linspace(start=0, stop=1, num=steps)
    q_checks = np.linspace(start=0, stop=1, num=steps + 1)[1:]
    p = norm.cdf(x, loc=-skew, scale=width)
    bin_index = np.digitize(p, q_checks, right=True)
    expected = q_values[bin_index]
    # scale and ensure ok numerics
    expected = min_ + expected * (max_ - min_)
    if expected > max_ or expected < min_:
        np.clip(expected, min_, max_)
    dist = get_distribution("DERRF", arg)
    assert np.isclose(transform_scalar(dist, x), expected)


@given(
    st.tuples(
        nice_floats(),
        nice_floats(),
    ).map(sorted),
    valid_derrf_parameters(),
)
def test_that_derrf_is_non_strictly_monotone(x_tuple, arg):
    """`derrf` is a non-strict monotone function"""
    x1, x2 = x_tuple
    dist = get_distribution("DERRF", arg)
    assert transform_scalar(dist, x1) <= transform_scalar(dist, x2)


def valid_triangular_params():
    # Observed strange behavior for very large floats,
    # so setting min and max values that should cover all possible use-cases.
    return nice_floats(min_value=-1e12, max_value=1e12).flatmap(
        lambda m: st.tuples(
            st.just(m),  # mode
            st.floats(m - 2, m - 1),  # min
            st.floats(m + 1, m + 2).filter(
                lambda x: x > m
            ),  # max, ensuring it's strictly greater than mode
        )
    )


@given(nice_floats(), valid_triangular_params())
def test_that_triangular_is_within_bounds(x, args):
    mode, min_, max_ = args
    dist = get_distribution("TRIANGULAR", [min_, mode, max_])
    assert min_ <= transform_scalar(dist, x) <= max_


@given(valid_triangular_params())
def test_mode_behavior(args):
    """
    When the CDF value of x (from the normal distribution) corresponds to the relative
    position of the mode in the triangular distribution, the output of trans_triangular
    should be the mode (_mode) of the triangular distribution.
    """
    mode, min_, max_ = args
    ymode = (mode - min_) / (max_ - min_)

    x = norm.ppf(ymode)

    dist = get_distribution("TRIANGULAR", [min_, mode, max_])
    assert np.isclose(transform_scalar(dist, x), mode)


@given(valid_triangular_params())
def test_that_triangular_is_symmetric_around_mode(args):
    """
    For values of x equidistant from the CDF value at the mode, the outputs should be
    symmetrically placed around the mode. This property holds if the triangular
    distribution is symmetric.
    """
    mode, min_, max_ = args

    # Ensure the triangular distribution is symmetric
    mode = (min_ + max_) / 2

    ymode = (mode - min_) / (max_ - min_)
    delta = ymode / 2

    # Find x1 and x2 such that their CDF values are equidistant from ymode
    x1 = norm.ppf(ymode - delta)
    x2 = norm.ppf(ymode + delta)

    # Calculate the corresponding triangular values
    dist = get_distribution("TRIANGULAR", [min_, mode, max_])
    y1 = transform_scalar(dist, x1)
    y2 = transform_scalar(dist, x2)

    # Check if y1 and y2 are symmetric around the mode
    assert abs((mode - y1) - (y2 - mode)) < 1e-15 * max(
        *map(abs, [x1, x2, min_, mode, max_])
    )


@given(valid_triangular_params())
def test_that_triangular_is_monotonic(args):
    mode, min_, max_ = args

    ymode = (mode - min_) / (max_ - min_)
    delta = 0.05

    # Test both sides of the mode
    for direction in [-1, 1]:
        # Calculate x values based on the direction (before or after the mode)
        x1 = norm.ppf(ymode + direction * delta)
        x2 = norm.ppf(ymode + direction * 2 * delta)

        dist = get_distribution("TRIANGULAR", [min_, mode, max_])
        y1 = transform_scalar(dist, x1)
        y2 = transform_scalar(dist, x2)

        # Assert monotonicity
        if direction == -1:
            assert y1 >= y2
        else:
            assert y1 <= y2


def valid_pert_params():
    return nice_floats(min_value=-1e6, max_value=1e6).flatmap(
        lambda mode: st.tuples(
            st.floats(
                min_value=mode - 2,
                max_value=mode - 1,
                allow_nan=False,
                allow_infinity=False,
            ),
            st.just(mode),
            st.floats(
                min_value=mode + 1,
                max_value=mode + 2,
                allow_nan=False,
                allow_infinity=False,
            ).filter(lambda maximum: maximum > mode),
            nice_floats(min_value=0.1, max_value=20),
        )
    )


@given(nice_floats(), valid_pert_params())
def test_that_pert_stays_within_bounds(x, args):
    minimum, _, maximum, _ = args
    dist = get_distribution("PERT", args)

    assert minimum <= transform_scalar(dist, x) <= maximum


def test_that_pert_transform_does_not_exceed_max_from_roundoff():
    dist = get_distribution("PERT", [-1.003, 0, 1, 1])

    assert transform_scalar(dist, 9) == 1


@pytest.mark.flaky(reruns=4)
@given(
    st.tuples(nice_floats(), nice_floats()).map(sorted),
    valid_pert_params(),
)
def test_that_pert_is_non_strictly_monotonic(x_values, args):
    x1, x2 = x_values
    dist = get_distribution("PERT", args)

    assert transform_scalar(dist, x1) <= transform_scalar(dist, x2)


@given(
    nice_floats(min_value=-8, max_value=8),
    valid_pert_params(),
)
def test_that_pert_matches_scaled_beta_quantiles(x, args):
    minimum, mode, maximum, scale = args
    span = maximum - minimum
    alpha = 1 + scale * (mode - minimum) / span
    beta = 1 + scale * (maximum - mode) / span
    expected = beta_distribution.ppf(norm.cdf(x), alpha, beta, loc=minimum, scale=span)
    dist = get_distribution("PERT", args)

    assert np.isclose(transform_scalar(dist, x), expected)
