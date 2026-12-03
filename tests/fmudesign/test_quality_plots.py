import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from fmudesign.quality_plots import QualityPlotter


@pytest.mark.parametrize("var_name", ["category", "count", "proportion"])
def test_that_discrete_plot_counts_match_sorted_categories(var_name):
    series = pd.Series(["beta", "beta", "beta", "alpha"])

    fig, ax = QualityPlotter.plot_discrete(
        series=series,
        var_name=var_name,
        var_description=["Discrete", []],
    )

    assert ax.get_xlabel() == var_name
    categories = [label.get_text() for label in ax.get_xticklabels()]
    annotations = [annotation.get_text() for annotation in ax.texts]
    assert dict(zip(categories, annotations, strict=True)) == {
        "alpha": "25.0% (n=1)",
        "beta": "75.0% (n=3)",
    }

    plt.close(fig)


@pytest.fixture
def samples():
    rng = np.random.default_rng(seed=1)
    x = rng.normal(loc=1.0, scale=0.5, size=100)
    return pd.DataFrame(
        {
            "NORMAL": x,
            "CORRELATED": 2 * x + rng.normal(scale=0.3, size=100),
            "UNIFORM": rng.uniform(low=0.0, high=2.0, size=100),
            "CONSTANT": np.full(100, 3.0),
            "CATEGORY": np.tile(["a", "b", "b", "c"], 25),
        }
    )


@pytest.fixture
def variables():
    return {
        "NORMAL": ["normal", [1.0, 0.5]],
        "CORRELATED": ["normal", [2.0, 1.0]],
        "UNIFORM": ["uniform", [0.0, 2.0]],
        "CONSTANT": ["const", [3.0]],
        "CATEGORY": ["discrete", [["a", "b", "c"], [1, 2, 1]]],
    }


@pytest.fixture
def plotter(samples, variables):
    return QualityPlotter(samples, variables)


@pytest.fixture
def keep_figures_open(monkeypatch):
    """Lets image tests grab the figure of plot methods that close their own."""
    monkeypatch.setattr(plt, "close", lambda *args, **kwargs: None)
    yield
    monkeypatch.undo()
    plt.close("all")


@pytest.mark.mpl_image_compare(tolerance=10, style="default")
def test_that_numeric_plot_shows_histogram_expected_pdf_and_quantiles(plotter):
    fig, _ = plotter.plot_numeric(
        plotter.df["NORMAL"], "NORMAL", plotter.variables["NORMAL"]
    )
    return fig


@pytest.mark.mpl_image_compare(tolerance=10, style="default")
def test_that_discrete_plot_shows_proportion_bars_with_counts(plotter):
    fig, _ = plotter.plot_discrete(
        plotter.df["CATEGORY"], "CATEGORY", plotter.variables["CATEGORY"]
    )
    return fig


@pytest.mark.mpl_image_compare(tolerance=10, style="default")
def test_that_correlation_plot_shows_pairwise_scatter_and_coefficients(
    plotter, tmp_path, keep_figures_open
):
    df_corr = plotter.df[["NORMAL", "CORRELATED", "UNIFORM"]].corr()

    plotter.plot_correlation("group", df_corr, output_dir=tmp_path)

    return plt.gcf()


@pytest.mark.mpl_image_compare(tolerance=10, style="default")
def test_that_correlation_heatmap_annotates_coefficients_without_leading_zero(
    plotter, tmp_path, keep_figures_open
):
    df_corr = plotter.df[["NORMAL", "CORRELATED", "UNIFORM"]].corr()

    plotter.plot_correlation_heatmap("group", df_corr, output_dir=tmp_path)

    return plt.gcf()


def test_that_numeric_plot_omits_expected_pdf_for_constant_distributions(
    plotter, capsys
):
    fig, ax = plotter.plot_numeric(
        plotter.df["CONSTANT"], "CONSTANT", plotter.variables["CONSTANT"]
    )

    legend_labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert "expected PDF" not in legend_labels
    assert "PDF not plotted for CONSTANT" in capsys.readouterr().out
    plt.close(fig)


def test_that_numeric_plot_legend_contains_mean_and_p10_p50_p90(plotter):
    fig, ax = plotter.plot_numeric(
        plotter.df["NORMAL"], "NORMAL", plotter.variables["NORMAL"]
    )

    legend_labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert [label.split("=")[0] for label in legend_labels if "=" in label] == [
        "mean",
        "P10",
        "P50",
        "P90",
    ]
    plt.close(fig)


def test_that_plot_columns_saves_a_png_per_column_except_constants(plotter, tmp_path):
    plotter.plot_columns(output_dir=tmp_path / "plots")

    assert sorted(path.name for path in (tmp_path / "plots").iterdir()) == [
        "CATEGORY.png",
        "CORRELATED.png",
        "NORMAL.png",
        "UNIFORM.png",
    ]


def test_that_plot_columns_writes_nothing_without_output_dir(
    plotter, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    plotter.plot_columns()

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("plot_method", "suffix"),
    [("plot_correlation", ""), ("plot_correlation_heatmap", "_heatmap")],
)
def test_that_correlation_plots_save_png_named_after_the_group(
    plotter, tmp_path, plot_method, suffix
):
    df_corr = plotter.df[["NORMAL", "CORRELATED"]].corr()

    getattr(plotter, plot_method)("group", df_corr, output_dir=tmp_path / "out")

    assert [path.name for path in (tmp_path / "out").iterdir()] == [
        f"group{suffix}.png"
    ]


@pytest.mark.parametrize(
    "plot_method", ["plot_correlation", "plot_correlation_heatmap"]
)
def test_that_correlation_plots_are_skipped_without_output_dir(
    plotter, tmp_path, monkeypatch, plot_method
):
    monkeypatch.chdir(tmp_path)
    df_corr = plotter.df[["NORMAL", "CORRELATED"]].corr()

    getattr(plotter, plot_method)("group", df_corr)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "plot_method", ["plot_correlation", "plot_correlation_heatmap"]
)
def test_that_correlation_plots_are_skipped_when_fewer_than_two_numeric_variables(
    plotter, tmp_path, plot_method
):
    df_corr = plotter.df[["NORMAL", "CATEGORY"]]

    getattr(plotter, plot_method)("group", df_corr, output_dir=tmp_path)

    assert list(tmp_path.iterdir()) == []
