import io
import shutil
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from textwrap import dedent
from unittest.mock import MagicMock

import pytest

from ert.cli.main import ErtCliError
from ert.config import ErtConfig, ShapeRegistry
from ert.config._observations import BreakthroughObservation, SummaryObservation
from ert.config._shapes import CircleShapeConfig
from ert.observation_converters import convert_observations
from ert.observation_converters.summary_to_bulk import (
    BulkConfigConverter,
    _breakthrough_to_string,
)
from ert.plugins import ErtRuntimePlugins, get_site_plugins


def write_small_summary_case() -> None:
    Path("observations").mkdir()
    Path("observations/observations.txt").write_text(
        dedent(
            """\
            SUMMARY_OBSERVATION WOPR_OP1_9
            {
                VALUE   = 0.1;
                ERROR   = 0.05;
                DATE    = 2010-03-31;
                KEY     = WOPR:OP1;
            };

            SUMMARY_OBSERVATION WOPR_OP1_36
            {
                VALUE   = 0.7;
                ERROR   = 0.07;
                DATE    = 2010-12-26;
                KEY     = WOPR:OP1;
            };

            SUMMARY_OBSERVATION WOPR_OP1_190
            {
                VALUE   = 0.015;
                ERROR   = 0.01;
                DATE    = 2015-03-15;
                KEY     = WOPR:OP1;
            };

            GENERAL_OBSERVATION WPR_DIFF_1
            {
                DATA       = WPR_DIFF;
                INDEX_LIST = 400,800;
                RESTART    = 199;
                VALUE      = 0.1;
                ERROR      = 0.2;
            };
            """
        ),
        encoding="utf-8",
    )
    Path("small_case.ert").write_text(
        dedent(
            """\
            NUM_REALIZATIONS 1
            ECLBASE CASE
            SUMMARY *
            GEN_DATA WPR_DIFF RESULT_FILE:wpr_diff_%d.txt REPORT_STEPS:199
            OBS_CONFIG observations/observations.txt
            """
        ),
        encoding="utf-8",
    )


@pytest.mark.usefixtures("use_tmpdir")
@pytest.mark.filterwarnings("ignore:Config contains a SUMMARY key but no forward")
def test_that_bulk_conversion_writes_summary_observations_csv(
    capsys,
):
    write_small_summary_case()
    """This tests that the produced stdout and csv file from the
    gather_summary_observations command is what we expect.
    Finally, the test also creates a ErtConfig from the initial observation config
    and compares it to the new one when replacing the summary observations with the
    stdout and moving the csv file into the observations folder.
    """
    args = MagicMock(format="bulk", config="small_case.ert")
    convert_observations(args, ErtRuntimePlugins())

    assert Path("summary_observations.csv").is_file()
    csv_content = Path("summary_observations.csv").read_text(encoding="utf-8")
    expected_csv_content = [
        "keyword,well,value,error,date",
        "WOPR,OP1,0.1,0.05,2010-03-31",
        "WOPR,OP1,0.7,0.07,2010-12-26",
        "WOPR,OP1,0.015,0.01,2015-03-15",
    ]

    assert all(line in csv_content for line in expected_csv_content)

    expected_stdout = "SUMMARY {\n  VALUES = summary_observations.csv;\n"
    stdout = capsys.readouterr().out
    assert expected_stdout in stdout

    observation_path = "observations/observations.txt"
    old_obs_config = Path(observation_path).read_text(encoding="utf-8")
    old_obs_config_lines = old_obs_config.split("\n")
    # Assumes General Observation at bottom of file
    summary_stop_line = next(
        i
        for i, line in enumerate(old_obs_config_lines)
        if "GENERAL_OBSERVATION" in line
    )
    non_bulk_observations = old_obs_config_lines[summary_stop_line:]

    stdout_lines = stdout.split("\n")
    bulk_start_line = next(
        i for i, line in enumerate(stdout_lines) if "SUMMARY {" in line
    )
    extracted_bulk_lines = stdout_lines[bulk_start_line:]

    new_obs_content = "\n".join([*extracted_bulk_lines, *non_bulk_observations])

    old_ert_config = ErtConfig.from_file("small_case.ert")

    Path(observation_path).write_text(new_obs_content, encoding="utf-8")
    shutil.move("summary_observations.csv", "observations/summary_observations.csv")
    new_ert_config = ErtConfig.from_file("small_case.ert")

    assert len(new_ert_config.observation_declarations) == len(
        old_ert_config.observation_declarations
    )
    # Loop through observations and assert that they are the same except name.
    # This also checks that the ordering is the same.
    for i in range(len(new_ert_config.observation_declarations)):
        old_obs = old_ert_config.observation_declarations[i].__dict__
        new_obs = new_ert_config.observation_declarations[i].__dict__
        # Bulk summary config must utilize default naming for observations,
        # so the names will differ between the observation declarations.
        old_obs.pop("name")
        new_obs.pop("name")
        assert old_obs == new_obs

    # Regression test to ensure we do not have whitespaces in the csv format
    # as that unnecessarily complicates the format for other software.
    assert " " not in csv_content


@pytest.fixture(name="patched_csv_writer")
def patched_csv_writing(monkeypatch):
    """Avoid writing to file.
    Fixture mock can be used to assert what has been written to file.
    """
    write_buffer = io.StringIO()

    @contextmanager
    def mock_open(*args, **kwargs):
        yield write_buffer

    monkeypatch.setattr(Path, "open", mock_open)
    return write_buffer


def _make_summary_obs(
    key: str = "WOPR",
    well: str | None = "OP1",
    date: str = "2010-01-27",
    shape_id: int | None = None,
) -> SummaryObservation:
    key += f":{well}" if well else ""
    return SummaryObservation(
        name="foo",
        key=key,
        value=0.5,
        error=0.02,
        date=date,
        shape_id=shape_id,
    )


def _make_breakthrough_obs(
    well: str,
    date: str = "2010-02-27",
    shape_id: int | None = None,
) -> BreakthroughObservation:
    return BreakthroughObservation(
        name=f"BREAKTHROUGH_WWCT_{well}",
        key=f"WWCT:{well}",
        date=datetime.fromisoformat(date),
        error=0.02,
        threshold=0.5,
        shape_id=shape_id,
    )


@pytest.mark.usefixtures("patched_csv_writer")
def test_that_convert_summary_observations_extracts_localization_information(capsys):
    shape_registry = ShapeRegistry()

    shape_id_with_radius = shape_registry.register(
        CircleShapeConfig(east=10, north=20, radius=2500)
    )
    obs_with_loc = _make_summary_obs(
        well="WELL_WITH_LOCALIZATION", shape_id=shape_id_with_radius
    )

    BulkConfigConverter(
        [obs_with_loc],
        shape_registry,
    ).print_bulk_config()

    expected_print_with_localization = dedent("""\
    SUMMARY {
      VALUES = summary_observations.csv;
      WELL WELL_WITH_LOCALIZATION {
        LOCALIZATION {
          EAST = 10.0;
          NORTH = 20.0;
          RADIUS = 2500.0;
        };
      };
    };""")

    assert expected_print_with_localization in capsys.readouterr().out


@pytest.mark.usefixtures("patched_csv_writer")
def test_that_convert_summary_observations_produces_natsorted_csv_rows(
    monkeypatch, patched_csv_writer
):
    observations = [
        _make_summary_obs("OP30"),
        _make_summary_obs("OP4"),
        _make_summary_obs("OP10"),
        _make_summary_obs("OP2"),
    ]

    BulkConfigConverter(
        observations=observations,
    ).write_csv()

    ordered_wells = ["OP2", "OP4", "OP10", "OP30"]
    csv_content = patched_csv_writer.getvalue()
    obs_rows = csv_content.strip().split("\n")[1:]
    csv_well_ordering = [row.split(",")[0].strip() for row in obs_rows]
    assert csv_well_ordering == ordered_wells


@pytest.mark.usefixtures("patched_csv_writer")
def test_that_convert_summary_observations_chronologically_sorts_within_well(
    monkeypatch, patched_csv_writer
):
    observations = [
        _make_summary_obs(well="OP1", date="2010-01-01"),
        _make_summary_obs(well="OP2", date="2010-01-03"),
        _make_summary_obs(well="OP1", date="2010-01-03"),
        _make_summary_obs(well="OP2", date="2010-01-01"),
        _make_summary_obs(well="OP1", date="2010-01-02"),
        _make_summary_obs(well="OP2", date="2010-01-02"),
    ]

    BulkConfigConverter(
        observations=observations,
    ).write_csv()

    ordered_wells = ["OP1"] * 3 + ["OP2"] * 3
    csv_content = patched_csv_writer.getvalue()
    obs_rows = csv_content.strip().split("\n")[1:]
    csv_well_ordering = [row.split(",")[1].strip() for row in obs_rows]
    assert csv_well_ordering == ordered_wells

    ordered_dates = ["2010-01-01", "2010-01-02", "2010-01-03"] * 2
    csv_date_ordering = [row.split(",")[4].strip() for row in obs_rows]
    csv_date_ordering = [d.split("T")[0] for d in csv_date_ordering]
    assert ordered_dates == csv_date_ordering


@pytest.mark.usefixtures("patched_csv_writer")
def test_that_localization_can_be_gathered_from_breakthrough(capsys):
    shape_registry = ShapeRegistry()
    shape_id = shape_registry.register(
        CircleShapeConfig(east=10, north=20, radius=2500)
    )

    summary_obs = _make_summary_obs()
    brt_obs = _make_breakthrough_obs("OP1", shape_id=shape_id)

    BulkConfigConverter(
        [summary_obs, brt_obs],
        shape_registry,
    ).print_bulk_config()

    assert (
        "  WELL OP1 {\n"
        "    LOCALIZATION {\n"
        "      EAST = 10.0;\n"
        "      NORTH = 20.0;\n"
        "      RADIUS = 2500.0;\n"
        "    };\n"
    ) in capsys.readouterr().out


@pytest.mark.usefixtures("patched_csv_writer")
def test_that_multiple_breakthrough_observations_for_the_same_well_raises_cli_error(
    monkeypatch,
):
    brt1 = _make_breakthrough_obs("OP1", date="2010-02-27")
    brt2 = _make_breakthrough_obs("OP1", date="2010-03-27")

    with pytest.raises(
        ErtCliError,
        match=r"Can only have one breakthrough observation per well.\n"
        r"Found 2 breakthroughs for well 'OP1'.",
    ):
        BulkConfigConverter([brt1, brt2])


@pytest.mark.usefixtures("patched_csv_writer")
def test_that_the_correct_number_of_observations_are_mentioned_in_helper_text(capsys):
    observations = [
        _make_summary_obs(well="OP1"),
        _make_summary_obs(well="OP1"),
        _make_summary_obs(well="OP2"),
        _make_breakthrough_obs(well="OP2"),
    ]
    BulkConfigConverter(observations).print_bulk_config()
    assert "4 observations can be replaced" in capsys.readouterr().out


@pytest.mark.usefixtures("patched_csv_writer")
def test_that_bpr_observation_populates_ijk_columns_while_others_are_left_empty(
    patched_csv_writer,
):
    well_obs = _make_summary_obs()
    bpr_obs = _make_summary_obs(
        key="BPR:1,2,3",
    )

    BulkConfigConverter([well_obs, bpr_obs]).write_csv()

    csv_content = patched_csv_writer.getvalue()
    lines = csv_content.strip().split("\n")

    header = lines[0]
    expected_headers = ["keyword", "well", "i", "j", "k"]
    assert all(h in header for h in expected_headers)

    bpr_line = lines[1]
    assert bpr_line == "BPR,,1,2,3,0.5,0.02,2010-01-27"

    wopr_line = lines[2]
    assert wopr_line == "WOPR,OP1,,,,0.5,0.02,2010-01-27"


@pytest.mark.usefixtures("patched_csv_writer")
def test_that_hour_minute_and_second_precision_is_maintained_in_csv_conversion(
    patched_csv_writer,
):
    date = "2010-03-27T10:10:10"
    well_obs = _make_summary_obs(date=date)

    BulkConfigConverter([well_obs]).write_csv()

    csv_content = patched_csv_writer.getvalue()
    lines = csv_content.strip().split("\n")

    obs_line = lines[1]
    assert date in obs_line


@pytest.mark.usefixtures("patched_csv_writer")
def test_that_precision_is_stripped_given_date_precision_in_csv_conversion(
    patched_csv_writer,
):
    date = "2010-03-27"
    obs = _make_summary_obs(date=date)

    BulkConfigConverter([obs]).write_csv()

    csv_content = patched_csv_writer.getvalue()
    lines = csv_content.strip().split("\n")

    obs_line = lines[1]
    assert obs_line.split(",")[-1] == date


@pytest.mark.usefixtures("patched_csv_writer")
def test_that_combination_of_precisions_is_maintained_in_csv_conversion(
    patched_csv_writer,
):
    date_precision = "2010-03-27"
    date_obs = _make_summary_obs(date=date_precision)
    hour_precision = "2010-03-27T10:00:00"
    hour_obs = _make_summary_obs(date=hour_precision)

    BulkConfigConverter([date_obs, hour_obs]).write_csv()

    csv_content = patched_csv_writer.getvalue()
    lines = csv_content.strip().split("\n")

    date_line = lines[1]
    hour_line = lines[2]
    assert date_precision == date_line.split(",")[-1]
    assert hour_precision == hour_line.split(",")[-1]


def test_that_invalid_format_raises_cli_error():
    args = MagicMock(format="Foo")
    with pytest.raises(ErtCliError):
        convert_observations(args, site_plugins=ErtRuntimePlugins())


def test_that_breakthrough_to_string_strips_hour_minute_second_from_date_precision():
    date_precision = "2010-03-27"

    date = datetime.fromisoformat(date_precision)
    brt_obs = BreakthroughObservation(
        name="foo", date=date, threshold=0.2, error=10, key="foo"
    )
    res = _breakthrough_to_string(brt_obs, "foo")
    # Asserting that date precision ends with ';' is another way of making sure
    # no more than just the date is present in the result, aka hours, minutes and
    # seconds are stripped away
    assert f"DATE={date_precision};" in res


def test_that_breakthrough_to_string_mainains_hour_minute_and_second_precision():
    second_precision = "2010-03-27T00:00:01"
    minute_precision = "2010-03-27T00:01:00"
    hour_precision = "2010-03-27T01:00:00"

    for precision in [second_precision, minute_precision, hour_precision]:
        date = datetime.fromisoformat(precision)
        brt_obs = BreakthroughObservation(
            name="foo", date=date, threshold=0.2, error=10, key="foo"
        )
        res = _breakthrough_to_string(brt_obs, "foo")
        assert f"DATE={precision};" in res


def test_that_no_summary_observations_raises_ert_cli_error(use_tmpdir):
    obs_config = "foo"
    brt_obs = (
        "BREAKTHROUGH_OBSERVATION "
        "{ KEY = FOPR; THRESHOLD = 10; ERROR = 5; DATE = 2000-01-01; };"
    )
    Path(obs_config).write_text(
        brt_obs,
        encoding="utf-8",
    )

    ert_config = "config.ert"
    minimal_ert_config = f"""\
    NUM_REALIZATIONS 10
    ECLBASE foo
    OBS_CONFIG {obs_config}
    """
    Path(ert_config).write_text(minimal_ert_config, encoding="utf-8")

    args = MagicMock(format="bulk", config=ert_config)
    with pytest.raises(ErtCliError, match="No summary observations found"):
        convert_observations(args, ErtRuntimePlugins())


def test_that_errors_are_formatted_to_user_with_message(use_tmpdir):
    obs_config = "foo"
    summary_obs = "SUMMARY_OBSERVATION { This is not a valid observation };"
    Path(obs_config).write_text(
        summary_obs,
        encoding="utf-8",
    )

    ert_config = "config.ert"
    minimal_ert_config = f"""\
    NUM_REALIZATIONS 10
    ECLBASE foo
    OBS_CONFIG {obs_config}
    """
    Path(ert_config).write_text(minimal_ert_config, encoding="utf-8")
    args = MagicMock(format="bulk", config=ert_config)
    with pytest.raises(ErtCliError, match="Failed to internalize the ert config"):
        convert_observations(args, ErtRuntimePlugins())


def test_that_convert_observations_does_not_fail_when_config_has_hooked_workflows(
    use_tmpdir,
):
    """This reproduces the case where ErtConfig.from_file() is called without
    plugins while hooked workflows reference plugin-provided jobs.
    """
    site_plugins = get_site_plugins()

    arbitrary_existing_job = next(iter(site_plugins.installed_workflow_jobs))

    workflow_file = Path("my_hook_workflow")
    workflow_file.write_text(f"{arbitrary_existing_job}\n", encoding="utf-8")

    obs_config = "foo"
    summary_obs = (
        "SUMMARY_OBSERVATION { KEY = FOPR; VALUE = 10; ERROR = 5; DATE = 2000-01-01; };"
    )
    Path(obs_config).write_text(
        summary_obs,
        encoding="utf-8",
    )

    ert_config = "config.ert"
    minimal_workflow_config = f"""\
    NUM_REALIZATIONS 10
    ECLBASE foo
    OBS_CONFIG {obs_config}
    LOAD_WORKFLOW {workflow_file} MY_HOOK
    HOOK_WORKFLOW MY_HOOK PRE_SIMULATION
    """
    Path(ert_config).write_text(
        minimal_workflow_config,
        encoding="utf-8",
    )

    args = MagicMock(format="bulk", config=ert_config)
    convert_observations(args, site_plugins)


def test_that_dumping_to_csv_is_skipped_when_file_already_exists(use_tmpdir):
    observations = [_make_summary_obs()]

    Path(BulkConfigConverter.TARGET_FILE).write_text("existing", encoding="utf-8")
    assert Path(BulkConfigConverter.TARGET_FILE).is_file()

    converter = BulkConfigConverter(observations=observations)
    with pytest.raises(
        ErtCliError,
        match=(
            rf"A file with name '{BulkConfigConverter.TARGET_FILE}' already exists. "
            "Will not overwrite it and exit instead."
        ),
    ):
        converter.write_csv()


def test_that_localization_keywords_have_space_between_equal_sign_and_value():
    """This test is here to document the need for white spaces for localization
    keywords and values as this is more correct according to ert conventions.
    """
    shape_registry = ShapeRegistry()
    shape_id = shape_registry.register(
        CircleShapeConfig(east=10, north=20, radius=2500)
    )
    obs = _make_summary_obs(shape_id=shape_id)
    converter = BulkConfigConverter(observations=[obs], shape_registry=shape_registry)

    localization_string = converter.localization.pop("OP1")

    assert "EAST = 10" in localization_string
    assert "EAST=10" not in localization_string
    assert "NORTH = 20" in localization_string
    assert "NORTH=20" not in localization_string
    assert "RADIUS = 2500" in localization_string
    assert "RADIUS=2500" not in localization_string
