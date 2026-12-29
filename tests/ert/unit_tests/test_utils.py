import codecs
from pathlib import Path

import hypothesis.strategies as st
import polars as pl
import pytest
from hypothesis import HealthCheck, assume, given, settings

from ert.utils import assert_schema, is_binary_file, makedirs_if_needed

LATIN_1_TEXT = "Bl\u00e5b\u00e6r\tsyltet\u00f8y\r\n"
UNICODE_TEXT = LATIN_1_TEXT + "\u65e5\u672c\u8a9e \U0001f600\n"
TEXT_CONTROL_CHARACTERS = b"\t\n\x0b\x0c\r\x1b"
NON_TEXT_CONTROL_CHARACTERS = "".join(
    chr(c) for c in (*range(0x20), 0x7F) if c not in TEXT_CONTROL_CHARACTERS
)
BYTE_ORDER_MARK_ENCODINGS = [
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
    (codecs.BOM_UTF32_LE, "utf-32-le"),
    (codecs.BOM_UTF32_BE, "utf-32-be"),
]
BYTE_ORDER_MARKS = tuple(mark for mark, _ in BYTE_ORDER_MARK_ENCODINGS)
byte_order_marks_and_encodings = st.sampled_from(BYTE_ORDER_MARK_ENCODINGS)
text_encodings = st.just((b"", "utf-8")) | byte_order_marks_and_encodings
text_without_non_text_control_characters = st.text(
    st.characters(
        exclude_categories=["Cs"], exclude_characters=NON_TEXT_CONTROL_CHARACTERS
    )
)


def _is_binary(tmp_path: Path, content: bytes) -> bool:
    path = tmp_path / "file"
    path.write_bytes(content)
    return is_binary_file(path)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(UNICODE_TEXT.encode("utf-8"), id="utf-8"),
        pytest.param(LATIN_1_TEXT.encode("latin-1"), id="latin-1"),
        pytest.param(TEXT_CONTROL_CHARACTERS, id="whitespace and escape"),
        pytest.param(
            bytes(range(0x20, 0x7F)) + bytes(range(0x80, 0x100)),
            id="every printable and high byte",
        ),
        pytest.param(b"a\xff\xfe", id="byte order mark after the first byte"),
    ],
)
def test_that_a_file_without_non_text_control_characters_is_text(
    tmp_path: Path, content: bytes
) -> None:
    assert not _is_binary(tmp_path, content)


@pytest.mark.parametrize(
    "character",
    list(NON_TEXT_CONTROL_CHARACTERS.encode()),
    ids=lambda character: f"0x{character:02x}",
)
def test_that_a_control_character_not_used_in_text_makes_a_file_binary(
    tmp_path: Path, character: int
) -> None:
    assert _is_binary(tmp_path, bytes([character]) + b"text")


def test_that_a_non_text_control_character_far_into_a_file_makes_it_binary(
    tmp_path: Path,
) -> None:
    assert _is_binary(tmp_path, b"a" * 100_000 + b"\x00")


@pytest.mark.parametrize(("byte_order_mark", "encoding"), BYTE_ORDER_MARK_ENCODINGS)
def test_that_utf_16_and_utf_32_text_with_a_byte_order_mark_is_text(
    tmp_path: Path, byte_order_mark: bytes, encoding: str
) -> None:
    assert not _is_binary(tmp_path, byte_order_mark + UNICODE_TEXT.encode(encoding))


@given(text=text_without_non_text_control_characters, mark_and_encoding=text_encodings)
@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_that_any_text_in_utf_8_or_with_a_byte_order_mark_is_text(
    text: str, mark_and_encoding: tuple[bytes, str], tmp_path: Path
) -> None:
    byte_order_mark, encoding = mark_and_encoding
    assert not _is_binary(tmp_path, byte_order_mark + text.encode(encoding))


@given(
    before=text_without_non_text_control_characters,
    character=st.sampled_from(NON_TEXT_CONTROL_CHARACTERS),
    after=text_without_non_text_control_characters,
    mark_and_encoding=text_encodings,
)
@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_that_a_non_text_control_character_anywhere_in_text_makes_a_file_binary(
    before: str,
    character: str,
    after: str,
    mark_and_encoding: tuple[bytes, str],
    tmp_path: Path,
) -> None:
    byte_order_mark, encoding = mark_and_encoding
    content = byte_order_mark + (before + character + after).encode(encoding)
    # UTF-16 text starting with NUL begins with the bytes of the UTF-32 mark.
    assume(encoding != "utf-16-le" or not content.startswith(codecs.BOM_UTF32_LE))
    assert _is_binary(tmp_path, content)


@given(data=st.binary(), mark_and_encoding=byte_order_marks_and_encodings)
@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_that_data_after_a_byte_order_mark_is_text_only_if_it_decodes_to_text(
    data: bytes, mark_and_encoding: tuple[bytes, str], tmp_path: Path
) -> None:
    byte_order_mark, encoding = mark_and_encoding
    content = byte_order_mark + data
    # UTF-16 text starting with NUL begins with the bytes of the UTF-32 mark.
    assume(encoding != "utf-16-le" or not content.startswith(codecs.BOM_UTF32_LE))
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError:
        decodes_to_text = False
    else:
        decodes_to_text = set(text).isdisjoint(NON_TEXT_CONTROL_CHARACTERS)
    assert _is_binary(tmp_path, content) is not decodes_to_text


@given(content=st.binary())
@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_that_data_without_a_byte_order_mark_is_binary_only_with_non_text_controls(
    content: bytes, tmp_path: Path
) -> None:
    assume(not content.startswith(BYTE_ORDER_MARKS))
    assert _is_binary(tmp_path, content) is not set(content).isdisjoint(
        NON_TEXT_CONTROL_CHARACTERS.encode()
    )


def test_that_binary_file_detection_propagates_access_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        is_binary_file(tmp_path / "missing")


def test_makedirs(use_tmpdir):
    output_dir = Path("unittest_everest_output")
    cwd = Path.cwd()

    # assert output dir (/tmp/tmpXXXX) is empty
    assert not output_dir.is_dir()
    assert len(list(cwd.iterdir())) == 0

    # create output folder
    makedirs_if_needed(output_dir)

    # assert output folder created
    assert output_dir.is_dir()
    assert len(list(cwd.iterdir())) == 1


def test_makedirs_already_exists(use_tmpdir):
    output_dir = Path("unittest_everest_output")
    cwd = Path.cwd()

    # create outputfolder and verify it's existing
    makedirs_if_needed(output_dir)
    assert output_dir.is_dir()
    assert len(list(cwd.iterdir())) == 1

    # run makedirs_if_needed again, verify nothing happened
    makedirs_if_needed(output_dir)
    assert output_dir.is_dir()
    assert len(list(cwd.iterdir())) == 1


def test_makedirs_roll_existing(use_tmpdir):
    output_dir = Path("unittest_everest_output")
    cwd = Path.cwd()

    # create outputfolder and verify it's existing
    makedirs_if_needed(output_dir)
    assert output_dir.is_dir()
    assert len(list(cwd.iterdir())) == 1

    # run makedirs_if_needed again, verify old dir rolled
    makedirs_if_needed(output_dir, roll_if_exists=True)
    assert output_dir.is_dir()
    assert len(list(cwd.iterdir())) == 2

    # run makedirs_if_needed again, verify old dir rolled
    makedirs_if_needed(output_dir, roll_if_exists=True)
    assert output_dir.is_dir()
    assert len(list(cwd.iterdir())) == 3


def test_that_assert_schema_raises_when_schema_datatype_is_not_as_expected():
    schema = {"col": pl.Float32}
    df1 = pl.DataFrame({"col": pl.Series([1.11, 2.22], dtype=pl.Float32)})
    df2 = pl.DataFrame({"col": [1.11, 2.22]})

    assert_schema(df1, schema)
    with pytest.raises(AssertionError, match="Expected schema"):
        assert_schema(df2, schema)


def test_that_assert_schema_raises_when_schema_column_order_is_not_as_expected():
    schema = {"col1": pl.String, "col2": pl.String}
    df1 = pl.DataFrame(
        {
            "col1": pl.Series(["a", "b"], dtype=pl.String),
            "col2": pl.Series(["c", "d"], dtype=pl.String),
        }
    )
    df2 = pl.DataFrame(
        {
            "col2": pl.Series(["c", "d"], dtype=pl.String),
            "col1": pl.Series(["a", "b"], dtype=pl.String),
        }
    )

    assert_schema(df1, schema)
    with pytest.raises(AssertionError, match="Expected schema"):
        assert_schema(df2, schema)
    assert_schema(df2, schema, check_column_order=False)
