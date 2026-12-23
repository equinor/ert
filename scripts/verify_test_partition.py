#!/usr/bin/env python3
"""Verify that the sharded ert tests are partitioned and run exactly once.

Collects the tests of every pytest-split group and checks that the groups are
disjoint and that their union equals the full, unsplit selection. When JUnit
reports (legacy family) from the shards are given, it also checks that each
shard reported exactly the tests of its own group.

Usage: verify_test_partition.py SPLITS [JUNIT_XML_OF_GROUP_1 ... GROUP_SPLITS]
"""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET


def collect(group: int, splits: int) -> list[str]:
    result = subprocess.run(
        [
            "just",
            "ert-sharded-tests",
            str(group),
            str(splits),
            "0",
            "--collect-only",
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "ERT_PYTEST_ARGS": "-q"},
    )
    if result.returncode != 0:
        sys.exit(
            f"Collection of group {group}/{splits} failed:\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return [line for line in result.stdout.splitlines() if "::" in line]


def reported_tests(junit_file: str) -> set[str]:
    tests = set()
    for case in ET.parse(junit_file).iter("testcase"):
        file = case.attrib["file"]
        module = file.removesuffix(".py").replace("/", ".")
        classes = case.attrib["classname"].removeprefix(module).strip(".")
        class_path = f"{classes.replace('.', '::')}::" if classes else ""
        tests.add(f"{file}::{class_path}{case.attrib['name']}")
    return tests


def main(splits: int, junit_files: list[str]) -> int:
    everything = collect(1, 1)
    problems: list[str] = []
    if not everything:
        problems.append("No tests were collected")
    seen: dict[str, int] = {}
    group_tests_by_group: dict[int, set[str]] = {}
    for group in range(1, splits + 1):
        group_tests = collect(group, splits)
        print(f"Group {group}/{splits}: {len(group_tests)} tests")
        group_tests_by_group[group] = set(group_tests)
        for test in group_tests:
            if test in seen:
                problems.append(f"{test} is in groups {seen[test]} and {group}")
            seen[test] = group

    missing = set(everything) - set(seen)
    unexpected = set(seen) - set(everything)
    problems += [f"{test} is in no group" for test in sorted(missing)]
    problems += [f"{test} is only in a group" for test in sorted(unexpected)]
    if len(set(everything)) != len(everything):
        problems.append("The unsplit collection contains duplicate test ids")

    if junit_files and len(junit_files) != splits:
        problems.append(f"Expected {splits} JUnit reports, got {len(junit_files)}")
    else:
        for group, junit_file in enumerate(junit_files, start=1):
            reported = reported_tests(junit_file)
            expected = group_tests_by_group[group]
            problems += [
                f"{test} was not reported by shard {group}"
                for test in sorted(expected - reported)
            ]
            problems += [
                f"{test} was reported by shard {group} but is not in its group"
                for test in sorted(reported - expected)
            ]

    if problems:
        print("\n".join(problems))
        return 1
    print(f"All {len(everything)} tests are in exactly one of {splits} groups")
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), sys.argv[2:]))
