"""core/said.py: what a short text states by a number or a name was said."""

from __future__ import annotations

import pytest

from core.said import numbers_ok, numbers_said, unsaid
from publish.describe import _grounded


@pytest.mark.parametrize(("text", "spoken", "ok"), [
    ("Ninety percent cheaper builds", "The builds are cheaper now.", False),
    ("Ninety percent cheaper builds", "The builds are 90% cheaper now.", True),
    ("90% cheaper builds", "The builds are ninety percent cheaper now.", True),
    ("Ten times faster", "It is faster.", False),
    ("Twenty five builds a day", "We make twenty builds, five of them at night.", False),
    ("Twenty-five builds a day", "We make 25 builds.", True),
    ("Two hundred thousand rows", "It holds 200,000 rows.", True),
    ("Three million rows", "It holds three rows.", False),
    ("Three point one four volts", "It takes 3.14 volts.", True),
    ("Half the cost", "It costs less.", False),
    ("Half the cost", "We halved the cost.", True),
    ("Half the cost", "It costs fifty percent less.", True),
    ("Double the speed", "It is faster.", False),
    ("Double the speed", "It is twice as fast.", True),
    ("Twice as fast", "It is 2x as fast.", True),
    ("Twice as fast", "We have two servers.", False),
    ("Triple the speed", "It is three times as fast.", True),
    ("Double-check every build", "We look at every build again.", True),
    ("Thousands of rows", "It holds rows.", False),
    # everyday words
    ("One place for every answer", "The cache holds them.", True),
    ("First look at the cache", "The cache holds them.", True),
    ("One percent slower", "It is slower.", False),
])
def test_numbers_as_words(text, spoken, ok):
    assert (unsaid(text, spoken) == "") is ok


def test_a_value_without_a_number_is_no_figure():
    assert not numbers_ok("much more", "It is much more.")
    assert not numbers_ok("ten times", "It is much more.")
    assert numbers_ok("one minute", "It takes a minute, one at most.")
    assert not numbers_ok("one minute", "It takes a minute.")
    assert numbers_ok("half", "It takes half of it.")


def test_numbers_said_one_after_the_other_are_not_added_up():
    said = numbers_said("In twenty twenty we had two, three or two hundred thousand")
    assert {"20", "2", "3", "200000"} <= said and not {"40", "5"} & said


@pytest.mark.parametrize("title", ["Ninety Percent Cheaper Builds", "90 Percent Cheaper Builds",
                                   "How Kafka Makes Builds Cheaper", "Kafka makes builds cheaper"])
def test_a_title_states_nothing_that_was_not_said(title):
    assert not _grounded(title, "This makes the builds cheaper by some percent.")
    assert _grounded("How This Makes Builds Cheaper", "This makes the builds cheaper by some percent.")
