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


@pytest.mark.parametrize("title", ["A Third of the Cost", "Quarter the Cost", "Sixfold Faster", "Tenth of the Cost",
                                   "Two Thirds Less Code", "Three Quarters of It", "Twenty-Fold Faster"])
def test_a_fraction_or_a_fold_nobody_said_is_a_figure_nobody_said(title):
    assert unsaid(title, "we made the build cost much less and it is faster now")


@pytest.mark.parametrize(("title", "spoken"), [
    ("A Third of the Cost", "it is about a third of the cost now"), ("A Third of the Cost", "that is 33 percent of the cost"),
    ("Quarter the Cost", "a quarter of the cost"), ("Sixfold Faster", "six times faster"), ("Tenth of the Cost", "ten percent of the cost"),
    ("What We Built This Quarter", "what we built in these months"), ("The Third Option", "the other option we have"),
    ("Scaffold the Service", "we scaffold the service")])
def test_a_fraction_that_was_said_and_ordinary_words_are_fine(title, spoken):
    assert unsaid(title, spoken) == ""


@pytest.mark.parametrize(("text", "spoken"), [
    ("We Run It on AWS Now", "so as we saw last week we run it on that now"), ("IAM Rules We Fixed", "it all made sense and we fixed the rules")])
def test_first_letters_of_little_words_are_no_name(text, spoken):
    assert unsaid(text, spoken)


@pytest.mark.parametrize(("title", "spoken"), [
    ("ROI of the New Campaign", "the return on investment of the new campaign"), ("WIP Limits for the Board", "work in progress limits"),
    ("TTS Voices Compared", "text to speech voices"), ("OTA Updates for the Robots", "over the air updates"),
    ("Our CTA Button", "a call to action button"), ("The DIY Kit", "a do it yourself kit"), ("ASAP Fix", "as soon as possible")])
def test_a_name_said_in_full_may_hold_little_words(title, spoken):
    assert unsaid(title, spoken + " the new board and the voices for the robots compared with our kit and limits and a fix") == ""


@pytest.mark.parametrize("spoken", ["sixty frames per second", "f p s", "the FPS went up", "f.p.s. is what counts"])
def test_a_name_said_in_full_or_spelled_out_was_said(spoken):
    assert unsaid("More FPS", f"we get more {spoken}") == ""
