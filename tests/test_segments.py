from core.models import Word
from decide.segments import build_segments


def test_groups_consecutive_same_speaker_words():
    words = [
        Word(word="hello", start=0.0, end=0.4, speaker="A"),
        Word(word="world", start=0.4, end=0.8, speaker="A"),
        Word(word="hi", start=0.8, end=1.0, speaker="B"),
    ]
    segments = build_segments(words)
    assert len(segments) == 2
    assert segments[0].speaker == "A"
    assert segments[0].text == "hello world"
    assert segments[0].start == 0.0
    assert segments[0].end == 0.8
    assert segments[1].speaker == "B"
    assert segments[1].text == "hi"


def test_overlap_candidate_propagates_to_segment():
    words = [
        Word(word="hello", start=0.0, end=0.4, speaker="A", overlap_candidate=False),
        Word(word="world", start=0.4, end=0.8, speaker="A", overlap_candidate=True),
    ]
    segments = build_segments(words)
    assert segments[0].overlap_candidate is True


def test_empty_input():
    assert build_segments([]) == []


def test_forty_minutes_of_one_person_become_sentences_and_a_reel_is_possible():
    from core.models import Moment, SegmentJudgment
    from edl.highlights import select_shorts

    text = "The cache holds every answer we gave to anybody last week."
    sentence = text.split()  # 11 words, 0.4 s each
    words = [Word(word=sentence[i % 11], start=0.4 * i, end=0.4 * i + 0.38, speaker="A") for i in range(6000)]
    segments = build_segments(words)
    assert len(segments) == 546
    assert all(s.text == text for s in segments[:-1])
    judged = [SegmentJudgment(index=i, start=s.start, end=s.end, speaker=s.speaker, text=s.text, decision="keep")
              for i, s in enumerate(segments)]
    moment = Moment(id=0, start=judged[100].start, end=judged[104].end, first_index=100, last_index=104, score=10,
                    raw_score=9, category="concept", short_worthy=True, reranked=True, stands_alone=9)
    (short,) = select_shorts([moment], judged, min_s=20, max_s=55)
    assert 20 <= short.end - short.start <= 55


def test_speech_without_full_stops_is_cut_at_the_limits():
    words = [Word(word="and", start=0.3 * i, end=0.3 * i + 0.2, speaker="A") for i in range(100)]
    assert [len(s.text.split()) for s in build_segments(words)] == [40, 40, 20]
    slow = [Word(word="well", start=3.0 * i, end=3.0 * i + 1, speaker="A") for i in range(10)]
    assert all(s.end - s.start <= 22 for s in build_segments(slow))
