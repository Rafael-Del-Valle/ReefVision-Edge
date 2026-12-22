from reefvision_edge.field_events import RuleEngine, Tracker, parse_srt


def test_track_occlusion_and_persistent_rule():
    tracker = Tracker(3)

    def obs(x):
        return {"class_name": "tag", "score": 0.9, "box": [x, 10, x + 20, 25]}

    one = tracker.update([obs(1)], 0)[0]
    tracker.update([], 0.1)
    two = tracker.update([obs(4)], 0.2)[0]
    assert one["track_id"] == two["track_id"] and len(two["trail"]) == 2
    e = RuleEngine(
        [
            {
                "name": "tag seen",
                "condition": "appears",
                "target": "tag",
                "persistence": 1,
                "cooldown": 3,
            }
        ],
        [],
    )
    assert not e.evaluate([one], 0, 100, 100)
    assert len(e.evaluate([two], 1.1, 100, 100)) == 1
    assert not e.evaluate([two], 5, 100, 100)
    e.evaluate([], 6, 100, 100)
    assert not e.evaluate([one], 7, 100, 100)
    assert e.evaluate([two], 8.1, 100, 100)


def test_srt_unit_and_crs():
    rows = parse_srt(
        "1\n00:00:00,200 --> 00:00:00,500\n[latitude: 28.1] [longitude: -67.3] [rel_alt: 9.3]",
        "DJI fixture",
    )
    assert rows[0]["start_ms"] == 200 and rows[0]["crs"] == "EPSG:4326"
    assert rows[0]["longitude"] == -67.3 and rows[0]["provenance"] == "DJI fixture"
