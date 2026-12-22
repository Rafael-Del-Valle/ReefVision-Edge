from reefvision_edge.field_events import Tracker


def test_camera_tracker_keeps_mask_nms_order_and_ids_at_provider_near_ties() -> None:
    def initial(left: float, right: float, masks: bool) -> list[dict]:
        objects = [
            {"class_name": "foreground", "score": p, "box": [x, 0, x + 2, 2]}
            for x, p in ((0, left), (90, right))
        ]
        if masks:
            for o in objects:
                o["raster"] = {"shape": [40, 40]}
        return Tracker(8).update(objects, 1.0)

    for a, b in ((0.00218250, 0.00218360), (0.00218361, 0.00218251)):
        tracked = initial(a, b, True)
        assert [(o["box"][0], o["track_id"]) for o in tracked] == [(0, "local-1"), (90, "local-2")]
        assert [o["score"] for o in tracked] == [a, b]
    assert initial(0.00218250, 0.00218360, False)[0]["box"][0] == 90
    assert initial(0.00218250, 0.00219000, True)[0]["box"][0] == 90
