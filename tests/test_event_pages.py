from fastapi.testclient import TestClient

from reefvision_edge.app import create_app
from reefvision_edge.config import Settings


def test_event_cursor_preserves_ties_and_run_membership_after_new_arrivals(tmp_path):
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 40100)) as client:
        journal = app.state.field.j

        def add(start, end, time):
            with journal.connection() as db:
                db.executemany(
                    "INSERT INTO field_events VALUES (?,?,?,?,?,?,'unreviewed','{}',NULL)",
                    [
                        (
                            f"{i:032x}",
                            "left" if i % 2 else "right",
                            "camera",
                            time,
                            "observation",
                            "info",
                        )
                        for i in range(start, end)
                    ],
                )

        add(1, 604, 10)
        route = "/api/projects/events"
        assert len(client.get(route).json()) == 500
        first = client.get(route, params={"limit": 50}).json()
        assert len(first) == 50
        add(604, 610, 11)
        collected = list(first)
        while len(collected) < 603:
            response = client.get(route, params={"before": collected[-1]["id"], "limit": 50})
            assert response.status_code == 200
            page = response.json()
            assert page
            collected.extend(page)
        assert [row["id"] for row in collected] == [f"{i:032x}" for i in range(603, 0, -1)]
        filtered = client.get(route, params={"run_id": "right", "limit": 5}).json()
        assert len(filtered) == 5 and all(r["run"] == "right" for r in filtered)
        assert (
            client.get(route, params={"before": filtered[-1]["id"], "run_id": "left"}).status_code
            == 404
        )
        assert client.get(route, params={"before": "missing"}).status_code == 404
        assert client.get(route, params={"limit": 501}).status_code == 422
