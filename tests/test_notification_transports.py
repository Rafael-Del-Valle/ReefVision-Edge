def test_real_local_tls_peers_confirm_event_body_and_compact_uplink():
    from scripts.study_notifications import study

    result = study()
    assert result["outbox_delivered"] == 4
    assert result["lorawan_payload_bytes"] == 14
    events = {r["kind"]: r for r in result["receipts"]}
    assert events["mqtt"]["qos"] == 1 and events["mqtt"]["topic"] == "edge/events"
    assert events["smtp"]["recipient"] == "recipient@fixture.invalid"
    assert all(r["auth"] and r["tls"] in {"TLSv1.2", "TLSv1.3"} for r in result["receipts"])
