"""
tests/test_demo.py: Automated verification for demo.py (inference, episode replay, and HTTP API).
"""

import concurrent.futures
import json
import threading
import urllib.error
import urllib.request

from demo import (
    DemoHTTPServer,
    load_demo_model,
    make_handler,
    predict_sensor_case,
    simulate_comparison_episode,
)


def test_predict_sensor_case_edge_behaviors():
    """Verify DQN suppresses thermal false alarms and catches PIR-missed close intrusions."""
    model = load_demo_model(seed=42)

    false_alarm = predict_sensor_case(
        model, hour=14, pir=1, distance=4.3, battery=0.70, true_event="none"
    )
    assert false_alarm["policies"]["DQN"]["alert"] == 0
    assert false_alarm["policies"]["DQN"]["outcome"] == "TN"

    stealth_intruder = predict_sensor_case(
        model, hour=2, pir=0, distance=1.3, battery=0.70, true_event="human"
    )
    assert stealth_intruder["policies"]["DQN"]["alert"] == 1
    assert stealth_intruder["policies"]["DQN"]["outcome"] == "TP"


def test_simulate_comparison_episode_and_http_api():
    """Verify synchronized episode replay and live web dashboard HTTP endpoints."""
    model = load_demo_model(seed=42)
    sim = simulate_comparison_episode(model, scenario="benchmark", seed=42, episode_len=50)
    assert set(sim["policies"].keys()) == {"DQN", "Fixed tau_c (0.65)", "Always 0.3"}
    for pol_res in sim["policies"].values():
        assert len(pol_res["return_trace"]) == pol_res["length"] + 1
        assert len(pol_res["battery_trace"]) == pol_res["length"] + 1

    server = DemoHTTPServer(("127.0.0.1", 0), make_handler(model))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "NETRA-RL" in html

        req1 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/predict",
            data=json.dumps({"hour": 14, "pir": 1, "distance": 4.3, "battery": 0.7, "true_event": "none"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=5) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert len(payload["q_values"]) == 7

        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/simulate",
            data=json.dumps({"scenario": "harsh_weather", "seed": 100, "episode_len": 40}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5) as resp:
            assert resp.status == 200
            sim_payload = json.loads(resp.read().decode("utf-8"))
            assert sim_payload["scenario"] == "harsh_weather"
            assert sim_payload["seed"] == 100
            assert sim_payload["gen_seed"] == 100
            assert sim_payload["n_rows"] == 5000

        req3 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/simulate",
            data=json.dumps({"scenario": "benchmark", "seed": 42, "data_seed": 7777, "episode_len": 40}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req3, timeout=5) as resp:
            assert resp.status == 200
            sim_payload2 = json.loads(resp.read().decode("utf-8"))
            assert sim_payload2["seed"] == 42
            assert sim_payload2["gen_seed"] == 7777

        bad_seed_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/simulate",
            data=json.dumps({"scenario": "benchmark", "seed": 99999}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_seed_req, timeout=5)
            raise AssertionError("Expected HTTP 400 for unsupported seed")
        except urllib.error.HTTPError as err:
            assert err.code == 400

        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/predict",
            data=json.dumps({"hour": "not-a-number"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req, timeout=5)
            raise AssertionError("Expected HTTP 400 for malformed parameters")
        except urllib.error.HTTPError as err:
            assert err.code == 400

        def _hit(i: int):
            r = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/predict",
                data=json.dumps({"hour": i % 24, "pir": i % 2, "distance": 1.0 + (i % 4), "battery": 0.6}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_hit, range(20)))
        assert len(results) == 20
        assert all("policies" in r for r in results)
    finally:
        server.shutdown()
        server.server_close()
