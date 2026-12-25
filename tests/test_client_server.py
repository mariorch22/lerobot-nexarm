"""Client payloads against the real server app (mock model): the wire contract end to end."""

from fastapi.testclient import TestClient

from nexarm_client.loop import Client
from nexarm_client.robots import KEYS, FakeRobot
from nexarm_server.app import create_app
from nexarm_server.models import MockModel


class Robot(FakeRobot):
    def __init__(self):
        super().__init__()
        self.sent = []

    def send_action(self, action):
        self.sent.append([action[key] for key in KEYS])
        return super().send_action(action)


def test_client_against_the_mock_server():
    api = TestClient(create_app(MockModel))
    while api.get("/health").json()["status"] == "loading":
        pass
    statuses = []

    def predict(task, frames):
        response = api.post("/predict", json={"task": task, "frames": frames})
        statuses.append(response.status_code)
        if len(statuses) == 3:
            raise OSError("stop after two plans")
        return response.json()

    robot = Robot()
    Client(robot, predict, "pick up the block", fps=2000, execute=True).run()
    assert statuses == [200, 200, 200]  # also the eight-frame request with real commands is accepted
    assert robot.sent == [[0.0, 0.0, 0.0, 0.0, 0.0, 50.0]] * 64  # the mock repeats the state
