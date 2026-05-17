from pathlib import Path
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)
TEST_IMAGE = Path("..") / "tests" / "tests_files" / "L32_D0.0821_V0.3536_tb0.7561_tp0.5453_tn0.0000_tpn0.0000_J0.2500_results.jpg"


def test_read_api_is_running():
    response = client.get("/")
    assert response.status_code == 200


def test_api_send_422_on_invalid_request():
    response = client.post("/calculate-parameters")
    assert response.status_code == 422


def test_api_predict_parameters():
    with open(TEST_IMAGE, "rb") as f:
        binary = f.read()
    files = {"file": (TEST_IMAGE.name, binary, "image/jpeg")}
    response = client.post("/calculate-parameters", files=files)
    result = response.json()
    assert response.status_code == 200
    assert "params" in result
    assert len(result["params"]) == 4
    assert set(result["params"].keys()) == {"D", "V", "tb", "tp"}
