import pytest
import io
import json
import numpy as np
from PIL import Image
from unittest.mock import patch, MagicMock
from app.server import create_app


@pytest.fixture
def app():
    app = create_app(testing=True)
    return app


@pytest.fixture
def client(app):
    return app.test_client()


def image_bytes(color=(100, 120, 130)):
    img = Image.fromarray(
        np.full((224, 224, 3), color, dtype=np.uint8)
    )
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    buf.seek(0)
    return buf


def test_health_returns_200(client):
    res = client.get('/health')
    assert res.status_code == 200
    data = json.loads(res.data)
    assert data['status'] == 'healthy'


def test_detect_without_file_returns_400(client):
    res = client.post('/detect')
    assert res.status_code == 400


def test_detect_returns_result_fields(client):
    with patch('app.server.detector') as mock_detector:
        mock_detector.is_fitted = True
        mock_detector.score.return_value = 0.3
        mock_detector.predict.return_value = False

        res = client.post('/detect', data={
            'image': (image_bytes(), 'test.jpg')
        }, content_type='multipart/form-data')

        assert res.status_code == 200
        data = json.loads(res.data)
        assert 'is_counterfeit' in data
        assert 'score' in data
        assert 'verdict' in data


def test_detect_model_not_ready_returns_503(client):
    with patch('app.server.detector') as mock_detector:
        mock_detector.is_fitted = False
        res = client.post('/detect', data={
            'image': (image_bytes(), 'test.jpg')
        }, content_type='multipart/form-data')
        assert res.status_code == 503


def test_model_info_returns_status(client):
    res = client.get('/model/info')
    assert res.status_code == 200
    data = json.loads(res.data)
    assert 'is_fitted' in data
    assert 'threshold' in data
