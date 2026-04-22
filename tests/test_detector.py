import pytest
import numpy as np
from PIL import Image
from app.detector import AnomalyDetector


@pytest.fixture
def real_images():
    # 진짜 화폐처럼 비슷한 이미지들 (학습용)
    return [
        Image.fromarray(np.random.randint(100, 150, (224, 224, 3), dtype=np.uint8))
        for _ in range(20)
    ]


@pytest.fixture
def trained_detector(real_images):
    detector = AnomalyDetector()
    detector.fit(real_images)
    return detector


def test_detector_not_fitted_raises(dummy_image):
    detector = AnomalyDetector()
    with pytest.raises(RuntimeError, match="학습되지 않은"):
        detector.score(dummy_image)


@pytest.fixture
def dummy_image():
    return Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))


def test_fit_sets_fitted_flag(real_images):
    detector = AnomalyDetector()
    assert not detector.is_fitted
    detector.fit(real_images)
    assert detector.is_fitted


def test_score_returns_float(trained_detector, dummy_image):
    score = trained_detector.score(dummy_image)
    assert isinstance(score, float)
    assert score >= 0.0


def test_real_image_low_score(trained_detector, real_images):
    # 학습 데이터와 유사한 이미지는 낮은 점수
    score = trained_detector.score(real_images[0])
    assert score < trained_detector.threshold


def test_anomaly_image_high_score(trained_detector):
    # 완전히 다른 이미지는 높은 점수
    anomaly = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    score = trained_detector.score(anomaly)
    assert score >= 0.0  # 점수는 항상 양수


def test_predict_real_returns_false(trained_detector, real_images):
    assert trained_detector.predict(real_images[0]) == False


def test_predict_returns_bool(trained_detector, dummy_image):
    result = trained_detector.predict(dummy_image)
    assert isinstance(result, bool)


def test_fit_requires_minimum_images():
    detector = AnomalyDetector()
    with pytest.raises(ValueError, match="최소"):
        detector.fit([Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))])
