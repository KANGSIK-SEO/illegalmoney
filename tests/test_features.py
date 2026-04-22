import pytest
import numpy as np
from PIL import Image
from app.features import FeatureExtractor


@pytest.fixture
def extractor():
    return FeatureExtractor()


@pytest.fixture
def dummy_image():
    return Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))


def test_extractor_output_shape(extractor, dummy_image):
    features = extractor.extract(dummy_image)
    assert features.shape == (512,)


def test_extractor_output_is_normalized(extractor, dummy_image):
    features = extractor.extract(dummy_image)
    assert features.dtype == np.float32


def test_same_image_same_features(extractor, dummy_image):
    f1 = extractor.extract(dummy_image)
    f2 = extractor.extract(dummy_image)
    np.testing.assert_array_almost_equal(f1, f2)


def test_different_images_different_features(extractor):
    img1 = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    img2 = Image.fromarray(np.ones((224, 224, 3), dtype=np.uint8) * 255)
    f1 = extractor.extract(img1)
    f2 = extractor.extract(img2)
    assert not np.allclose(f1, f2)
