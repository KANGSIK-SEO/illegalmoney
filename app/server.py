from pathlib import Path
from flask import Flask, request, jsonify
from PIL import Image
import io
import os
from app.detector import AnomalyDetector

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/app/models/detector.pkl"))

detector = AnomalyDetector()
if MODEL_PATH.exists():
    detector = AnomalyDetector.load(MODEL_PATH)
    print(f"모델 로드 완료: {MODEL_PATH} (threshold={detector.threshold:.4f})")


def create_app(testing: bool = False) -> Flask:
    app = Flask(__name__)
    app.config['TESTING'] = testing

    @app.route('/health')
    def health():
        return jsonify({'status': 'healthy'})

    @app.route('/model/info')
    def model_info():
        return jsonify({
            'is_fitted': detector.is_fitted,
            'threshold': detector.threshold,
        })

    @app.route('/detect', methods=['POST'])
    def detect():
        if 'image' not in request.files:
            return jsonify({'error': '이미지 파일이 필요합니다.'}), 400

        if not detector.is_fitted:
            return jsonify({'error': '모델이 아직 학습되지 않았습니다.'}), 503

        file = request.files['image']
        image = Image.open(io.BytesIO(file.read()))

        score = detector.score(image)
        is_fake = detector.predict(image)
        verdict = '위작' if is_fake else '진품'

        return jsonify({
            'is_fake': is_fake,
            'score': round(score, 4),
            'verdict': verdict,
        })

    return app


if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    app = create_app()
    app.run(host='0.0.0.0', port=port, debug=False)
