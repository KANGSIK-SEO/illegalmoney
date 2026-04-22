# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ResNet18 가중치를 빌드 시점에 다운로드 (런타임에 외부 네트워크 불필요)
RUN python -c "from torchvision.models import resnet18, ResNet18_Weights; resnet18(weights=ResNet18_Weights.DEFAULT)"


# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL maintainer="kangsikseoul@gmail.com"
LABEL description="Currency Anomaly Detector"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    APP_ENV=production \
    PORT=5000 \
    # torch가 홈 디렉토리 대신 /app/.cache 에 캐시 저장
    TORCH_HOME=/app/.cache/torch

# 최소 패키지만 설치
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/* && \
    # non-root 사용자 생성 (로그인 셸 없음)
    useradd --no-create-home --shell /usr/sbin/nologin appuser

# builder에서 설치된 패키지 복사
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
# builder에서 다운로드한 ResNet18 가중치 복사 (런타임에 외부 네트워크 차단 가능)
COPY --from=builder /root/.cache/torch /app/.cache/torch

WORKDIR /app

# 앱 코드 복사 (소유자: appuser)
COPY --chown=appuser:appuser app/ ./app/

# 모델 저장 디렉토리 (볼륨 마운트 포인트)
RUN mkdir -p /app/models && chown appuser:appuser /app/models

# appuser로 전환 (root 권한 포기)
USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

EXPOSE ${PORT}

CMD ["python", "-m", "app.server"]
