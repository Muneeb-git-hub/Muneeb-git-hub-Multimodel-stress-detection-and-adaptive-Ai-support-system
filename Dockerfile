# Stage 1: Get OpenFace binaries
FROM algebr/openface:latest AS openface_builder

# Stage 2: Final Image
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install System Dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    curl \
    git \
    ca-certificates \
    bzip2 \
    octave \
    liboctave-dev \
    ffmpeg \
    libsm6 \
    libxext6 \
    build-essential \
    libopenblas-dev \
    liblapack-dev \
    pkg-config \
    libavformat-dev \
    libavcodec-dev \
    libavdevice-dev \
    libavutil-dev \
    libswscale-dev \
    libswresample-dev \
    libavfilter-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy OpenFace binaries from Stage 1
# Note: algebr/openface builds binaries into /home/openface-build/build/bin
COPY --from=openface_builder /home/openface-build /opt/openface
ENV PATH="/opt/openface/build/bin:${PATH}"

# Clone COVAREP
RUN git clone https://github.com/covarep/covarep.git /opt/covarep

# Install Miniconda
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh && \
    bash miniconda.sh -b -p /opt/miniconda3 && \
    rm miniconda.sh

ENV PATH="/opt/miniconda3/bin:${PATH}"

# Install Python 3.10 and Create Environment
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \
    conda create -y -n mosei_env python=3.10 pip && \
    conda clean -a -y

ENV PATH="/opt/miniconda3/envs/mosei_env/bin:${PATH}"

# Setup application
WORKDIR /app
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=1000 --upgrade pip setuptools wheel && \
    pip install --default-timeout=1000 -r requirements.txt

# Create necessary directories
RUN mkdir -p /app/models /app/uploads /app/app

# Copy application files
COPY app/ /app/app/
COPY .env /app/.env

EXPOSE 8000

# Run FastAPI server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
