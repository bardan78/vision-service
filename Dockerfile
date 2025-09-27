# =================================================================================
# ETAP 1: BUILDER - Instalacja zależności w optymalnej kolejności
# Używamy wersji CUDA 12.9.1 z cuDNN 9, aby dopasować się do wymagań onnxruntime-gpu.
# =================================================================================
FROM nvidia/cuda:12.9.1-cudnn-devel-ubuntu22.04 AS builder

# Ustawienia globalne
ENV TZ=Europe/Warsaw
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# --- Warstwa 1: Zależności systemowe ---
RUN apt-get update && apt-get install -y --no-install-recommends \
    tzdata \
    python3.11 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- Warstwa 2: Ciężkie zależności Python ---
# Instalujemy konkretną, stabilną wersję onnxruntime-gpu, kompatybilną z cuDNN 8.
# Używamy specjalnego indeksu Microsoftu, aby pobrać wersję 1.18.1
# zbudowaną specjalnie dla środowiska CUDA 12.x.
RUN python3.11 -m pip install --no-cache-dir --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/ onnxruntime-gpu==1.18.1

# --- Warstwa 3: Pozostałe zależności ---
COPY requirements.txt .
RUN python3.11 -m pip install --no-cache-dir -r requirements.txt

# =================================================================================
# ETAP 2: FINAL - Stworzenie lekkiego obrazu produkcyjnego
# =================================================================================
FROM nvidia/cuda:12.9.1-cudnn-runtime-ubuntu22.04

ENV TZ=Europe/Warsaw
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Instalujemy minimalny zestaw bibliotek systemowych potrzebnych dla OpenCV i Pythona.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tzdata \
    python3.11 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Kopiujemy zainstalowane pakiety Python z etapu "builder"
COPY --from=builder /usr/local/lib/python3.11/dist-packages /usr/local/lib/python3.11/dist-packages

# Kopiujemy również pliki wykonywalne (jak uvicorn), które pip instaluje w /usr/local/bin
COPY --from=builder /usr/local/bin /usr/local/bin

# Kopiujemy kod aplikacji na samym końcu, aby wykorzystać cache
# Kopiujemy go na samym końcu, aby zmiany w kodzie nie unieważniały cache'u zależności.
COPY . .

# Uruchamiamy aplikację
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
