
#!/bin/bash

set -e

echo "Updating Raspberry Pi..."
sudo apt update
sudo apt upgrade -y

echo "Installing system dependencies..."
sudo apt install -y \
    python3 \
    python3-pip \
    python3-venv \
    ffmpeg \
    libatlas-base-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev

echo "Creating virtual environment..."
python3 -m venv --system-site-packages .venv

echo "Activating virtual environment..."
source .venv/bin/activate

echo "Installing Python dependencies..."
pip install --upgrade pip
pip install -r pi.txt

echo "Installation completed!"
