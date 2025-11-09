#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VOXCONVERSE_DIR="$PROJECT_DIR/voxconverse"

DEV_ZIP_URL="https://www.robots.ox.ac.uk/~vgg/data/voxconverse/data/voxconverse_dev_wav.zip"
TEST_ZIP_URL="https://www.robots.ox.ac.uk/~vgg/data/voxconverse/data/voxconverse_test_wav.zip"

echo "Downloading VoxConverse dataset..."

# Clone the VoxConverse repository if it doesn't exist
if [ ! -d "$VOXCONVERSE_DIR" ]; then
    echo "Cloning VoxConverse repository..."
    git clone https://github.com/joonson/voxconverse.git "$VOXCONVERSE_DIR"
else
    echo "VoxConverse repository already exists at $VOXCONVERSE_DIR"
fi

# Create dev and test directories if they don't exist
mkdir -p "$VOXCONVERSE_DIR/dev"
mkdir -p "$VOXCONVERSE_DIR/test"

# Download and extract dev audio data
echo "Downloading dev audio data..."
DEV_ZIP="$VOXCONVERSE_DIR/voxconverse_dev_wav.zip"
if [ ! -f "$DEV_ZIP" ]; then
    curl -L -o "$DEV_ZIP" "$DEV_ZIP_URL"
else
    echo "Dev zip already exists, skipping download"
fi

echo "Extracting dev audio data..."
unzip -o "$DEV_ZIP" -d "$VOXCONVERSE_DIR/dev_temp"

# Move wav files to dev directory
echo "Moving dev wav files..."
mv "$VOXCONVERSE_DIR/dev_temp/audio"/*.wav "$VOXCONVERSE_DIR/dev/"
rm -rf "$VOXCONVERSE_DIR/dev_temp"
rm "$DEV_ZIP"

# Download and extract test audio data
echo "Downloading test audio data..."
TEST_ZIP="$VOXCONVERSE_DIR/voxconverse_test_wav.zip"
if [ ! -f "$TEST_ZIP" ]; then
    curl -L -o "$TEST_ZIP" "$TEST_ZIP_URL"
else
    echo "Test zip already exists, skipping download"
fi

echo "Extracting test audio data..."
unzip -o "$TEST_ZIP" -d "$VOXCONVERSE_DIR/test_temp"

# Move wav files to test directory
echo "Moving test wav files..."
mv "$VOXCONVERSE_DIR/test_temp/audio"/*.wav "$VOXCONVERSE_DIR/test/"
rm -rf "$VOXCONVERSE_DIR/test_temp"
rm "$TEST_ZIP"

echo "VoxConverse dataset download complete!"
echo "Dev files: $VOXCONVERSE_DIR/dev"
echo "Test files: $VOXCONVERSE_DIR/test"
