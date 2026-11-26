#!/bin/bash

# Pakistani Law Assistant - Setup and Run Script

echo ""
echo "========================================"
echo "Pakistani Law Assistant - Setup"
echo "========================================"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed"
    echo "Please install Python 3.9+ from https://www.python.org/"
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo ""
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo ""

# Install requirements
echo "Installing dependencies (this may take a few minutes)..."
pip install -r requirements.txt
echo ""

# Check for model file
echo ""
echo "========================================"
echo "MODEL SETUP"
echo "========================================"
echo ""

if [ ! -d "models" ]; then
    mkdir models
    echo "Created 'models' folder"
fi

if [ ! -f models/*.gguf ]; then
    echo ""
    echo "WARNING: No GGUF model found in 'models' folder!"
    echo ""
    echo "Please download the Qwen 2.5 1.5B GGUF model from:"
    echo "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF"
    echo ""
    echo "And place the .gguf file in the 'models' folder"
    echo ""
    echo "After downloading the model, run this script again or run:"
    echo "    streamlit run app.py"
    echo ""
else
    echo "✓ Model file found!"
fi

echo ""
echo "========================================"
echo "Starting Pakistani Law Assistant..."
echo "========================================"
echo ""

# Run Streamlit app
streamlit run app.py
