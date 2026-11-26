import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

# ===== MODEL CONFIGURATION =====
# Choose one of two options:
# Option 1: LM STUDIO (Recommended if you have LM Studio)
USE_LM_STUDIO = True
LM_STUDIO_API_URL = "http://localhost:1234/v1"  # Default LM Studio API

# Option 2: Local GGUF (if not using LM Studio)
MODEL_PATH = MODELS_DIR / "Qwen2.5-Coder-1.5B-Instruct-Q8_0.gguf"
MODEL_NAME = "Qwen2.5-Coder-1.5B-Instruct-Q8_0"

# LLM parameters
BASE_MODEL_NAME = "Qwen/Qwen-2.5-coder-1.5b-Instruct"

# LLM parameters
LLM_CONFIG = {
    "n_gpu_layers": -1,  # Use GPU if available (local GGUF only)
    "n_ctx": 2048,  # Context window
    "n_threads": 8,
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 512,
}

# Data paths
LAW_DATA_CSV = DATA_DIR / "pakistan_law_sections.csv"
FAMILY_LAW_CSV = DATA_DIR / "family_law.csv"
CRIMINAL_LAW_CSV = DATA_DIR / "criminal_law.csv"
PROPERTY_LAW_CSV = DATA_DIR / "property_law.csv"
KEYWORDS_CSV = DATA_DIR / "keywords.csv"

# Dataset selection options
LAW_DATASETS = {
    "Default Sections": [LAW_DATA_CSV],
    "Family Law": [FAMILY_LAW_CSV],
    "Criminal Law": [CRIMINAL_LAW_CSV],
    "Property Law": [PROPERTY_LAW_CSV],
    "Combined Legal Sections": [LAW_DATA_CSV, FAMILY_LAW_CSV, CRIMINAL_LAW_CSV, PROPERTY_LAW_CSV],
    "Keywords": [KEYWORDS_CSV],
}
KEYWORD_DATASET_NAME = "Keywords"
DATASET_OPTIONS = list(LAW_DATASETS.keys())
DEFAULT_DATASET = "Combined Legal Sections"

# Streamlit config
PAGE_CONFIG = {
    "page_title": "Pakistani Law Assistant",
    "page_icon": "⚖️",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}

# System prompt for the model
SYSTEM_PROMPT = """You are an expert Pakistani legal assistant specialized in Pakistan Penal Code. 
You provide accurate information about crimes, sections, punishments, and legal procedures in Pakistan.
Your responses should be clear, concise, and based on actual Pakistani law.
Always reference specific section numbers and relevant punishments when applicable."""
