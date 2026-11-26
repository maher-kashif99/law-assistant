import streamlit as st
from pathlib import Path
import requests
import json
from src.config import (
    MODEL_PATH,
    LLM_CONFIG,
    SYSTEM_PROMPT,
    USE_LM_STUDIO,
    LM_STUDIO_API_URL,
)

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

# Lazy imports for local model (only needed if USE_LM_STUDIO=False)
torch = None
AutoModelForCausalLM = None
AutoTokenizer = None
PeftModel = None
Llama = None


@st.cache_resource
def load_lm_studio_model():
    """Load model via LM Studio API"""
    try:
        # Test connection to LM Studio
        response = requests.get(f"{LM_STUDIO_API_URL}/models", timeout=5)
        response.raise_for_status()
        
        client = OpenAI(api_key="not-needed", base_url=LM_STUDIO_API_URL)
        
        # Verify we can list models
        models = client.models.list()
        
        return {"type": "lm_studio", "client": client, "api_url": LM_STUDIO_API_URL}
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Cannot connect to LM Studio at {LM_STUDIO_API_URL}\n\n"
            f"Make sure:\n"
            f"1. LM Studio is running\n"
            f"2. Server is started (green 'Start Server' button)\n"
            f"3. Model is loaded in LM Studio"
        )
    except Exception as e:
        raise RuntimeError(f"Failed to connect to LM Studio: {str(e)}")


@st.cache_resource
def load_local_model():
    """Load the Qwen 2.5 1.5B GGUF model locally"""
    global Llama
    try:
        from llama_cpp import Llama as LlamaClass
        Llama = LlamaClass
    except ImportError:
        raise ImportError(
            "llama-cpp-python not installed. Install with:\n"
            "pip install llama-cpp-python"
        )
    
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}\n"
            f"Please download the Qwen 2.5 coder 1.5B Instruct GGUF model and place it in the models folder."
        )
    
    try:
        model = Llama(
            model_path=str(MODEL_PATH),
            **LLM_CONFIG,
            verbose=False
        )
        return {"type": "local", "model": model}
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {str(e)}")


def load_model():
    """Load model based on configuration."""
    if USE_LM_STUDIO:
        return load_lm_studio_model()
    return load_local_model()


def generate_response(model_info, user_query: str, context: str = "") -> str:
    """
    Generate response from the model
    
    Args:
        model_info: Model info dict from load_model()
        user_query: User's question or query
        context: Additional context from law database
    
    Returns:
        Model's response
    """
    if model_info["type"] == "lm_studio":
        return _generate_lm_studio_response(model_info["client"], user_query, context)
    if model_info["type"] == "hf":
        return _generate_hf_response(model_info["model"], model_info["tokenizer"], user_query, context)
    return _generate_local_response(model_info["model"], user_query, context)


def _generate_hf_response(model, tokenizer, user_query: str, context: str = "") -> str:
    # Lazy imports for HuggingFace model
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    if context:
        prompt = f"""System: {SYSTEM_PROMPT}

Context from Pakistani Law Database:
{context}

User Query: {user_query}

Answer:"""
    else:
        prompt = f"""System: {SYSTEM_PROMPT}

User Query: {user_query}

Answer:"""

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=LLM_CONFIG.get("n_ctx", 2048))
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    output_tokens = model.generate(
        **inputs,
        max_new_tokens=LLM_CONFIG["max_tokens"],
        temperature=LLM_CONFIG["temperature"],
        top_p=LLM_CONFIG["top_p"],
        do_sample=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    response = tokenizer.decode(output_tokens[0], skip_special_tokens=True)
    return response[len(prompt) :].strip() if response.startswith(prompt) else response.strip()


def _generate_lm_studio_response(client, user_query: str, context: str = "") -> str:
    """Generate response using LM Studio API"""
    try:
        if context:
            messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": f"""Context from Pakistani Law Database:
{context}

User Query: {user_query}

Provide a detailed and accurate response based on the law information provided."""
                }
            ]
        else:
            messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_query
                }
            ]
        
        response = client.chat.completions.create(
            model="local-model",  # LM Studio uses this default name
            messages=messages,
            temperature=LLM_CONFIG["temperature"],
            top_p=LLM_CONFIG["top_p"],
            max_tokens=LLM_CONFIG["max_tokens"],
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error generating response: {str(e)}"


def _generate_local_response(model, user_query: str, context: str = "") -> str:
    """Generate response using local GGUF model"""
    if context:
        prompt = f"""System: {SYSTEM_PROMPT}

Context from Pakistani Law Database:
{context}

User Query: {user_query}

Provide a detailed and accurate response based on the law information provided."""
    else:
        prompt = f"""System: {SYSTEM_PROMPT}

User Query: {user_query}

Provide a detailed and accurate response about Pakistani law."""
    
    try:
        response = model(
            prompt,
            max_tokens=512,
            temperature=0.7,
            top_p=0.9,
            stop=["User:", "System:"],
        )
        return response['choices'][0]['text'].strip()
    except Exception as e:
        return f"Error generating response: {str(e)}"

