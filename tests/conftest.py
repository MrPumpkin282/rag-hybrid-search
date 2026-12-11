"""Pytest configuration for mocked tests."""
import sys
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Disable any real API calls
import os
os.environ["GROQ_API_KEY"] = "test"
os.environ["NVIDIA_API_KEY"] = "test"
os.environ["OLLAMA_BASE_URL"] = "http://localhost:11434"