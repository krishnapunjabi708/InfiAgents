"""
Configuration settings for the Bug Hunter system
"""
import os
from dataclasses import dataclass
from typing import Optional

@dataclass
class Config:
    """Global configuration for Bug Hunter"""
    
    # MCP Server Configuration
    MCP_SERVER_HOST: str = "localhost"
    MCP_SERVER_PORT: int = 8003
    MCP_TRANSPORT: str = "sse"  # Server-Sent Events
    
    # LLM Configuration (Gemini Free Tier)
    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")
    GEMINI_MODEL: str = "gemini-2.5-flash"
    
    # Fallback to OpenAI if Gemini unavailable
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL: str = "gpt-3.5-turbo"
    
    # File Paths
    INPUT_CSV: str = "C:\\Users\\SWARAJ PAWAR\\Downloads\\infenion_day_2\\infy\\samples.csv"
    OUTPUT_CSV: str = "../output.csv"
    
    # RAG Configuration
    TOP_K_DOCUMENTS: int = 5  # Number of docs to retrieve from MCP
    
    # Bug Detection Configuration
    CONFIDENCE_THRESHOLD: float = 0.7
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "bug_hunter.log"

# Global config instance
config = Config()
