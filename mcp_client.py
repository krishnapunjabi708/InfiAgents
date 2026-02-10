"""
MCP Client for connecting to the Bug Hunter MCP Server
Handles SSE transport communication with the existing server on port 8003
"""
import asyncio
import json
import logging
import threading
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import httpx
from concurrent.futures import Future
from queue import Queue

from config import config

logger = logging.getLogger(__name__)


@dataclass
class MCPDocument:
    """Represents a document retrieved from MCP server"""
    text: str
    score: float
    
    def __repr__(self):
        return f"MCPDocument(score={self.score:.3f}, text={self.text[:100]}...)"


class MCPClient:
    """
    Client for communicating with the FastMCP server.
    Uses the official MCP SDK with SSE transport.
    """
    
    def __init__(self, host: str = None, port: int = None):
        self.host = host or config.MCP_SERVER_HOST
        self.port = port or config.MCP_SERVER_PORT
        self.base_url = f"http://{self.host}:{self.port}"
        self._session = None
        self._read = None
        self._write = None
        logger.info(f"MCPClient initialized for {self.base_url}")
    
    async def __aenter__(self):
        await self._connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self._disconnect()
    
    async def _connect(self):
        """Establish SSE connection using MCP SDK"""
        try:
            from mcp.client.sse import sse_client
            from mcp import ClientSession
            
            # Create SSE transport to the server
            sse_url = f"{self.base_url}/sse"
            self._read, self._write = await sse_client(sse_url).__aenter__()
            
            # Create and initialize session
            self._session = ClientSession(self._read, self._write)
            await self._session.__aenter__()
            await self._session.initialize()
            
            logger.info("MCP SSE session established")
            
        except Exception as e:
            logger.error(f"Failed to establish MCP connection: {e}")
            self._session = None
    
    async def _disconnect(self):
        """Close the MCP session"""
        try:
            if self._session:
                await self._session.__aexit__(None, None, None)
        except:
            pass
    
    async def search_documents(self, query: str, top_k: int = None) -> List[MCPDocument]:
        """
        Search documents using the MCP server's search_documents tool.
        
        Args:
            query: Search query string
            top_k: Number of results to return (uses config default if not specified)
            
        Returns:
            List of MCPDocument objects with text and similarity scores
        """
        top_k = top_k or config.TOP_K_DOCUMENTS
        
        try:
            logger.info(f"MCP search_documents called with query: {query[:100]}...")
            
            if not self._session:
                logger.warning("No MCP session available")
                return []
            
            # Call the search_documents tool via MCP protocol
            result = await self._session.call_tool("search_documents", {"query": query})
            
            if result and result.content:
                # Parse the result - MCP returns content as list of TextContent
                docs = []
                for content in result.content:
                    if hasattr(content, 'text'):
                        try:
                            data = json.loads(content.text)
                            if isinstance(data, list):
                                for doc in data[:top_k]:
                                    docs.append(MCPDocument(
                                        text=doc.get("text", ""),
                                        score=doc.get("score", 0.0)
                                    ))
                        except json.JSONDecodeError:
                            pass
                
                logger.info(f"Retrieved {len(docs)} documents from MCP")
                return docs
            
            return []
            
        except Exception as e:
            logger.error(f"Error calling MCP search_documents: {e}")
            return []
    
    async def health_check(self) -> bool:
        """Check if MCP server is running by trying to connect"""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/sse", timeout=2.0)
                return True
        except httpx.ConnectError:
            return False
        except:
            return True


class MCPClientSync:
    """
    Synchronous wrapper for MCPClient using a persistent background event loop.
    This maintains the MCP session alive across multiple calls.
    """
    
    def __init__(self, host: str = None, port: int = None):
        self.host = host or config.MCP_SERVER_HOST
        self.port = port or config.MCP_SERVER_PORT
        self.base_url = f"http://{self.host}:{self.port}"
        
        # Background event loop and thread
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._session = None
        self._connected = False
        self._lock = threading.Lock()
    
    def _start_loop(self):
        """Start the background event loop"""
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()
    
    def connect(self) -> bool:
        """Connect to the MCP server"""
        if self._connected:
            return True
            
        try:
            # Create new event loop and thread
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=self._start_loop, daemon=True)
            self._thread.start()
            
            # Connect in the background loop
            future = asyncio.run_coroutine_threadsafe(self._async_connect(), self._loop)
            result = future.result(timeout=30)
            self._connected = result
            return result
            
        except Exception as e:
            logger.error(f"Failed to connect: {e}")
            return False
    
    async def _async_connect(self):
        """Async connect implementation"""
        try:
            from mcp.client.sse import sse_client
            from mcp import ClientSession
            
            sse_url = f"{self.base_url}/sse"
            
            # Store the context manager for cleanup
            self._sse_cm = sse_client(sse_url)
            self._read, self._write = await self._sse_cm.__aenter__()
            
            self._session = ClientSession(self._read, self._write)
            await self._session.__aenter__()
            await self._session.initialize()
            
            logger.info("MCP SSE session established (sync wrapper)")
            return True
            
        except Exception as e:
            logger.error(f"Failed to establish MCP connection: {e}")
            return False
    
    def disconnect(self):
        """Disconnect from the MCP server"""
        if self._loop and self._connected:
            try:
                future = asyncio.run_coroutine_threadsafe(self._async_disconnect(), self._loop)
                future.result(timeout=5)
            except:
                pass
            finally:
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._connected = False
    
    async def _async_disconnect(self):
        """Async disconnect implementation"""
        try:
            if self._session:
                await self._session.__aexit__(None, None, None)
            if hasattr(self, '_sse_cm'):
                await self._sse_cm.__aexit__(None, None, None)
        except:
            pass
    
    def search_documents(self, query: str, top_k: int = None) -> List[MCPDocument]:
        """Synchronous wrapper for search_documents"""
        if not self._connected:
            if not self.connect():
                return []
        
        try:
            future = asyncio.run_coroutine_threadsafe(
                self._async_search(query, top_k), 
                self._loop
            )
            return future.result(timeout=30)
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
    
    async def _async_search(self, query: str, top_k: int = None) -> List[MCPDocument]:
        """Async search implementation"""
        top_k = top_k or config.TOP_K_DOCUMENTS
        
        try:
            logger.info(f"MCP search_documents called with query: {query[:100]}...")
            
            if not self._session:
                return []
            
            result = await self._session.call_tool("search_documents", {"query": query})
            
            if result and result.content:
                docs = []
                for content in result.content:
                    if hasattr(content, 'text'):
                        try:
                            data = json.loads(content.text)
                            if isinstance(data, list):
                                for doc in data[:top_k]:
                                    docs.append(MCPDocument(
                                        text=doc.get("text", ""),
                                        score=doc.get("score", 0.0)
                                    ))
                        except json.JSONDecodeError:
                            pass
                
                logger.info(f"Retrieved {len(docs)} documents from MCP")
                return docs
            
            return []
            
        except Exception as e:
            logger.error(f"Error calling MCP search_documents: {e}")
            return []
    
    def health_check(self) -> bool:
        """Synchronous health check"""
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(f"{self.base_url}/sse", timeout=2.0)
                return True
        except httpx.ConnectError:
            return False
        except:
            return True


# Direct RAG retriever for when MCP server is not running
class DirectRAGRetriever:
    """
    Direct access to the RAG index when MCP server is unavailable.
    Falls back to using LlamaIndex directly.
    """
    
    def __init__(self):
        self.retriever = None
        self._initialized = False
    
    def initialize(self):
        """Initialize the direct retriever"""
        if self._initialized:
            return
        
        try:
            import os
            from pathlib import Path
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
            from llama_index.core import StorageContext, load_index_from_storage, Settings
            from llama_index.core.retrievers import VectorIndexRetriever
            
            # Find the server directory
            base_path = Path(__file__).parent.parent / "infy" / "server"
            
            embed_model = HuggingFaceEmbedding(
                model_name=str(base_path / "embedding_model")
            )
            Settings.embed_model = embed_model
            
            storage_context = StorageContext.from_defaults(
                persist_dir=str(base_path / "storage")
            )
            index = load_index_from_storage(storage_context=storage_context)
            self.retriever = VectorIndexRetriever(index=index, similarity_top_k=20)
            self._initialized = True
            logger.info("DirectRAGRetriever initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize DirectRAGRetriever: {e}")
            self._initialized = False
    
    def search(self, query: str, top_k: int = 5) -> List[MCPDocument]:
        """Search using direct RAG access"""
        if not self._initialized:
            self.initialize()
        
        if not self.retriever:
            return []
        
        try:
            nodes = self.retriever.retrieve(query)
            return [
                MCPDocument(text=node.get_text(), score=node.get_score())
                for node in nodes[:top_k]
            ]
        except Exception as e:
            logger.error(f"Direct RAG search error: {e}")
            return []


# Factory function to get the best available retriever
def get_retriever() -> 'MCPClientSync | DirectRAGRetriever':
    """Get the best available retriever (MCP or direct)"""
    mcp = MCPClientSync()
    if mcp.health_check():
        logger.info("Using MCP client for retrieval")
        return mcp
    else:
        logger.info("MCP unavailable, using direct RAG retriever")
        retriever = DirectRAGRetriever()
        retriever.initialize()
        return retriever
