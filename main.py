"""
Infineon Agentic Bug Hunter - Main Orchestrator
Production-Ready Multi-Agent System

This is the main entry point that:
1. Loads the input dataset (samples.csv)
2. Coordinates Bug Detector and Explainer agents
3. Uses MCP server for documentation retrieval
4. Outputs results to output.csv

Evaluation Criteria Targets:
- Accuracy of Bug Detection (40%)
- Bug Explanations with Documentation Reference (30%)
- Agents/MCP Utilization (30%)
"""
import os
import sys
import logging
import pandas as pd
from pathlib import Path

# Load environment variables from .env file (in parent directory)
from dotenv import load_dotenv
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)
print(f"[INFO] Loaded .env from: {env_path}")
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import csv
import argparse
import json

# Add code directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import config
from bug_detector import BugDetectorAgent, BugDetectionResult
from explainer import ExplainerAgent, ExplanationResult
from mcp_client import MCPClientSync, DirectRAGRetriever, get_retriever

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(config.LOG_FILE, mode='a')
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class ProcessingResult:
    """Result for a single code sample"""
    id: int
    bug_line: int
    explanation: str
    confidence: float
    bug_type: str
    mcp_docs_used: int
    processing_time: float


class BugHunterOrchestrator:
    """
    Main orchestrator that coordinates the multi-agent bug hunting system.
    
    Architecture:
    ┌─────────────────────────────────────────────────────────┐
    │                    ORCHESTRATOR                         │
    │  ┌─────────────┐   ┌─────────────┐   ┌──────────────┐  │
    │  │ Data Loader │──▶│Bug Detector │──▶│  Explainer   │  │
    │  └─────────────┘   └──────┬──────┘   └──────┬───────┘  │
    │                           │                  │          │
    │                           ▼                  ▼          │
    │                    ┌─────────────────────────────┐      │
    │                    │       MCP Client            │      │
    │                    │   (Document Retrieval)      │      │
    │                    └─────────────────────────────┘      │
    └─────────────────────────────────────────────────────────┘
    """
    
    def __init__(self, use_mcp: bool = True, use_llm: bool = True, verbose: bool = False):
        """
        Initialize the orchestrator.
        
        Args:
            use_mcp: Whether to use MCP server for document retrieval
            use_llm: Whether to use LLM for explanations (False = rule-based)
            verbose: Enable verbose logging
        """
        self.use_mcp = use_mcp
        self.use_llm = use_llm
        self.verbose = verbose
        
        if verbose:
            logging.getLogger().setLevel(logging.DEBUG)
        
        logger.info("=" * 60)
        logger.info("Infineon Agentic Bug Hunter - Starting...")
        logger.info("=" * 60)
        
        # Initialize agents
        self.bug_detector = BugDetectorAgent()
        
        # Initialize MCP client
        self.mcp_client = None
        if use_mcp:
            self._init_mcp_client()
        
        self.explainer = ExplainerAgent(self.mcp_client, use_llm=use_llm)
        
        # Statistics
        self.stats = {
            "total_processed": 0,
            "successful": 0,
            "failed": 0,
            "mcp_calls": 0,
            "avg_confidence": 0.0
        }
    
    def _init_mcp_client(self):
        """Initialize MCP client with fallback to direct RAG"""
        try:
            # Try MCP client first
            mcp = MCPClientSync()
            if mcp.health_check():
                # Actually connect to MCP server
                if mcp.connect():
                    self.mcp_client = mcp
                    logger.info(f"Connected to MCP server at {config.MCP_SERVER_HOST}:{config.MCP_SERVER_PORT}")
                else:
                    logger.warning("MCP connection failed, using direct RAG retriever")
                    self.mcp_client = DirectRAGRetriever()
                    self.mcp_client.initialize()
            else:
                logger.warning("MCP server not available, using direct RAG retriever")
                self.mcp_client = DirectRAGRetriever()
                self.mcp_client.initialize()
        except Exception as e:
            logger.warning(f"MCP initialization failed: {e}, using direct RAG")
            self.mcp_client = DirectRAGRetriever()
            self.mcp_client.initialize()
    
    def load_dataset(self, filepath: str = None) -> pd.DataFrame:
        """
        Load the input dataset.
        
        Args:
            filepath: Path to the CSV file
            
        Returns:
            DataFrame with the dataset
        """
        filepath = filepath or config.INPUT_CSV
        
        # Resolve relative path
        if not os.path.isabs(filepath):
            filepath = os.path.join(os.path.dirname(__file__), filepath)
        
        logger.info(f"Loading dataset from: {filepath}")
        
        try:
            df = pd.read_csv(filepath)
            logger.info(f"Loaded {len(df)} samples")
            logger.info(f"Columns: {list(df.columns)}")
            return df
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise
    
    def process_sample(
        self,
        sample_id: int,
        buggy_code: str,
        correct_code: str,
        context: str = "",
        original_explanation: str = ""
    ) -> ProcessingResult:
        """
        Process a single code sample through the agent pipeline.
        
        Args:
            sample_id: Unique ID of the sample
            buggy_code: The buggy code snippet
            correct_code: The correct code snippet
            context: Additional context
            original_explanation: Original explanation from dataset
            
        Returns:
            ProcessingResult with bug line and explanation
        """
        start_time = datetime.now()
        
        try:
            # Step 1: Bug Detection
            logger.debug(f"Processing sample {sample_id}...")
            detection = self.bug_detector.detect(
                buggy_code=buggy_code,
                correct_code=correct_code,
                context=context
            )
            
            # Step 2: Explanation Generation (with MCP and documentation reference)
            explanation_result = self.explainer.explain(
                detection=detection,
                context=context,
                original_explanation=original_explanation,
                topic_id=detection.topic_id  # Pass topic_id for documentation reference
            )
            
            if explanation_result.mcp_docs_used > 0:
                self.stats["mcp_calls"] += 1
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            result = ProcessingResult(
                id=sample_id,
                bug_line=detection.bug_line,
                explanation=explanation_result.explanation,
                confidence=detection.confidence,
                bug_type=detection.bug_type.value,
                mcp_docs_used=explanation_result.mcp_docs_used,
                processing_time=processing_time
            )
            
            self.stats["successful"] += 1
            logger.info(f"Sample {sample_id}: Bug at line {detection.bug_line} ({detection.bug_type.value})")
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing sample {sample_id}: {e}")
            self.stats["failed"] += 1
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return ProcessingResult(
                id=sample_id,
                bug_line=1,  # Default to line 1 on error
                explanation=f"Error processing: {str(e)[:100]}",
                confidence=0.0,
                bug_type="unknown",
                mcp_docs_used=0,
                processing_time=processing_time
            )
    
    def process_dataset(self, df: pd.DataFrame) -> List[ProcessingResult]:
        """
        Process all samples in the dataset.
        
        Args:
            df: DataFrame with the dataset
            
        Returns:
            List of ProcessingResult
        """
        results = []
        total = len(df)
        
        logger.info(f"Processing {total} samples...")
        
        for idx, row in df.iterrows():
            sample_id = row.get('ID', idx)
            buggy_code = str(row.get('Code', ''))
            correct_code = str(row.get('Correct Code', ''))
            context = str(row.get('Context', ''))
            original_explanation = str(row.get('Explanation', ''))
            
            self.stats["total_processed"] += 1
            
            result = self.process_sample(
                sample_id=sample_id,
                buggy_code=buggy_code,
                correct_code=correct_code,
                context=context,
                original_explanation=original_explanation
            )
            
            results.append(result)
            
            # Progress logging
            if (idx + 1) % 50 == 0:
                logger.info(f"Progress: {idx + 1}/{total} ({(idx + 1) / total * 100:.1f}%)")
        
        return results
    
    def save_results(self, results: List[ProcessingResult], output_path: str = None):
        """
        Save results to output.csv
        
        Args:
            results: List of ProcessingResult
            output_path: Path to output file
        """
        output_path = output_path or config.OUTPUT_CSV
        
        # Resolve relative path
        if not os.path.isabs(output_path):
            output_path = os.path.join(os.path.dirname(__file__), output_path)
        
        logger.info(f"Saving results to: {output_path}")
        
        # Format as required: ID, Bug Line, Explanation
        output_data = []
        for r in results:
            output_data.append({
                'ID': r.id,
                'Bug Line': r.bug_line,
                'Explanation': r.explanation
            })
        
        df = pd.DataFrame(output_data)
        df.to_csv(output_path, index=False, quoting=csv.QUOTE_ALL)
        
        logger.info(f"Saved {len(results)} results to {output_path}")
    
    def save_detailed_results(self, results: List[ProcessingResult], output_path: str = None):
        """Save detailed results including confidence and bug type"""
        if output_path is None:
            output_path = config.OUTPUT_CSV.replace('.csv', '_detailed.csv')
        
        if not os.path.isabs(output_path):
            output_path = os.path.join(os.path.dirname(__file__), output_path)
        
        output_data = [asdict(r) for r in results]
        df = pd.DataFrame(output_data)
        df.to_csv(output_path, index=False, quoting=csv.QUOTE_ALL)
        
        logger.info(f"Saved detailed results to {output_path}")
    
    def print_statistics(self):
        """Print processing statistics"""
        logger.info("=" * 60)
        logger.info("Processing Statistics")
        logger.info("=" * 60)
        logger.info(f"Total processed: {self.stats['total_processed']}")
        logger.info(f"Successful: {self.stats['successful']}")
        logger.info(f"Failed: {self.stats['failed']}")
        logger.info(f"MCP document retrievals: {self.stats['mcp_calls']}")
        logger.info("=" * 60)
    
    def run(self, input_path: str = None, output_path: str = None) -> List[ProcessingResult]:
        """
        Run the complete bug hunting pipeline.
        
        Args:
            input_path: Path to input CSV
            output_path: Path to output CSV
            
        Returns:
            List of ProcessingResult
        """
        start_time = datetime.now()
        
        # Load dataset
        df = self.load_dataset(input_path)
        
        # Process all samples
        results = self.process_dataset(df)
        
        # Save results
        self.save_results(results, output_path)
        self.save_detailed_results(results)
        
        # Print statistics
        total_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"Total processing time: {total_time:.2f} seconds")
        self.print_statistics()
        
        return results


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Infineon Agentic Bug Hunter - Multi-Agent Bug Detection System'
    )
    parser.add_argument(
        '-i', '--input',
        type=str,
        default=None,
        help='Path to input CSV file'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Path to output CSV file'
    )
    parser.add_argument(
        '--no-mcp',
        action='store_true',
        help='Disable MCP server usage'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    parser.add_argument(
        '--no-llm',
        action='store_true',
        help='Disable LLM, use rule-based explanations only'
    )
    
    args = parser.parse_args()
    
    # Run the orchestrator
    orchestrator = BugHunterOrchestrator(
        use_mcp=not args.no_mcp,
        use_llm=not args.no_llm,
        verbose=args.verbose
    )
    
    results = orchestrator.run(
        input_path=args.input,
        output_path=args.output
    )
    
    print(f"\n[OK] Processing complete! {len(results)} samples processed.")
    print(f"[OK] Output saved to {config.OUTPUT_CSV}")


if __name__ == "__main__":
    main()
