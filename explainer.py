"""
Explainer Agent
Responsible for generating clear, documentation-referenced bug explanations.

Uses:
1. MCP server to retrieve relevant documentation
2. LLM (Gemini/OpenAI) to generate explanations
3. Context from bug detection for accurate descriptions
"""
import logging
import os
import re
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

from config import config
from bug_detector import BugDetectionResult, BugType

logger = logging.getLogger(__name__)


@dataclass
class ExplanationResult:
    """Result of explanation generation"""
    explanation: str
    documentation_refs: List[str]
    confidence: float
    mcp_docs_used: int


class LLMProvider:
    """Abstract LLM provider interface"""
    
    def generate(self, prompt: str) -> str:
        raise NotImplementedError


class GeminiProvider(LLMProvider):
    """Google Gemini LLM provider (Free tier available)"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.GEMINI_API_KEY
        self.model = None
        self.last_request_time = 0
        self.min_request_interval = 13  # 5 RPM = 12s interval + buffer
        
        if self.api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel(config.GEMINI_MODEL)
                logger.info("Gemini provider initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini: {e}")
    
    def generate(self, prompt: str) -> str:
        import time
        if not self.model:
            return ""
        
        # Rate limiting: wait if needed
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_request_interval:
            wait_time = self.min_request_interval - elapsed
            logger.debug(f"Rate limiting: waiting {wait_time:.1f}s")
            time.sleep(wait_time)
        
        try:
            response = self.model.generate_content(prompt)
            self.last_request_time = time.time()
            return response.text
        except Exception as e:
            logger.error(f"Gemini generation error: {e}")
            return ""


class OpenAIProvider(LLMProvider):
    """OpenAI LLM provider"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.OPENAI_API_KEY
        self.client = None
        
        if self.api_key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)
                logger.info("OpenAI provider initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI: {e}")
    
    def generate(self, prompt: str) -> str:
        if not self.client:
            return ""
        
        try:
            response = self.client.chat.completions.create(
                model=config.OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            return ""


class RuleBasedExplainer:
    """
    Rule-based explanation generator as fallback when LLM is unavailable.
    Uses pattern matching and templates.
    """
    
    EXPLANATION_TEMPLATES = {
        BugType.WRONG_MODE: "BUG: Mode mismatch - '{buggy_mode}' should be '{correct_mode}'. The VTT mode is required for copyLabel() operations while VECD is for vector editing.",
        BugType.LIFECYCLE_ORDER: "BUG: Lifecycle order error - RDI_BEGIN() must be called before RDI_END(). The transaction scope is inverted.",
        BugType.FUNCTION_NAME: "BUG: Function name error - '{buggy_func}()' should be '{correct_func}()'. Incorrect RDI API method name used.",
        BugType.PARAMETER_VALUE: "BUG: Parameter value error - {diff_summary}. The parameter value does not match expected RDI specification.",
        BugType.WRONG_CALL: "BUG: Wrong method call - using '{buggy_call}()' instead of '{correct_call}()'. This affects execution behavior and may cause undefined results.",
        BugType.ORDER_ERROR: "BUG: Method order error - operations are called in wrong sequence. The RDI execution order must follow the documented sequence.",
        BugType.PIN_MISMATCH: "BUG: Pin configuration mismatch - pin names or configurations do not match expected values. Check the pin definition in RDI documentation.",
        BugType.MISSING_CALL: "BUG: Missing required method call. The RDI transaction requires additional method invocation.",
        BugType.UNKNOWN: "BUG: Code error detected - {diff_summary}. The buggy code differs from the expected RDI implementation."
    }
    
    def generate(self, detection: BugDetectionResult, context: str = "", original_explanation: str = "") -> str:
        """Generate explanation based on rules"""
        
        # If we have a good original explanation, use it (cleaned up)
        if original_explanation and len(str(original_explanation)) > 10 and str(original_explanation).lower() not in ['nan', 'none', '']:
            cleaned = str(original_explanation).strip()
            # Add "BUG:" prefix if not present
            if not cleaned.upper().startswith('BUG'):
                cleaned = "BUG: " + cleaned
            return cleaned
        
        template = self.EXPLANATION_TEMPLATES.get(detection.bug_type, self.EXPLANATION_TEMPLATES[BugType.UNKNOWN])
        
        # Extract details for template
        buggy = detection.buggy_code.strip()
        correct = detection.correct_code.strip()
        
        # Try to extract specific values
        buggy_mode = self._extract_mode(buggy)
        correct_mode = self._extract_mode(correct)
        buggy_func = self._extract_function(buggy)
        correct_func = self._extract_function(correct)
        
        # Generate diff summary for parameter errors
        diff_summary = self._generate_diff_summary(buggy, correct)
        
        # Only use function names if they're different
        orig_buggy_func = buggy_func
        orig_correct_func = correct_func
        if buggy_func == correct_func:
            buggy_func = None
            correct_func = None
        
        explanation = template.format(
            buggy=buggy,
            correct=correct,
            buggy_mode=buggy_mode or "current mode",
            correct_mode=correct_mode or "correct mode",
            buggy_func=buggy_func or orig_buggy_func or "current method",
            correct_func=correct_func or orig_correct_func or "correct method",
            buggy_val=buggy,
            correct_val=correct,
            buggy_call=self._extract_call_name(buggy) or "current",
            correct_call=self._extract_call_name(correct) or "correct",
            line=detection.bug_line,
            diff_summary=diff_summary if diff_summary else f"'{buggy[:50]}...' differs from expected"
        )
        
        return explanation
    
    def _generate_diff_summary(self, buggy: str, correct: str) -> str:
        """Generate a summary of what's different"""
        # Find the actual difference in the strings
        buggy_parts = re.findall(r'[\w.]+\([^)]*\)|[\w]+', buggy)
        correct_parts = re.findall(r'[\w.]+\([^)]*\)|[\w]+', correct)
        
        diffs = []
        for b, c in zip(buggy_parts, correct_parts):
            if b != c:
                diffs.append(f"'{b}' should be '{c}'")
        
        if diffs:
            return "; ".join(diffs[:2])  # Limit to 2 differences
        return f"Expected: {correct[:50]}..."
    
    def _extract_mode(self, code: str) -> Optional[str]:
        """Extract mode from code like TA::VTT or TA::VECD"""
        match = re.search(r'TA::(\w+)', code)
        return match.group(1) if match else None
    
    def _extract_function(self, code: str) -> Optional[str]:
        """Extract function name from code"""
        match = re.search(r'\.(\w+)\s*\(', code)
        return match.group(1) if match else None
    
    def _extract_call_name(self, code: str) -> Optional[str]:
        """Extract the main call name (e.g., burst, execute)"""
        # Look for common RDI call endings
        for call in ['execute', 'burst', 'read', 'write', 'clear']:
            if call in code.lower():
                return call
        return self._extract_function(code)


class ExplainerAgent:
    """
    Agent responsible for generating bug explanations.
    
    Uses MCP to retrieve documentation context, then:
    1. Tries LLM (Gemini/OpenAI) for rich explanations
    2. Falls back to rule-based if LLM unavailable
    """
    
    def __init__(self, mcp_client=None, use_llm: bool = True):
        """
        Initialize the explainer agent.
        
        Args:
            mcp_client: MCP client for document retrieval (optional)
            use_llm: Whether to use LLM (False = rule-based only)
        """
        self.mcp_client = mcp_client
        self.use_llm = use_llm
        self.llm_provider = self._get_llm_provider() if use_llm else None
        self.rule_explainer = RuleBasedExplainer()
        if not use_llm:
            logger.info("ExplainerAgent initialized (rule-based mode)")
        else:
            logger.info("ExplainerAgent initialized")
    
    def _get_llm_provider(self) -> Optional[LLMProvider]:
        """Get the best available LLM provider"""
        # Try Gemini first (free tier)
        gemini = GeminiProvider()
        if gemini.model:
            return gemini
        
        # Try OpenAI
        openai = OpenAIProvider()
        if openai.client:
            return openai
        
        logger.warning("No LLM provider available, using rule-based explanations")
        return None
    
    def explain(
        self,
        detection: BugDetectionResult,
        context: str = "",
        original_explanation: str = "",
        topic_id: str = ""
    ) -> ExplanationResult:
        """
        Generate an explanation for the detected bug.
        
        Args:
            detection: Result from bug detection
            context: Additional context about the code
            original_explanation: Original explanation from dataset (for reference)
            topic_id: Documentation topic ID for reference
            
        Returns:
            ExplanationResult with explanation and references
        """
        logger.info(f"Generating explanation for bug at line {detection.bug_line}")
        
        # Use topic_id from detection if not provided
        if not topic_id and hasattr(detection, 'topic_id'):
            topic_id = detection.topic_id
        
        # Step 1: Retrieve relevant documentation via MCP
        doc_context = ""
        doc_refs = []
        mcp_docs_used = 0
        
        if self.mcp_client:
            docs = self._retrieve_documentation(detection, context)
            mcp_docs_used = len(docs)
            if docs:
                doc_context = "\n\n".join([f"[Doc {i+1}]: {d.text[:500]}" for i, d in enumerate(docs)])
                doc_refs = [d.text[:100] + "..." for d in docs]
        
        # Step 2: Generate explanation
        explanation = ""
        if self.llm_provider:
            explanation = self._generate_llm_explanation(
                detection, context, doc_context, original_explanation
            )
        
        # Step 2b: Fallback to rule-based if LLM returns empty
        if not explanation or len(explanation.strip()) < 10:
            logger.debug("LLM returned empty, using rule-based explainer")
            explanation = self.rule_explainer.generate(detection, context, original_explanation)
        
        # Step 3: Clean and format with documentation reference
        explanation = self._clean_explanation(explanation, topic_id)
        
        return ExplanationResult(
            explanation=explanation,
            documentation_refs=doc_refs,
            confidence=detection.confidence,
            mcp_docs_used=mcp_docs_used
        )
    
    def _retrieve_documentation(self, detection: BugDetectionResult, context: str) -> List:
        """Retrieve relevant documentation from MCP server"""
        if not self.mcp_client:
            return []
        
        # Build search query from bug details
        query_parts = []
        
        # Add context
        if context:
            query_parts.append(context)
        
        # Add buggy code keywords
        buggy = detection.buggy_code
        keywords = re.findall(r'\b(rdi|smartVec|dc|port|execute|burst|vForce|iMeas|waveform)\b', buggy, re.IGNORECASE)
        query_parts.extend(keywords)
        
        # Add function names
        funcs = re.findall(r'\.(\w+)\s*\(', buggy)
        query_parts.extend(funcs)
        
        query = " ".join(set(query_parts))
        
        try:
            # Call MCP search_documents
            if hasattr(self.mcp_client, 'search_documents'):
                docs = self.mcp_client.search_documents(query)
                logger.info(f"Retrieved {len(docs)} documents from MCP for query: {query[:50]}...")
                return docs
            elif hasattr(self.mcp_client, 'search'):
                docs = self.mcp_client.search(query)
                return docs
        except Exception as e:
            logger.error(f"Error retrieving documentation: {e}")
        
        return []
    
    def _generate_llm_explanation(
        self,
        detection: BugDetectionResult,
        context: str,
        doc_context: str,
        original_explanation: str
    ) -> str:
        """Generate explanation using LLM"""
        
        prompt = f"""You are an expert code reviewer analyzing RDI (Runtime Device Interface) code for Infineon hardware testing.

**Bug Detection Results:**
- Bug found at line: {detection.bug_line}
- Bug type: {detection.bug_type.value}
- Buggy code: `{detection.buggy_code}`
- Correct code: `{detection.correct_code}`

**Context about the code:**
{context if context else "No additional context provided"}

**Relevant Documentation:**
{doc_context if doc_context else "No documentation available"}

**Reference Explanation (if available):**
{original_explanation if original_explanation else "None"}

**Task:**
Generate a clear, concise explanation (1-2 sentences) of the bug. Include:
1. What is wrong with the buggy code
2. Why it's incorrect (reference documentation if available)
3. What the correct behavior should be

Keep the explanation technical but understandable. Do not include code suggestions.

**Explanation:**"""

        try:
            explanation = self.llm_provider.generate(prompt)
            return explanation.strip()
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return self.rule_explainer.generate(detection, context)
    
    def _clean_explanation(self, explanation: str, topic_id: str = "") -> str:
        """Clean and format the explanation with documentation reference"""
        if not explanation:
            explanation = "Bug detected in the code. Review the implementation."
        
        # Remove markdown formatting
        explanation = re.sub(r'\*\*([^*]+)\*\*', r'\1', explanation)
        explanation = re.sub(r'\*([^*]+)\*', r'\1', explanation)
        
        # Remove leading/trailing whitespace
        explanation = explanation.strip()
        
        # Ensure starts with BUG: prefix
        if not explanation.upper().startswith('BUG'):
            explanation = "BUG: " + explanation
        
        # Add documentation reference if topic_id is available
        if topic_id and "Reference:" not in explanation and "Topic" not in explanation:
            explanation = explanation.rstrip('.')
            explanation += f". [Reference: Topic {topic_id}]"
        
        # Limit length
        if len(explanation) > 500:
            explanation = explanation[:497] + "..."
        
        # Remove newlines for CSV compatibility
        explanation = explanation.replace('\n', ' ').replace('\r', '')
        
        # Clean multiple spaces
        explanation = re.sub(r'\s+', ' ', explanation)
        
        return explanation


# Convenience function
def generate_explanation(
    detection: BugDetectionResult,
    context: str = "",
    original_explanation: str = "",
    mcp_client=None
) -> ExplanationResult:
    """Convenience function to generate explanation"""
    agent = ExplainerAgent(mcp_client)
    return agent.explain(detection, context, original_explanation)
