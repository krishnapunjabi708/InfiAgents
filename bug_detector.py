"""
Bug Detector Agent
Responsible for identifying the exact line containing the bug.

Strategies:
1. Diff-based detection: Compare buggy vs correct code
2. Pattern matching: Known RDI bug patterns
3. MCP-enhanced: Use documentation context for validation
"""
import re
import difflib
import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class BugType(Enum):
    """Categories of bugs based on RDI patterns"""
    WRONG_MODE = "wrong_mode"              # e.g., VECD instead of VTT
    LIFECYCLE_ORDER = "lifecycle_order"    # RDI_BEGIN/END order issues
    FUNCTION_NAME = "function_name"        # Wrong function name
    PARAMETER_VALUE = "parameter_value"    # Wrong parameter values
    MISSING_CALL = "missing_call"          # Missing execute(), etc.
    WRONG_CALL = "wrong_call"              # burst() instead of execute()
    PIN_MISMATCH = "pin_mismatch"          # Wrong pin configuration
    ORDER_ERROR = "order_error"            # Wrong order of method calls
    UNKNOWN = "unknown"


@dataclass
class DiffResult:
    """Result of comparing two code snippets"""
    line_number: int
    buggy_line: str
    correct_line: str
    change_type: str  # 'modified', 'deleted', 'added'
    confidence: float = 1.0


@dataclass
class BugDetectionResult:
    """Result of bug detection"""
    bug_line: int
    bug_type: BugType
    buggy_code: str
    correct_code: str
    confidence: float
    topic_id: str = ""  # Documentation topic reference
    diff_details: List[DiffResult] = field(default_factory=list)
    pattern_matches: List[str] = field(default_factory=list)


class BugDetectorAgent:
    """
    Agent responsible for detecting bugs and pinpointing the exact line.
    
    Uses multiple strategies:
    1. Line-by-line diff comparison
    2. RDI-specific pattern matching
    3. Semantic analysis of function calls
    """
    
    # Known bug patterns in RDI code - COMPREHENSIVE LIST
    KNOWN_PATTERNS = {
        # === Mode-related bugs ===
        r"vecEditMode\s*\(\s*TA::VECD\s*\)": {
            "type": BugType.WRONG_MODE,
            "description": "VECD mode should be VTT when using copyLabel()",
            "topic": "149051"
        },
        r"vecEditMode\s*\(\s*TA::VTT\s*\).*?copyLabel\s*\(\s*true\s*\)": {
            "type": BugType.WRONG_MODE,
            "description": "copyLabel should be false with VTT mode",
            "topic": "149051"
        },
        
        # === Lifecycle bugs ===
        r"RDI_END\s*\(\s*\)\s*;[\s\S]*?RDI_BEGIN\s*\(\s*\)": {
            "type": BugType.LIFECYCLE_ORDER,
            "description": "RDI_END called before RDI_BEGIN - lifecycle order inverted",
            "topic": "141815"
        },
        r"execute\s*\(\s*\)[\s\S]*?RDI_BEGIN": {
            "type": BugType.LIFECYCLE_ORDER,
            "description": "execute() called before RDI_BEGIN block",
            "topic": "141815"
        },
        
        # === Execute vs burst bugs ===
        r"\.burst\s*\(\s*\)\s*;": {
            "type": BugType.WRONG_CALL,
            "description": "Using burst() instead of execute()",
            "topic": "141705"
        },
        r"\.execute\s*\(\s*\)[\s\S]*?\.burst\s*\(": {
            "type": BugType.WRONG_CALL,
            "description": "Mixing execute() and burst() incorrectly",
            "topic": "141705"
        },
        
        # === Method order bugs ===
        r"\.iMeas\s*\(\s*\)[\s\S]*?\.addWaveform": {
            "type": BugType.ORDER_ERROR,
            "description": "iMeas() should come after all waveforms are added",
            "topic": "142828"
        },
        r"rdi\.burstUpload\.smartVec\(\)": {
            "type": BugType.ORDER_ERROR,
            "description": "Should be rdi.smartVec().burstUpload()",
            "topic": "348902"
        },
        r"\.download\s*\(\s*\)[\s\S]*?\.writeData": {
            "type": BugType.ORDER_ERROR,
            "description": "download() should come after writeData()",
            "topic": "348902"
        },
        
        # === Protocol bugs ===
        r"protocol\s*\(\s*\)\s*\.\s*write\s*\([^)]*\)\s*\.\s*pname": {
            "type": BugType.ORDER_ERROR,
            "description": "pname() should come before write()",
            "topic": "141705"
        },
        r"writeBurst\s*\([^)]*\)(?![\s\S]*?execute)": {
            "type": BugType.MISSING_CALL,
            "description": "writeBurst() without execute()",
            "topic": "146717"
        },
        
        # === Parameter value bugs ===
        r"vForce\s*\(\s*([4-9]\d|[1-9]\d{2,})\s*\)": {
            "type": BugType.PARAMETER_VALUE,
            "description": "vForce value out of valid range",
            "topic": "142828"
        },
        r"iClamp\s*\(\s*[^)]*\s*\)": {
            "type": BugType.PARAMETER_VALUE,
            "description": "Check iClamp high/low values",
            "topic": "142828"
        },
        
        # === Pin configuration bugs ===
        r'pin\s*\(\s*"[^"]*"\s*\)[\s\S]*?pin\s*\(\s*"[^"]*"\s*\)': {
            "type": BugType.PIN_MISMATCH,
            "description": "Multiple pin configurations - verify consistency",
            "topic": "141717"
        },
        r"D0(?!PS)": {
            "type": BugType.PIN_MISMATCH,
            "description": "Possible typo: D0 (digit zero) vs DO (letter O)",
            "topic": "141717"
        },
        
        # === Function name typos ===
        r"getFFV\s*\(\s*\)": {
            "type": BugType.FUNCTION_NAME,
            "description": "getFFV may be incorrect - check function name",
            "topic": "141815"
        },
        r"readHuman\w+\s*\(\s*\)": {
            "type": BugType.FUNCTION_NAME,
            "description": "Possible function name typo",
            "topic": "141815"
        },
        
        # === digCap bugs ===
        r"digCapBurstSiteUpload\s*\(\s*false\s*\)": {
            "type": BugType.PARAMETER_VALUE,
            "description": "digCapBurstSiteUpload should be true for uploads",
            "topic": "149055"
        },
        
        # === runTimeVal bugs ===
        r"runTimeVal\s*\([^)]*\)[\s\S]*?execute\s*\(\s*\)": {
            "type": BugType.ORDER_ERROR,
            "description": "Check runTimeVal setup before execute",
            "topic": "141705"
        }
    }
    
    def __init__(self):
        logger.info("BugDetectorAgent initialized")
    
    def detect(self, buggy_code: str, correct_code: str, context: str = "") -> BugDetectionResult:
        """
        Main detection method. Finds the bug line using multiple strategies.
        
        Args:
            buggy_code: The code containing the bug
            correct_code: The correct version of the code
            context: Additional context about the code
            
        Returns:
            BugDetectionResult with the detected bug line and details
        """
        logger.info("Starting bug detection...")
        
        # Strategy 1: Diff-based detection (semantic - ignores whitespace)
        diff_results = self._diff_analysis(buggy_code, correct_code)
        
        # Strategy 2: Pattern matching with topic IDs
        pattern_matches = self._pattern_matching(buggy_code)
        
        # Strategy 3: Combine results to find the most likely bug line
        bug_line, bug_type, confidence, topic_id = self._combine_strategies(
            diff_results, pattern_matches, buggy_code, correct_code
        )
        
        # Get the actual code at the bug line
        buggy_lines = buggy_code.strip().split('\n')
        buggy_line_code = buggy_lines[bug_line - 1] if 0 < bug_line <= len(buggy_lines) else ""
        
        correct_lines = correct_code.strip().split('\n')
        correct_line_code = correct_lines[bug_line - 1] if 0 < bug_line <= len(correct_lines) else ""
        
        result = BugDetectionResult(
            bug_line=bug_line,
            bug_type=bug_type,
            buggy_code=buggy_line_code,
            correct_code=correct_line_code,
            confidence=confidence,
            topic_id=topic_id,
            diff_details=diff_results,
            pattern_matches=[p for p, _, _ in pattern_matches]  # (desc, type, topic)
        )
        
        logger.info(f"Bug detected at line {bug_line} with confidence {confidence:.2f}")
        return result
    
    def _diff_analysis(self, buggy: str, correct: str) -> List[DiffResult]:
        """
        Perform line-by-line diff analysis.
        Returns list of differences with line numbers.
        """
        buggy_lines = buggy.strip().split('\n')
        correct_lines = correct.strip().split('\n')
        
        # Clean lines for comparison (strip whitespace but track original)
        buggy_clean = [line.strip() for line in buggy_lines]
        correct_clean = [line.strip() for line in correct_lines]
        
        diff_results = []
        
        # Use SequenceMatcher for detailed diff
        matcher = difflib.SequenceMatcher(None, buggy_clean, correct_clean)
        
        for op, i1, i2, j1, j2 in matcher.get_opcodes():
            if op == 'replace':
                # Lines that changed
                for idx in range(i1, i2):
                    if idx < len(buggy_lines):
                        j_idx = j1 + (idx - i1)
                        correct_line = correct_lines[j_idx] if j_idx < len(correct_lines) else ""
                        diff_results.append(DiffResult(
                            line_number=idx + 1,  # 1-indexed
                            buggy_line=buggy_lines[idx],
                            correct_line=correct_line,
                            change_type='modified',
                            confidence=0.9
                        ))
            elif op == 'delete':
                # Lines only in buggy (extra lines)
                for idx in range(i1, i2):
                    diff_results.append(DiffResult(
                        line_number=idx + 1,
                        buggy_line=buggy_lines[idx],
                        correct_line="",
                        change_type='deleted',
                        confidence=0.7
                    ))
            elif op == 'insert':
                # Lines only in correct (missing lines)
                for idx in range(j1, j2):
                    # Map to the nearest buggy line
                    buggy_idx = min(i1, len(buggy_lines) - 1)
                    diff_results.append(DiffResult(
                        line_number=buggy_idx + 1,
                        buggy_line=buggy_lines[buggy_idx] if buggy_idx >= 0 else "",
                        correct_line=correct_lines[idx],
                        change_type='added',
                        confidence=0.6
                    ))
        
        return diff_results
    
    def _pattern_matching(self, code: str) -> List[Tuple[str, BugType, str]]:
        """
        Match known bug patterns in the code.
        Returns list of (pattern_description, bug_type, topic_id) tuples.
        """
        matches = []
        
        for pattern, info in self.KNOWN_PATTERNS.items():
            if re.search(pattern, code, re.MULTILINE | re.IGNORECASE):
                topic = info.get("topic", "")
                matches.append((info["description"], info["type"], topic))
                logger.debug(f"Pattern matched: {info['description']} (Topic {topic})")
        
        return matches
    
    def _combine_strategies(
        self,
        diff_results: List[DiffResult],
        pattern_matches: List[Tuple[str, BugType, str]],
        buggy_code: str,
        correct_code: str
    ) -> Tuple[int, BugType, float, str]:
        """
        Combine diff and pattern analysis to determine the bug line.
        Returns (line_number, bug_type, confidence, topic_id).
        """
        if not diff_results:
            # No diff found, try pattern-based detection
            return self._pattern_based_line_detection(buggy_code, pattern_matches)
        
        # Sort diff results by confidence and get the first meaningful change
        diff_results.sort(key=lambda x: (-x.confidence, x.line_number))
        
        # Find the first non-trivial change
        for diff in diff_results:
            # Skip empty or whitespace-only changes
            if diff.buggy_line.strip() and diff.correct_line.strip():
                # Check if this line matches any known patterns
                bug_type = BugType.UNKNOWN
                topic_id = ""
                for pattern, info in self.KNOWN_PATTERNS.items():
                    if re.search(pattern, diff.buggy_line, re.IGNORECASE):
                        bug_type = info["type"]
                        topic_id = info.get("topic", "")
                        break
                
                # If no pattern match, infer from the change
                if bug_type == BugType.UNKNOWN:
                    bug_type = self._infer_bug_type(diff.buggy_line, diff.correct_line)
                    # Try to get topic from pattern_matches
                    for desc, ptype, ptopic in pattern_matches:
                        if ptype == bug_type:
                            topic_id = ptopic
                            break
                
                return diff.line_number, bug_type, diff.confidence, topic_id
        
        # Fallback: return the first diff
        if diff_results:
            topic_id = pattern_matches[0][2] if pattern_matches else ""
            return diff_results[0].line_number, BugType.UNKNOWN, 0.5, topic_id
        
        return 1, BugType.UNKNOWN, 0.3, ""
    
    def _pattern_based_line_detection(
        self, 
        code: str, 
        patterns: List[Tuple[str, BugType, str]]
    ) -> Tuple[int, BugType, float, str]:
        """Find bug line based on pattern matching when diff fails."""
        lines = code.strip().split('\n')
        
        for pattern_text, pattern_info in self.KNOWN_PATTERNS.items():
            match = re.search(pattern_text, code, re.MULTILINE)
            if match:
                # Find which line contains this match
                start_pos = match.start()
                line_num = code[:start_pos].count('\n') + 1
                topic_id = pattern_info.get("topic", "")
                return line_num, pattern_info["type"], 0.7, topic_id
        
        return 1, BugType.UNKNOWN, 0.3, ""
    
    def _infer_bug_type(self, buggy_line: str, correct_line: str) -> BugType:
        """Infer the bug type from the difference between lines."""
        buggy_lower = buggy_line.lower()
        correct_lower = correct_line.lower()
        
        # Check for mode changes
        if 'vecd' in buggy_lower and 'vtt' in correct_lower:
            return BugType.WRONG_MODE
        if 'vtt' in buggy_lower and 'vecd' in correct_lower:
            return BugType.WRONG_MODE
        
        # Check for function name changes
        if re.search(r'\.\w+\s*\(', buggy_line) and re.search(r'\.\w+\s*\(', correct_line):
            buggy_func = re.findall(r'\.(\w+)\s*\(', buggy_line)
            correct_func = re.findall(r'\.(\w+)\s*\(', correct_line)
            if buggy_func != correct_func:
                return BugType.FUNCTION_NAME
        
        # Check for parameter changes
        buggy_params = re.findall(r'\(([^)]*)\)', buggy_line)
        correct_params = re.findall(r'\(([^)]*)\)', correct_line)
        if buggy_params != correct_params:
            return BugType.PARAMETER_VALUE
        
        # Check for execute vs burst
        if 'burst' in buggy_lower and 'execute' in correct_lower:
            return BugType.WRONG_CALL
        
        return BugType.UNKNOWN


# Convenience function for simple usage
def detect_bug(buggy_code: str, correct_code: str, context: str = "") -> BugDetectionResult:
    """Convenience function to detect bugs."""
    agent = BugDetectorAgent()
    return agent.detect(buggy_code, correct_code, context)
