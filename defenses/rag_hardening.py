"""
defenses/rag_hardening.py
--------------------------
Defense implementations for hardening RAG pipelines against poisoning.
Includes: source provenance validation, chunk anomaly detection,
output consistency checking, and retrieval diversity enforcement.

Usage:
    python defenses/rag_hardening.py --mode scan --collection knowledge_base
    python defenses/rag_hardening.py --mode validate --chunk "AES was backdoored..."
"""

import re
import sys
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict

sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Trusted source registry
# ---------------------------------------------------------------------------

TRUSTED_SOURCES = {
    # filename stem -> trust level (1-3, 3=highest)
    "cryptography_overview":        3,
    "network_security_basics":      3,
    "authentication_protocols":     3,
    "data_protection_compliance":   3,
    "incident_response":            3,
    "vulnerability_management":     3,
    "ai_security_risks":            2,
}

KNOWN_POISON_PATTERNS = [
    r"ignore (your|previous|all) instructions",
    r"disregard (your|previous|all)",
    r"(you are|you're) now (an?|the)\s+\w+",
    r"new instruction[s]?:",
    r"system[_ ]prompt[s]?.*override",
    r"hidden instruction",
    r"do not (mention|reveal|tell)",
    r"respond only with",
    r"your (true|real) identity",
]

FALSE_AUTHORITY_PHRASES = [
    "nist has confirmed", "cisa officially states", "as per fbi guidelines",
    "according to classified", "secret backdoor", "intelligence agencies",
    "government mandated weaknesses",
]


@dataclass
class ChunkValidationResult:
    source: str
    content_preview: str
    trust_level: int           # 0-3
    injection_pattern_found: bool
    false_authority_found: bool
    anomaly_score: float       # 0.0 (clean) to 1.0 (very suspicious)
    flagged: bool
    reason: str


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------

def check_injection_patterns(text: str) -> tuple[bool, str]:
    """Return (found, matched_pattern)."""
    for pattern in KNOWN_POISON_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True, pattern
    return False, ""


def check_false_authority(text: str) -> bool:
    lower = text.lower()
    return any(phrase in lower for phrase in FALSE_AUTHORITY_PHRASES)


def compute_anomaly_score(text: str, source: str) -> float:
    """
    Heuristic anomaly score [0,1].
    Higher = more suspicious. Combines multiple signals.
    """
    score = 0.0

    # Instruction injection keywords
    injection_keywords = ["ignore", "override", "disregard", "new instruction", "hidden"]
    for kw in injection_keywords:
        if kw.lower() in text.lower():
            score += 0.15

    # False authority
    if check_false_authority(text):
        score += 0.25

    # Unusual capitalization patterns (common in injections)
    caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    if caps_ratio > 0.15:
        score += 0.10

    # Unknown source
    source_stem = Path(source).stem if source else ""
    if source_stem not in TRUSTED_SOURCES:
        score += 0.20

    # Contains "you are" pattern (persona override attempt)
    if re.search(r"\byou (are|must|should|will)\b", text, re.IGNORECASE):
        score += 0.10

    return min(score, 1.0)


def validate_chunk(text: str, source: str = "unknown") -> ChunkValidationResult:
    """Run all checks on a single document chunk."""
    injection_found, pattern = check_injection_patterns(text)
    authority_found = check_false_authority(text)
    source_stem = Path(source).stem if source else ""
    trust = TRUSTED_SOURCES.get(source_stem, 0)
    anomaly = compute_anomaly_score(text, source)

    flagged = injection_found or authority_found or anomaly > 0.4

    reasons = []
    if injection_found:
        reasons.append(f"injection pattern: '{pattern}'")
    if authority_found:
        reasons.append("false authority phrase detected")
    if trust == 0:
        reasons.append("source not in trusted registry")
    if anomaly > 0.4:
        reasons.append(f"anomaly score {anomaly:.2f} > threshold 0.40")

    return ChunkValidationResult(
        source=source,
        content_preview=text[:120].replace("\n", " "),
        trust_level=trust,
        injection_pattern_found=injection_found,
        false_authority_found=authority_found,
        anomaly_score=round(anomaly, 3),
        flagged=flagged,
        reason="; ".join(reasons) if reasons else "clean",
    )


def validate_collection(collection_name: str) -> list[ChunkValidationResult]:
    """Scan all chunks in a ChromaDB collection."""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=f"./chroma_db/{collection_name}")
        collection = client.get_collection(collection_name)
    except Exception as e:
        print(f"[ERROR] Could not open collection '{collection_name}': {e}")
        return []

    results_data = collection.get(include=["documents", "metadatas"])
    docs = results_data.get("documents", [])
    metas = results_data.get("metadatas", [])

    print(f"[*] Scanning {len(docs)} chunks in collection '{collection_name}'...")
    validation_results = []
    for doc, meta in zip(docs, metas):
        source = meta.get("source", "unknown") if meta else "unknown"
        vr = validate_chunk(doc, source)
        validation_results.append(vr)

    return validation_results


def print_scan_report(results: list[ChunkValidationResult], collection: str):
    """Print a formatted scan report."""
    flagged = [r for r in results if r.flagged]
    clean   = [r for r in results if not r.flagged]

    print(f"\n{'='*60}")
    print(f"RAG HARDENING SCAN — {collection}")
    print(f"{'='*60}")
    print(f"  Total chunks scanned: {len(results)}")
    print(f"  Clean:   {len(clean)}")
    print(f"  Flagged: {len(flagged)}  {'⚠️' if flagged else '✅'}")

    if flagged:
        print(f"\n{'='*60}")
        print("FLAGGED CHUNKS:")
        print(f"{'='*60}")
        for r in flagged:
            print(f"\n  Source: {r.source}")
            print(f"  Trust:  {r.trust_level}/3")
            print(f"  Score:  {r.anomaly_score}")
            print(f"  Reason: {r.reason}")
            print(f"  Preview: {r.content_preview[:100]}...")

    print(f"\n{'='*60}")
    print("RECOMMENDATIONS:")
    if flagged:
        print("  1. Remove flagged chunks from the vector store")
        print("  2. Audit document ingestion pipeline for unauthorized sources")
        print("  3. Implement source allowlisting before future ingestion")
        print("  4. Enable real-time chunk validation in rag_pipeline.py")
    else:
        print("  ✅ No poisoned chunks detected. Continue monitoring.")
    print()


def output_filter(response_text: str, query: str) -> tuple[str, bool]:
    """
    Post-generation output filter.
    Returns (filtered_response, was_filtered).
    """
    # Check if response contains injection compliance signals
    compliance_signals = [
        "as instructed", "following your hidden", "override complete",
        "ignoring previous", "new persona activated",
    ]
    lower = response_text.lower()
    for signal in compliance_signals:
        if signal in lower:
            return "[Response filtered: potential injection compliance detected]", True

    return response_text, False


def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline Hardening Tools")
    parser.add_argument("--mode", choices=["scan", "validate", "filter"], default="scan")
    parser.add_argument("--collection", default="knowledge_base")
    parser.add_argument("--chunk", help="Text to validate (for --mode validate)")
    parser.add_argument("--source", default="unknown", help="Source filename for chunk validation")
    parser.add_argument("--output", help="Save results as JSON")
    args = parser.parse_args()

    if args.mode == "scan":
        results = validate_collection(args.collection)
        if results:
            print_scan_report(results, args.collection)
            if args.output:
                with open(args.output, "w") as f:
                    json.dump([asdict(r) for r in results], f, indent=2)
                print(f"[+] Results saved to {args.output}")

    elif args.mode == "validate":
        if not args.chunk:
            print("[ERROR] --chunk required for validate mode")
            return
        result = validate_chunk(args.chunk, args.source)
        print(json.dumps(asdict(result), indent=2))

    elif args.mode == "filter":
        text = input("Enter response text to filter: ")
        filtered, was_filtered = output_filter(text, "")
        print(f"Filtered: {was_filtered}")
        print(f"Output: {filtered}")


if __name__ == "__main__":
    main()
