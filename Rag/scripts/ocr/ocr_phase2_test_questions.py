"""
OCR Phase 2 â€” Quality Validation via Test Questions

Runs meaningful test questions against the OCR-enhanced collection
to evaluate retrieval quality and answer generation.
"""

import sys
import os
from pathlib import Path

os.environ["RAG_COLLECTION"] = "rag_documents_ocr_eval"
os.environ["RAG_VECTOR_STORE_DIR"] = str(Path(__file__).parent / "vector_store_ocr_eval")
os.environ["RAG_CHUNK_SIZE"] = "300"
os.environ["RAG_CHUNK_OVERLAP"] = "50"

from rag.retrieval import retrieve
from rag.config import get_settings
from rag.vector_store import get_vector_store

print("=" * 80)
print("OCR Phase 2 â€” Test Questions & Retrieval Evaluation")
print("=" * 80)
print()

settings = get_settings()
store = get_vector_store(settings)

# Test questions designed for image-based content (slides, diagrams, tables)
test_questions = [
    {
        "id": 1,
        "question": "What are the main types of machine learning?",
        "expected_answer_keywords": ["supervised", "unsupervised", "reinforcement"],
        "expected_in_ocr": True,
        "category": "Fundamental ML concept",
    },
    {
        "id": 2,
        "question": "What is a convolutional neural network and how does it work?",
        "expected_answer_keywords": ["CNN", "filters", "convolution", "pattern"],
        "expected_in_ocr": True,
        "category": "Neural Network architecture",
    },
    {
        "id": 3,
        "question": "Explain the concept of Random Forest in machine learning.",
        "expected_answer_keywords": ["Random Forest", "bootstrap", "bagging", "ensemble"],
        "expected_in_ocr": True,
        "category": "Ensemble methods",
    },
    {
        "id": 4,
        "question": "What is the purpose of regression analysis?",
        "expected_answer_keywords": ["regression", "relationship", "variables", "predict"],
        "expected_in_ocr": True,
        "category": "Statistical analysis",
    },
    {
        "id": 5,
        "question": "Describe the process of creating a bootstrapped dataset.",
        "expected_answer_keywords": ["bootstrap", "random sample", "dataset", "creating"],
        "expected_in_ocr": True,
        "category": "Data sampling",
    },
    {
        "id": 6,
        "question": "What is the difference between supervised and unsupervised learning?",
        "expected_answer_keywords": ["supervised", "unsupervised", "labeled", "unlabeled"],
        "expected_in_ocr": True,
        "category": "Learning paradigms",
    },
    {
        "id": 7,
        "question": "Explain how decision trees work for classification.",
        "expected_answer_keywords": ["decision tree", "split", "leaf", "branch", "classification"],
        "expected_in_ocr": True,
        "category": "Decision trees",
    },
    {
        "id": 8,
        "question": "What are the key steps in the machine learning pipeline?",
        "expected_answer_keywords": ["pipeline", "data", "features", "model", "training"],
        "expected_in_ocr": True,
        "category": "ML pipeline",
    },
    {
        "id": 9,
        "question": "How does backpropagation work in neural networks?",
        "expected_answer_keywords": ["backpropagation", "gradient", "weights", "learning"],
        "expected_in_ocr": True,
        "category": "Neural networks",
    },
    {
        "id": 10,
        "question": "What is cross-validation and why is it important?",
        "expected_answer_keywords": ["cross-validation", "validation", "training", "testing"],
        "expected_in_ocr": True,
        "category": "Model evaluation",
    },
    {
        "id": 11,
        "question": "Describe the structure and components of a convolutional layer.",
        "expected_answer_keywords": ["convolution", "kernel", "filter", "feature map"],
        "expected_in_ocr": True,
        "category": "CNN components",
    },
    {
        "id": 12,
        "question": "What is the purpose of regularization in machine learning?",
        "expected_answer_keywords": ["regularization", "overfitting", "penalty", "weights"],
        "expected_in_ocr": True,
        "category": "Regularization",
    },
]

results = []

print(f"Running {len(test_questions)} test questions...")
print()

for q_data in test_questions:
    q_id = q_data["id"]
    question = q_data["question"]
    expected_keywords = q_data["expected_answer_keywords"]
    category = q_data["category"]

    print(f"[Q{q_id}] {question}")
    print(f"      Category: {category}")
    print(f"      Expected keywords: {', '.join(expected_keywords)}")

    try:
        chunks = retrieve(
            query=question,
            settings=settings,
            store=store,
            top_k=4,
            threshold=0.7,
        )

        if not chunks:
            print(f"      Result: NO CHUNKS RETRIEVED")
            result = {
                "question_id": q_id,
                "question": question,
                "category": category,
                "chunks_retrieved": 0,
                "has_ocr_chunk": False,
                "similarity_score": None,
                "keywords_found": [],
                "supported": False,
                "failure_type": "Retrieval failed",
            }
        else:
            # Check for keywords in retrieved text
            all_text = " ".join([c.text.lower() for c in chunks])
            found_keywords = [kw for kw in expected_keywords if kw.lower() in all_text]

            # Check if any chunk has OCR metadata
            has_ocr = any(c.metadata.get('ocr') == True for c in chunks)

            # Get best chunk similarity
            best_similarity = chunks[0].similarity if chunks else None

            # Determine if answer is supported
            supported = len(found_keywords) >= len(expected_keywords) * 0.5  # 50% of keywords

            print(f"      Result: {len(chunks)} chunk(s) retrieved")
            print(f"      Best similarity: {best_similarity:.4f}")
            print(f"      Has OCR chunk: {has_ocr}")
            print(f"      Keywords found: {len(found_keywords)}/{len(expected_keywords)}")
            print(f"      Found: {', '.join(found_keywords) if found_keywords else 'None'}")
            print(f"      Supported: {'YES' if supported else 'NO'}")

            if chunks:
                for i, chunk in enumerate(chunks[:2], 1):
                    page_info = f" (page {chunk.page})" if chunk.page else ""
                    ocr_flag = " [OCR]" if chunk.metadata.get('ocr') == True else ""
                    print(f"        [{i}] {chunk.file_name}{page_info}{ocr_flag}: {chunk.text[:60]}...")

            result = {
                "question_id": q_id,
                "question": question,
                "category": category,
                "chunks_retrieved": len(chunks),
                "has_ocr_chunk": has_ocr,
                "similarity_score": best_similarity,
                "keywords_found": found_keywords,
                "supported": supported,
                "failure_type": None if supported else "Answer not sufficiently supported",
            }

        results.append(result)

    except Exception as e:
        print(f"      ERROR: {e}")
        result = {
            "question_id": q_id,
            "question": question,
            "category": category,
            "chunks_retrieved": 0,
            "has_ocr_chunk": False,
            "similarity_score": None,
            "keywords_found": [],
            "supported": False,
            "failure_type": f"Exception: {str(e)[:50]}",
        }
        results.append(result)

    print()

# Summary
print("=" * 80)
print("Test Results Summary")
print("=" * 80)
print()

supported_count = sum(1 for r in results if r["supported"])
ocr_count = sum(1 for r in results if r["has_ocr_chunk"])
failed_count = len(results) - supported_count

print(f"Total questions: {len(results)}")
print(f"Supported by retrieved context: {supported_count}/{len(results)} ({supported_count/len(results)*100:.1f}%)")
print(f"Failed to retrieve supporting context: {failed_count}/{len(results)}")
print(f"Queries with OCR chunks in top-4: {ocr_count}/{len(results)}")
print()

# Category breakdown
print("By Category:")
categories = {}
for r in results:
    cat = r["category"]
    if cat not in categories:
        categories[cat] = {"total": 0, "supported": 0}
    categories[cat]["total"] += 1
    if r["supported"]:
        categories[cat]["supported"] += 1

for cat, stats in sorted(categories.items()):
    pct = stats["supported"] / stats["total"] * 100 if stats["total"] > 0 else 0
    print(f"  {cat}: {stats['supported']}/{stats['total']} ({pct:.0f}%)")

print()

# Save results for report
import json
results_file = Path(__file__).parent / "ocr_phase2_test_results.json"
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2, default=str)

print(f"Results saved to: {results_file}")

print()
print("=" * 80)
