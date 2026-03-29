"""
Document Loader Module

Loads documents from a specified directory, supporting multiple file formats:
- PDF  (.pdf)  — via PyMuPDF (fitz)
- Word (.docx) — via python-docx
- CSV  (.csv)  — via Python csv module

Input : Path to a directory containing documents.
Output: List of LangChain Document objects with page_content and metadata.
"""

import csv
import logging
from pathlib import Path
from typing import List

import fitz  # PyMuPDF
from docx import Document as DocxDocument
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Supported extensions → loader mapping
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".csv"}


def load_pdf(file_path: Path) -> List[Document]:
    """Load a PDF file and return one Document per page."""
    documents: List[Document] = []
    try:
        with fitz.open(str(file_path)) as pdf:
            for page_num, page in enumerate(pdf, start=1):
                text = page.get_text()
                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": str(file_path),
                                "file_type": "pdf",
                                "page_number": page_num,
                                "total_pages": len(pdf),
                            },
                        )
                    )
        logger.info("Loaded PDF: %s (%d pages extracted)", file_path.name, len(documents))
    except Exception:
        logger.exception("Failed to load PDF: %s", file_path.name)
    return documents


def load_docx(file_path: Path) -> List[Document]:
    """Load a Word (.docx) file and return one Document per non-empty paragraph."""
    documents: List[Document] = []
    try:
        docx = DocxDocument(str(file_path))
        full_text = "\n".join(
            para.text for para in docx.paragraphs if para.text.strip()
        )
        if full_text.strip():
            documents.append(
                Document(
                    page_content=full_text,
                    metadata={
                        "source": str(file_path),
                        "file_type": "docx",
                        "paragraph_count": len(docx.paragraphs),
                    },
                )
            )
        logger.info("Loaded DOCX: %s (%d paragraphs)", file_path.name, len(docx.paragraphs))
    except Exception:
        logger.exception("Failed to load DOCX: %s", file_path.name)
    return documents


def load_csv(file_path: Path) -> List[Document]:
    """Load a CSV file and return one Document per row."""
    documents: List[Document] = []
    try:
        with open(file_path, newline="", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row_num, row in enumerate(reader, start=1):
                row_text = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
                if row_text.strip():
                    documents.append(
                        Document(
                            page_content=row_text,
                            metadata={
                                "source": str(file_path),
                                "file_type": "csv",
                                "row_number": row_num,
                            },
                        )
                    )
        logger.info("Loaded CSV: %s (%d rows)", file_path.name, len(documents))
    except Exception:
        logger.exception("Failed to load CSV: %s", file_path.name)
    return documents


# ---------------------------------------------------------------------------
# Extension → loader dispatch
# ---------------------------------------------------------------------------
_LOADER_REGISTRY = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".csv": load_csv,
}


def load_documents(data_dir: str | Path) -> List[Document]:
    """
    Scan *data_dir* for supported files and load them into Documents.

    Parameters
    ----------
    data_dir : str | Path
        Path to the folder containing source documents.

    Returns
    -------
    List[Document]
        Aggregated list of LangChain Documents from all supported files.
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        logger.error("Data directory does not exist: %s", data_path)
        return []

    all_documents: List[Document] = []
    files = sorted(data_path.iterdir())
    supported_files = [f for f in files if f.suffix.lower() in SUPPORTED_EXTENSIONS]
    skipped_files = [f for f in files if f.is_file() and f.suffix.lower() not in SUPPORTED_EXTENSIONS]

    if skipped_files:
        logger.warning(
            "Skipping %d unsupported file(s): %s",
            len(skipped_files),
            [f.name for f in skipped_files],
        )

    logger.info(
        "Found %d supported file(s) in '%s': %s",
        len(supported_files),
        data_path,
        [f.name for f in supported_files],
    )

    for file_path in supported_files:
        loader_fn = _LOADER_REGISTRY[file_path.suffix.lower()]
        docs = loader_fn(file_path)
        all_documents.extend(docs)

    logger.info(
        "Total documents loaded: %d (from %d files)",
        len(all_documents),
        len(supported_files),
    )
    return all_documents


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(PROJECT_ROOT))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    DATA_DIR = PROJECT_ROOT / "Data"

    logger.info("Running loader test with data directory: %s", DATA_DIR)
    docs = load_documents(DATA_DIR)

    print(f"\n{'='*60}")
    print(f"  Loader Test Results")
    print(f"{'='*60}")
    print(f"  Total documents loaded : {len(docs)}")

    if docs:
        # Group by source file
        sources = {}
        for doc in docs:
            src = Path(doc.metadata["source"]).name
            sources[src] = sources.get(src, 0) + 1

        print(f"  Files processed        : {len(sources)}")
        print(f"\n  Breakdown by file:")
        for name, count in sources.items():
            print(f"    - {name}: {count} document(s)")

        print(f"\n  Sample document (first 300 chars):")
        print(f"  Content : {docs[0].page_content[:300]}...")
        print(f"  Metadata: {docs[0].metadata}")
    print(f"{'='*60}\n")
