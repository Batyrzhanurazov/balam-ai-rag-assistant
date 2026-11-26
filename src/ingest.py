import logging
from pathlib import Path
from typing import Any
import yaml

from src.embeddings_client import EmbeddingsClient
from src.vector_store import VectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RAW_DATA_DIR = Path("data/raw")
TARGET_CHUNK_SIZE = 1280
CHUNK_OVERLAP = 150


def parse_markdown_file(path: Path) -> tuple[dict[str, Any], str]:
    """Parse YAML front matter and Markdown body from a .md file."""
    content = path.read_text(encoding="utf-8").strip()
    if not content.startswith("---"):
        raise ValueError(f"File '{path}' is missing YAML front matter.")

    parts = content.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"File '{path}' has malformed YAML front matter.")

    metadata = yaml.safe_load(parts[1]) or {}
    body = parts[2].strip()
    return metadata, body


def _split_long_block(
    block: str, max_len: int, overlap: int
) -> list[str]:
    """Split a long section by paragraphs/lines while keeping section heading and ~overlap chars."""
    section_heading = ""
    rest = block
    if block.startswith("## "):
        first_nl = block.find("\n")
        if first_nl != -1:
            section_heading = block[:first_nl].strip()
            rest = block[first_nl + 1 :].strip()

    heading_prefix = f"{section_heading}\n\n" if section_heading else ""
    body_limit = max(300, max_len - len(heading_prefix))

    raw_paragraphs = [p.strip() for p in rest.split("\n\n") if p.strip()]
    units: list[str] = []
    for para in raw_paragraphs:
        if len(para) <= body_limit:
            units.append(para)
        else:
            units.extend(line.strip() for line in para.splitlines() if line.strip())

    pieces: list[str] = []
    current = ""

    for unit in units:
        sep = "\n" if (current and unit.startswith(("-", "1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9."))) else "\n\n"
        candidate = f"{current}{sep}{unit}".strip() if current else unit
        if len(candidate) <= body_limit:
            current = candidate
            continue

        if current:
            pieces.append(f"{heading_prefix}{current}".strip())
            tail = current[-overlap:].strip() if overlap > 0 else ""
            if "\n" in tail:
                tail = tail.split("\n", 1)[-1].strip()
            elif " " in tail:
                tail = tail.split(" ", 1)[-1].strip()
            current = f"{tail}\n{unit}".strip() if tail else unit
        else:
            current = unit

        while len(current) > body_limit:
            cut = current.rfind("\n", 0, body_limit)
            if cut <= body_limit // 2:
                cut = current.rfind(" ", 0, body_limit)
            if cut <= 0:
                cut = body_limit
            pieces.append(f"{heading_prefix}{current[:cut].strip()}".strip())
            start = max(0, cut - overlap)
            space_idx = current.find(" ", start)
            if 0 < space_idx < cut:
                start = space_idx + 1
            current = current[start:].strip()

    if current:
        pieces.append(f"{heading_prefix}{current}".strip())

    return pieces


def chunk_document(
    metadata: dict[str, Any],
    body: str,
    chunk_size: int = TARGET_CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split Markdown document into ~1000-1200 char chunks along ## headings and paragraphs."""
    doc_id = str(metadata["id"])
    title = str(metadata["title"])
    category = str(metadata.get("category", "other"))
    source = str(metadata.get("source", ""))

    header_prefix = f"Документ: {title}\n\n"
    usable_size = max(400, chunk_size - len(header_prefix))

    # Remove redundant top-level H1 if present since we prepend document title to every chunk
    lines = body.splitlines()
    if lines and lines[0].startswith("# "):
        body = "\n".join(lines[1:]).strip()

    # Split into semantic ## sections first
    raw_sections: list[str] = []
    for part in body.split("\n## "):
        part = part.strip()
        if not part:
            continue
        if not part.startswith("## ") and raw_sections:
            part = f"## {part}"
        elif not part.startswith("## ") and body.startswith("## "):
            part = part
        raw_sections.append(part)

    # Pack small adjacent sections or split oversized sections with overlap
    packed_bodies: list[str] = []
    buffer = ""

    for section in raw_sections:
        if len(section) > usable_size:
            if buffer:
                packed_bodies.append(buffer)
                buffer = ""
            packed_bodies.extend(_split_long_block(section, usable_size, overlap))
            continue

        candidate = f"{buffer}\n\n{section}".strip() if buffer else section
        if len(candidate) <= usable_size:
            buffer = candidate
        else:
            if buffer:
                packed_bodies.append(buffer)
            buffer = section

    if buffer:
        packed_bodies.append(buffer)

    chunks: list[dict[str, Any]] = []
    for idx, chunk_body in enumerate(packed_bodies):
        chunks.append(
            {
                "doc_id": doc_id,
                "title": title,
                "category": category,
                "source": source,
                "chunk_index": idx,
                "text": f"{header_prefix}{chunk_body}",
            }
        )

    return chunks


def run_ingestion(data_dir: Path = RAW_DATA_DIR, recreate: bool = False) -> None:
    md_files = sorted(data_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No Markdown files found in '{data_dir}'.")

    logger.info("Found %d Markdown files in '%s'.", len(md_files), data_dir)

    all_chunks: list[dict[str, Any]] = []
    for md_file in md_files:
        metadata, body = parse_markdown_file(md_file)
        doc_chunks = chunk_document(metadata, body)
        all_chunks.extend(doc_chunks)
        logger.info(
            "Parsed %-34s -> %2d chunk(s) (category='%s')",
            md_file.name,
            len(doc_chunks),
            metadata.get("category", "other"),
        )

    logger.info("Total chunks created: %d", len(all_chunks))

    embedder = EmbeddingsClient()
    logger.info(
        "Generating embeddings via '%s'...", embedder.model
    )
    texts = [chunk["text"] for chunk in all_chunks]
    vectors = embedder.embed_batch(texts)
    vector_dim = len(vectors[0])
    logger.info(
        "Generated %d embeddings (vector dimension: %d).",
        len(vectors),
        vector_dim,
    )

    with VectorStore() as store:
        store.ensure_collection(vector_size=vector_dim, recreate=recreate)
        store.upsert_chunks(all_chunks, vectors)
        total_points = store.count()
        logger.info(
            "Total points stored in Qdrant collection '%s': %d",
            store.collection_name,
            total_points,
        )

        test_query = "Какие услуги есть в фонде?"
        logger.info("Running test vector search for query: '%s'", test_query)
        query_vec = embedder.embed_text(test_query)
        hits = store.search(query_vec, top_k=3)

        print("\n=== Top-3 Search Results ===")
        print(f"Query: {test_query}\n")
        for rank, hit in enumerate(hits, start=1):
            preview = hit["text"].replace("\n", " ")[:180]
            print(
                f"{rank}. [score={hit['score']:.4f}] {hit['title']} "
                f"(doc_id={hit['doc_id']}, chunk={hit['chunk_index']}, category={hit['category']})\n"
                f"   Preview: {preview}...\n"
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Ingest Markdown documents from data/raw/ into local Qdrant."
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the Qdrant collection before upserting.",
    )
    args = parser.parse_args()
    run_ingestion(recreate=args.recreate)
