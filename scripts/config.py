# scripts/config.py
from pathlib import Path

# --- Core Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "output"
LOG_DIR = OUTPUT_DIR / "logs"
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
DB_PATH = OUTPUT_DIR / "project_data.db"
# --- Local Model Cache Paths (for offline resilience) ---
LOCAL_MODELS_CACHE_DIR = PROJECT_ROOT / "local_models_cache"
# LOCAL_MODELS_CACHE_DIR = PROJECT_ROOT / "local_models_cache"


# --- LLM & Model Configuration ---
OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "llama3"  # For summarization and generation

# --- Embedding & Retrieval Models ---
# List of all models that need to be available for creating embeddings
EMBEDDING_MODELS_LIST = ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]

# The primary model used for generating user query vectors
# IMPORTANT: This MUST be one of the models from the list above.
PRIMARY_RETRIEVER_MODEL = "all-MiniLM-L6-v2"

# The model used for the final reranking step
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# --- DO NOT EDIT BELOW THIS LINE ---
# Programmatically create paths for all required models
MODEL_PATHS = {
    # Add all embedding models to the paths dictionary
    **{model_name: str(LOCAL_MODELS_CACHE_DIR / model_name.replace("/", "_")) for model_name in EMBEDDING_MODELS_LIST},
    # Add the reranker model to the paths dictionary
    RERANKER_MODEL: str(LOCAL_MODELS_CACHE_DIR / RERANKER_MODEL.replace("/", "_")),
}

# --- Chunking Parameters (Ref: FSD Hardcoded Parameters Table) ---
CHUNK_SIZE_TOKENS = 256
CHUNK_MIN_TOKENS = 32
CHUNK_OVERLAP_SENTENCES = 1

# --- Chunking Safety (for long sentences & harmless token counting) ---
FORCE_TOKENIZER_MAX_LEN = 1_000_000  # prevents HF warning during token counting
LONG_SENTENCE_HARD_WRAP = True  # split single mega-sentences into windows
LONG_SENTENCE_SPLIT_OVERLAP = 32  # token overlap when hard-wrapping long sentences

# --- Summarization & Concurrency Controls (Process & Summarize – Part 2) ---
# Turn summarization on/off per tier without touching code.
SUMMARIZE_SECTIONS = True  # True -> write section_summary on sections
SUMMARIZE_CHUNKS = True  # True -> write per-chunk summary on chunks

# Parallelism for chunk summaries (used only if SUMMARIZE_CHUNKS=True)
MAX_CONCURRENT_LLM_CALLS = 4

# LLM call robustness
LLM_TIMEOUT_SECONDS = 180
LLM_MAX_RETRIES = 3
LLM_RETRY_BACKOFF_S = 1.5  # base backoff seconds

# Idempotence strategy for selecting sections to process:
# "no_chunks" (recommended) = sections with ZERO chunks yet
# "no_section_summary"      = sections whose section_summary is NULL
PROCESS_SECTION_SELECTOR = "no_chunks"

VECTOR_SIMILARITY = "COSINE"  # or "L2" (default)
EMBEDDING_BATCH_SIZE = 128  # tune as needed
# --- Search & Ranking Parameters ---
RRF_K = 60  # Reciprocal Rank Fusion k value
HIERARCHICAL_SEARCH_TOP_N_SECTIONS = 5  # Number of sections to find in the first pass
HIERARCHICAL_SEARCH_TOP_N_CHUNKS = 10  # Number of chunks to retrieve in the second pass for reranking
# optional toggles
OCR_BINARIZE = True
OCR_BIN_THRESH = 180  # try 160–200 depending on scan quality


STRICT_ENSEMBLE_MODE = True
top_k = 5


# (after the MODEL_PATHS dictionary)

# --- Extraction Parameters (Ref: FSD Hardcoded Parameters Table) ---
HEADER_Y_RATIO = 0.08
FOOTER_Y_RATIO = 0.915

# Toggle table extraction (PyMuPDF's simple detector). Disable if perf is a concern.
EXTRACT_TABLES = True  # set False if performance is a concern

# # --- OCR Controls (config driven) ---
# OCR_ENABLED = True             # set False to disable OCR fallback entirely
# OCR_DPI = 300                  # render DPI for OCR pixmap
# OCR_MAX_MEGA_PIXELS = 25       # guard: skip if width*height > 25 MP

# # Future toggles (kept for consistency even if unused here)
# EXTRACT_IMAGES = False         # images are not extracted (metadata only)

# --- OCR Controls (config driven) ---
OCR_ENABLED = True  # keep True (we are enabling OCR)
OCR_ONLY_WHEN_NO_TEXT = True  # only OCR pages that have no extractable text
OCR_DPI = 350  # render DPI for OCR pixmap
OCR_MAX_MEGA_PIXELS = 25  # guard: skip if width*height > 25 MP
OCR_LANG = "eng"  # install more langs if needed: "eng+deu", etc.
OCR_OEM = 3  # 0=Legacy, 1=LSTM only, 2=Legacy+LSTM, 3=Default
OCR_PSM = 6  # 6=Assume a block of text; try 4/6/11 depending on layout

# If Tesseract is not on PATH, set the absolute path here (recommended on Windows)
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Future toggles
EXTRACT_IMAGES = False  # images are not extracted (metadata only)


for d in [DATA_DIR, PROCESSED_DIR, OUTPUT_DIR, LOG_DIR, EMBEDDINGS_DIR, PROMPTS_DIR, LOCAL_MODELS_CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# EMBEDDING_MODELS = ['all-MiniLM-L6-v2', 'BAAI/bge-small-en-v1.5']

# # # The retriever model is used to generate the query vector. It MUST be one of the EMBEDDING_MODELS.
# CACHE_DIR = PROJECT_ROOT / "local_models_cache"
# MODEL_PATH_RETRIEVER = str(CACHE_DIR / "sentence-transformers_all-MiniLM-L6-v2")
# MODEL_PATH_RERANKER = str(CACHE_DIR / "cross-encoder_ms-marco-MiniLM-L-6-v2")

# MODEL_NAME_RETRIEVER = 'all-MiniLM-L6-v2'
# MODEL_NAME_RERANKER = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
# --- Operational Settings ---
# If True, the query handler will exit if any model's artifacts are missing.
# If False, it will log a warning and proceed with the available models.
