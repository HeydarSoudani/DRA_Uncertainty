import os
import sys

# Allow running this file directly by path (python src/.../indexing/index_builder.py)
# in addition to `python -m indexing_corpus_dataset.indexing.index_builder`.
# Both need src/ on sys.path so `import indexing_corpus_dataset` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Disable safetensors auto-conversion (avoids background thread errors when
# HuggingFace Hub is unreachable or returns empty responses).
os.environ.setdefault("SAFETENSORS_FAST_GPU", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import gc
import json
import torch
import shutil
import argparse
import warnings
import subprocess
import numpy as np
import importlib.util
from tqdm import tqdm
from typing import cast
from pathlib import Path
from transformers import AutoConfig, AutoTokenizer, AutoModel, AutoModelForMaskedLM
from transformers import DPRContextEncoder, DPRContextEncoderTokenizerFast

from searcher_component.shared.models import DOC_MODEL2PATH, MODEL2POOLING, left_padded
from searcher_component.shared.pooling import pooling

# SPLADE impact weights are stored as ints (Pyserini truncates floats when building
# the impact index), so weights are scaled and rounded first, as in Pyserini's
# prebuilt SPLADE indexes. Must match retriever._SPLADEQueryEncoderForImpact.
SPLADE_WEIGHT_SCALE = 100

# Canonical dataset root + path derivation (single source of truth in shared/layout.py).
from indexing_corpus_dataset.shared.layout import (
    DATASETS,
    default_corpus_path,
    default_index_dir,
)


def get_device(device_id=None):
    """Get the best available device (CUDA, MPS, or CPU).

    Args:
        device_id: Optional GPU device ID for CUDA systems (e.g., 0, 1, 2).
                   Ignored for MPS (Apple Silicon uses all cores automatically).
    """
    if torch.cuda.is_available():
        if device_id is not None:
            return torch.device(f"cuda:{device_id}")
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def load_model(retriever, model_path: str, use_fp16: bool = False, device=None):
    if device is None:
        device = get_device()

    if retriever == 'dpr':
        tokenizer = DPRContextEncoderTokenizerFast.from_pretrained(model_path)
        model = DPRContextEncoder.from_pretrained(model_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
        model = AutoModel.from_pretrained(model_path, trust_remote_code=True)

    # Last-token pooling (Qwen3 embedding models, AgentIR) reads the last
    # position: left padding, as the retrievers' query encoder.
    if left_padded(retriever):
        tokenizer.padding_side = "left"

    model.eval()
    model.to(device)

    # Note: MPS doesn't support float16 as well as CUDA, so only use fp16 on CUDA
    if use_fp16 and device.type == "cuda":
        model = model.half()

    print(f"Model loaded on device: {device}")
    return model, tokenizer

def resolve_corpus_files(corpus_path: str) -> list[str]:
    """Resolve corpus_path to a sorted list of .jsonl file paths.

    Accepts a single file or a directory (all *.jsonl inside).
    """
    if os.path.isdir(corpus_path):
        files = sorted(str(p) for p in Path(corpus_path).glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"No .jsonl files found in corpus directory: {corpus_path}")
        print(f"Found {len(files)} corpus file(s) in {corpus_path}:")
        for f in files:
            print(f"  {f}")
        return files
    return [corpus_path]

def count_corpus(corpus_files: list[str]) -> int:
    """Count total non-empty lines across corpus files."""
    total = 0
    for f in corpus_files:
        with open(f, encoding='utf-8') as fh:
            total += sum(1 for line in fh if line.strip())
    return total

def peek_corpus_has_title(corpus_files: list[str]) -> bool:
    """Check whether the first document in the corpus has a 'title' field."""
    for f in corpus_files:
        with open(f, encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if line:
                    return 'title' in json.loads(line)
    return False

def iter_corpus_batches(corpus_files: list[str], batch_size: int):
    """Stream corpus in batches of plain dicts, never writing to disk."""
    batch = []
    for f in corpus_files:
        with open(f, encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                batch.append(json.loads(line))
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
    if batch:
        yield batch


@torch.no_grad()
def _encode_batch_core(encoder, tokenizer, batch_texts, retriever, pooling_method, max_length, device):
    """Encode a single batch of texts, returning a numpy float32 array of embeddings.

    Shared by both single-GPU and multi-GPU (per-worker) encoding paths.
    """
    inputs = tokenizer(
        batch_texts,
        padding=True,
        truncation=True,
        return_tensors='pt',
        max_length=max_length,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    if "reasonir" in retriever:
        output = encoder(**inputs, return_dict=True)
        embeddings = pooling(None, output.last_hidden_state, inputs['attention_mask'], pooling_method)
    elif "dpr" in retriever:
        output = encoder(**inputs, return_dict=True)
        embeddings = pooling(output.pooler_output, None, None, pooling_method)
    elif "contriever" in retriever:
        output = encoder(**inputs, return_dict=True)
        embeddings = pooling(None, output.last_hidden_state, inputs['attention_mask'], pooling_method)
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
    elif pooling_method == "last_token":
        # Qwen3 embedding models and AgentIR (retriever.Encoder: the same).
        output = encoder(**inputs, return_dict=True)
        embeddings = pooling(None, output.last_hidden_state, inputs['attention_mask'], pooling_method)
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
    else:
        output = encoder(**inputs, return_dict=True)
        embeddings = pooling(output.pooler_output, output.last_hidden_state, inputs['attention_mask'], pooling_method)
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)

    return cast(torch.Tensor, embeddings).detach().cpu().numpy()


# Length-sorted batching: the corpus is read in chunks of this many batches and
# each chunk is encoded in batches of similar-length docs, so a batch pads to
# its own longest doc instead of to whichever long doc sits next to it in the
# corpus.  Embeddings are written back in corpus order, so the index is the same
# as with corpus-order batching (identical up to fp16 rounding); measured 1.3x
# faster on RAGTIME at max_length=1024, batch 16 (index_builder_test step 3b).
SORT_CHUNK_BATCHES = 256

# Rows of embeddings added to the FAISS index (and written to the embedding
# file) at a time: the embeddings are never copied whole.
ADD_CHUNK_ROWS = 65536


def record_text(doc: dict, corpus_has_title: bool, retriever: str) -> str:
    """Return the text encoded for one corpus record."""
    if corpus_has_title:
        text = '"' + doc.get('title', '') + '"\n' + doc.get('contents', '')
    else:
        text = doc.get('contents', '')
    if retriever == "e5":
        text = f"passage: {text}"
    return text


def encode_texts(encoder, tokenizer, texts, retriever, pooling_method, max_length, device,
                 batch_size, length_sorted=True, on_batch=None):
    """Encode ``texts`` in batches of ``batch_size``; return embeddings in input order.

    With ``length_sorted``, each batch groups texts of similar length (character
    count, a cheap proxy for token count), so less compute goes to padding.
    Embeddings keep the encoder's dtype (fp16 with ``use_fp16``), so buffered
    chunks take no more host memory than per-batch arrays did. ``on_batch(k)``,
    if given, is called with the size of each finished batch.
    """
    if length_sorted:
        order = np.argsort([len(t) for t in texts], kind="stable")
    else:
        order = np.arange(len(texts))
    embeddings = None
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        emb = _encode_batch_core(encoder, tokenizer, [texts[i] for i in idx],
                                 retriever, pooling_method, max_length, device)
        if embeddings is None:
            embeddings = np.empty((len(texts), emb.shape[1]), dtype=emb.dtype)
        embeddings[idx] = emb
        if on_batch is not None:
            on_batch(len(idx))
    return embeddings


def _encode_shard_worker(rank, world_size, corpus_files, corpus_size, corpus_has_title,
                         retriever, model_path, use_fp16, pooling_method,
                         max_length, batch_size, output_path, length_sorted,
                         ready, progress):
    """Worker process: load model on GPU ``rank`` and encode a contiguous shard of the corpus.

    Results are saved to ``output_path`` (numpy memmap) with shape metadata in
    ``output_path + '.shape.npy'``. The worker increments the shared ``ready``
    counter once its model is loaded and adds each encoded batch to the shared
    ``progress`` counter; the main process draws one progress bar from these.
    """
    device = torch.device(f"cuda:{rank}")

    # Compute contiguous shard boundaries
    docs_per_gpu = (corpus_size + world_size - 1) // world_size
    start_idx = rank * docs_per_gpu
    end_idx = min(start_idx + docs_per_gpu, corpus_size)
    n_docs = end_idx - start_idx

    if n_docs <= 0:
        print(f"[GPU {rank}] No documents in shard, skipping", flush=True)
        np.save(output_path + '.shape.npy', np.array([0, 0]))
        with ready.get_lock():
            ready.value += 1
        return

    print(f"[GPU {rank}] Loading model on cuda:{rank}")
    encoder, tokenizer = load_model(retriever, model_path, use_fp16, device)

    print(f"[GPU {rank}] Encoding docs [{start_idx:,}, {end_idx:,}) — {n_docs:,} documents", flush=True)
    with ready.get_lock():
        ready.value += 1
    all_embeddings = []
    chunk_texts = []
    chunk_size = batch_size * SORT_CHUNK_BATCHES
    doc_idx = 0

    def _advance(k):
        with progress.get_lock():
            progress.value += k

    def _flush_chunk():
        nonlocal chunk_texts
        all_embeddings.append(encode_texts(encoder, tokenizer, chunk_texts, retriever,
                                           pooling_method, max_length, device,
                                           batch_size, length_sorted, on_batch=_advance))
        chunk_texts = []

    for f in corpus_files:
        if doc_idx >= end_idx:
            break
        with open(f, encoding='utf-8') as fh:
            for line in fh:
                if doc_idx >= end_idx:
                    break
                line_s = line.strip()
                if not line_s:
                    continue
                if doc_idx >= start_idx:
                    chunk_texts.append(record_text(json.loads(line_s), corpus_has_title, retriever))
                    if len(chunk_texts) >= chunk_size:
                        _flush_chunk()
                doc_idx += 1

    if chunk_texts:
        _flush_chunk()

    # Save to memmap + shape metadata so the main process can reassemble;
    # chunk by chunk, so the shard is never held twice in memory.
    shape = (n_docs, all_embeddings[0].shape[1])
    memmap = np.memmap(output_path, dtype=np.float32, mode='w+', shape=shape)
    row = 0
    for part in all_embeddings:
        memmap[row:row + len(part)] = part
        row += len(part)
    memmap.flush()
    del memmap
    np.save(output_path + '.shape.npy', np.array(shape))

    del encoder, tokenizer, all_embeddings
    torch.cuda.empty_cache()


class Index_Builder:
    r"""A tool class used to build an index used in retrieval."""
    def __init__(self, retriever, model_path, corpus_path, save_dir, max_length, batch_size, use_fp16, pooling_method, faiss_type=None, index_path=None, embedding_path=None, save_embedding=False, faiss_gpu=False, device_id=None, length_sorted=True):
        self.retriever = retriever.lower()
        self.model_path = model_path
        self.corpus_path = corpus_path
        self.save_dir = save_dir
        self.index_save_path = None
        self.max_length = max_length
        self.batch_size = batch_size
        self.length_sorted = length_sorted
        self.use_fp16 = use_fp16
        self.pooling_method = pooling_method
        self.faiss_type = faiss_type if faiss_type is not None else 'Flat'
        self.embedding_path = embedding_path
        self.save_embedding = save_embedding
        self.faiss_gpu = faiss_gpu
        self.device_id = device_id
        # Derive corpus stem for naming index/embedding files
        self.corpus_stem = Path(corpus_path).stem if os.path.isfile(corpus_path) else os.path.basename(corpus_path.rstrip(os.sep))

        # Set device
        self.device = get_device(device_id)
        self.gpu_num = torch.cuda.device_count() if torch.cuda.is_available() else 0

        # Print device info
        print(f"\n{'='*50}")
        print("Device Configuration:")
        print(f"{'='*50}")
        print(f"Using device: {self.device}")
        if self.device.type == "cuda":
            print(f"Number of CUDA GPUs available: {self.gpu_num}")
            if device_id is not None:
                print(f"Selected GPU ID: {device_id}")
        elif self.device.type == "mps":
            print("MPS (Metal Performance Shaders) enabled")
            print("Note: MPS automatically uses all GPU cores")
        print(f"Batch size: {self.batch_size}")
        print(f"FP16 enabled: {self.use_fp16 and self.device.type == 'cuda'}")
        print(f"{'='*50}\n")
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        else:
            if not self._check_dir(self.save_dir):
                warnings.warn("Some files already exists in save dir and may be overwritten.", UserWarning)

        self.index_save_path = index_path if index_path is not None else self._resolve_index_path()
        self.embedding_save_path = os.path.join(self.save_dir, f"{self.corpus_stem}_{self.retriever}.memmap")
        # The multi-GPU shard directory (encode_all), removed after the index is built.
        self._shard_dir = None
        self.corpus_files = None
        self.corpus_size = 0
        self.corpus_has_title = False
        if self.retriever in {"bm25", "spladepp", "spladev3"}:
            print(f"Skipping corpus load for {self.retriever}.")
        elif self.embedding_path is not None:
            print(f"Skipping corpus load - using pre-computed embeddings from {self.embedding_path}")
        else:
            self.corpus_files = resolve_corpus_files(self.corpus_path)
            print("Counting corpus documents (streaming, no disk cache)...")
            self.corpus_size = count_corpus(self.corpus_files)
            self.corpus_has_title = peek_corpus_has_title(self.corpus_files)
            print(f"Corpus: {self.corpus_size:,} documents, has_title={self.corpus_has_title}")

    @staticmethod
    def _check_dir(dir_path):
        r"""Check if the dir path exists and if there is content."""
        if os.path.isdir(dir_path):
            if len(os.listdir(dir_path)) > 0:
                return False
        else:
            os.makedirs(dir_path, exist_ok=True)
        return True

    @staticmethod
    def _ensure_module_available(module_name, extra_message=""):
        if importlib.util.find_spec(module_name) is None:
            hint = f" Please install it via `{extra_message}`." if extra_message else ""
            raise ModuleNotFoundError(f"Required module '{module_name}' is not installed.{hint}")

    def _resolve_index_path(self):
        if self.retriever == "bm25":
            return os.path.join(self.save_dir, f"{self.corpus_stem}_bm25_index")
        if self.retriever == "spladepp":
            return os.path.join(self.save_dir, f"{self.corpus_stem}_spladepp_index")
        if self.retriever == "spladev3":
            return os.path.join(self.save_dir, f"{self.corpus_stem}_spladev3_index")
        return os.path.join(self.save_dir, f"{self.corpus_stem}_{self.retriever}_{self.faiss_type}.index")

    def build_index(self):
        r"""Constructing different indexes based on selective retrieval method."""
        if self.retriever == "bm25":
            self.build_bm25_index()
        elif self.retriever in ("spladepp", "spladev3"):
            self.build_splade_index()
        else:
            self.build_dense_index()

    def build_bm25_index(self):
        """Build BM25 index using Pyserini.
        Reference: https://github.com/castorini/pyserini/blob/master/docs/usage-index.md
        """
        index_dir = self.index_save_path
        os.makedirs(index_dir, exist_ok=True)

        # Pyserini indexes every file of its input directory: a corpus file
        # is given through a folder holding only it (a hard link, else a
        # symbolic link), so the other corpora next to it (e.g. ecommerce.jsonl
        # beside wiki_partial.jsonl) stay out.  A corpus directory is indexed
        # whole.
        single_dir = None
        if os.path.isdir(self.corpus_path):
            corpus_dir = os.path.abspath(self.corpus_path)
        else:
            corpus_file = os.path.realpath(self.corpus_path)
            single_dir = os.path.join(self.save_dir, f"_bm25_input_{self.corpus_stem}_{os.getpid()}")
            os.makedirs(single_dir, exist_ok=True)
            link = os.path.join(single_dir, os.path.basename(corpus_file))
            try:
                os.link(corpus_file, link)
            except OSError:
                os.symlink(corpus_file, link)
            corpus_dir = single_dir

        print("Start building bm25 index...")
        pyserini_args = [
            "--collection", "JsonCollection",
            "--input", corpus_dir,
            "--index", index_dir,
            "--generator", "DefaultLuceneDocumentGenerator",
            "--threads", "1",
            "--storePositions",
            "--storeDocvectors",
            "--storeRaw"
        ]
        try:
            subprocess.run(["python", "-m", "pyserini.index.lucene"] + pyserini_args, check=True)
        finally:
            if single_dir is not None:
                shutil.rmtree(single_dir, ignore_errors=True)
        print(f"Finish! BM25 index stored at {index_dir}")

    def build_splade_index(self):
        """Build a SPLADE impact index using direct encoding or existing vectors.jsonl."""
        self._ensure_module_available("pyserini", "pip install pyserini[impact]")

        index_dir = self.index_save_path
        if os.path.exists(index_dir):
            shutil.rmtree(index_dir)
        os.makedirs(index_dir, exist_ok=True)

        # Use existing vectors if embedding_path points to vectors.jsonl or a dir containing it
        use_existing_vectors = False
        if self.embedding_path is not None:
            if os.path.isfile(self.embedding_path):
                if os.path.basename(self.embedding_path) == "vectors.jsonl":
                    vector_dir = os.path.dirname(os.path.abspath(self.embedding_path))
                    use_existing_vectors = True
            elif os.path.isdir(self.embedding_path):
                vectors_file = os.path.join(self.embedding_path, "vectors.jsonl")
                if os.path.isfile(vectors_file):
                    vector_dir = os.path.abspath(self.embedding_path.rstrip(os.sep))
                    use_existing_vectors = True
            if use_existing_vectors:
                print(f"Using existing {self.retriever} vectors from {vector_dir} (indexing only).")

        if not use_existing_vectors:
            if not self.model_path:
                raise ValueError(f"{self.retriever} requires a valid model path or --embedding_path to vectors.jsonl.")
            vector_dir = os.path.join(self.save_dir, f"{self.retriever}_vectors")
            if os.path.exists(vector_dir):
                shutil.rmtree(vector_dir)
            os.makedirs(vector_dir, exist_ok=True)

            print(f"Loading SPLADE model: {self.model_path}")
            tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            model = AutoModelForMaskedLM.from_pretrained(self.model_path)
            model.eval()
            model.to(self.device)
            if self.use_fp16 and self.device.type == "cuda":
                model = model.half()
            if self.gpu_num > 1 and self.device.type == "cuda":
                print(f"Using DataParallel for {self.retriever} encoding across {self.gpu_num} GPUs")
                model = torch.nn.DataParallel(model)
                self.batch_size = self.batch_size * self.gpu_num

            print(f"Encoding corpus with {self.retriever} (batch size: {self.batch_size})...")
            self._encode_splade_corpus(model, tokenizer, vector_dir)

            del model, tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()

        cpu_threads = max(1, min(os.cpu_count() or 1, 32))
        index_cmd = [
            "python", "-m", "pyserini.index.lucene",
            "--collection", "JsonVectorCollection",
            "--input", vector_dir,
            "--index", index_dir,
            "--generator", "DefaultLuceneDocumentGenerator",
            "--threads", str(cpu_threads),
            "--impact",
            "--pretokenized"
        ]

        print(f"Building Lucene impact index for {self.retriever} outputs...")
        subprocess.run(index_cmd, check=True)

        if not use_existing_vectors:
            if not self.save_embedding and os.path.isdir(vector_dir):
                shutil.rmtree(vector_dir)
                print("Temporary SPLADE vector directory removed.")
            else:
                print(f"SPLADE vector dumps preserved at {vector_dir}")

        print(f"Finish! {self.retriever} index stored at {index_dir}")

    @torch.no_grad()
    def _encode_splade_corpus(self, model, tokenizer, output_dir):
        """Encode corpus with SPLADE model and save as Pyserini JsonVectorCollection format."""
        corpus_files = resolve_corpus_files(self.corpus_path)

        print("Counting documents...")
        total_docs = count_corpus(corpus_files)
        print(f"Total documents: {total_docs:,}")

        output_file = os.path.join(output_dir, "vectors.jsonl")
        with open(output_file, 'w', encoding='utf-8') as out_f:
            batch_texts, batch_ids = [], []
            doc_count = 0
            pbar = tqdm(total=total_docs, desc='Encoding')

            for corpus_file in corpus_files:
                with open(corpus_file, encoding='utf-8') as in_f:
                    for line in in_f:
                        line = line.strip()
                        if not line:
                            continue
                        doc = json.loads(line)
                        batch_texts.append(doc.get('contents', ''))
                        batch_ids.append(doc.get('id', str(doc_count)))
                        doc_count += 1

                        if len(batch_texts) >= self.batch_size:
                            self._process_splade_batch(batch_texts, batch_ids, model, tokenizer, out_f)
                            pbar.update(len(batch_texts))
                            batch_texts, batch_ids = [], []

            if batch_texts:
                self._process_splade_batch(batch_texts, batch_ids, model, tokenizer, out_f)
                pbar.update(len(batch_texts))
            pbar.close()

        print(f"Encoded vectors saved to {output_file}")

    def _process_splade_batch(self, batch_texts, batch_ids, model, tokenizer, output_file):
        """Process a batch of documents with SPLADE encoding."""
        inputs = tokenizer(
            batch_texts,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors='pt'
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = model(**inputs)

        # SPLADE: log(1 + ReLU(MLM_logits)) with max pooling over sequence
        relu_log = torch.log(1 + torch.relu(outputs.logits))
        relu_log = relu_log * inputs['attention_mask'].unsqueeze(-1).expand_as(relu_log)
        logits = torch.max(relu_log, dim=1)[0]

        quantized = torch.round(logits.float() * SPLADE_WEIGHT_SCALE).int()

        for doc_id, doc_weights in zip(batch_ids, quantized):
            non_zero = torch.nonzero(doc_weights > 0, as_tuple=True)[0]
            if len(non_zero) > 0:
                tokens = tokenizer.convert_ids_to_tokens(non_zero.cpu().tolist())
                weights = doc_weights[non_zero].cpu().tolist()
                vector = dict(zip(tokens, weights))
            else:
                vector = {}
            output_file.write(json.dumps({'id': doc_id, 'contents': '', 'vector': vector}) + '\n')

        del inputs, outputs, logits, quantized
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def _load_embedding(self, embedding_path, corpus_size, hidden_size):
        return np.memmap(
            embedding_path,
            mode="r",
            dtype=np.float32
        ).reshape(corpus_size, hidden_size)

    def _save_embedding(self, parts):
        """Write the embeddings (*parts*, in row order) as one float32 memmap;
        to a temp file first, moved into place when complete."""
        shape = (sum(len(p) for p in parts), parts[0].shape[1])
        tmp_path = self.embedding_save_path + ".tmp"
        memmap = np.memmap(tmp_path, shape=shape, mode="w+", dtype=np.float32)
        row = 0
        for part in parts:
            for i in tqdm(range(0, len(part), ADD_CHUNK_ROWS), leave=False, desc="Saving Embeddings"):
                chunk = part[i:i + ADD_CHUNK_ROWS]
                memmap[row:row + len(chunk)] = chunk
                row += len(chunk)
        memmap.flush()
        del memmap
        os.replace(tmp_path, self.embedding_save_path)

    def encode_all(self):
        """Encode all corpus documents; the embeddings as a list of float32
        arrays (parts) in row order.  Dispatches to multi-GPU sharding when
        available (the parts are then the shard memmaps, in ``self._shard_dir``
        until the caller removes it)."""
        use_multi_gpu = (
            self.gpu_num > 1
            and self.device.type == "cuda"
            and self.device_id is None
        )
        if use_multi_gpu:
            return self._encode_all_multi_gpu()

        # --- Single device path (GPU / CPU / MPS) ---
        all_embeddings = []
        chunk_size = self.batch_size * SORT_CHUNK_BATCHES
        with tqdm(total=self.corpus_size, desc='Inference Embeddings:', unit='doc') as pbar:
            for chunk_docs in iter_corpus_batches(self.corpus_files, chunk_size):
                texts = [record_text(doc, self.corpus_has_title, self.retriever) for doc in chunk_docs]
                emb = encode_texts(
                    self.encoder, self.tokenizer, texts,
                    self.retriever, self.pooling_method,
                    self.max_length, self.device,
                    self.batch_size, self.length_sorted,
                )
                all_embeddings.append(emb.astype(np.float32, copy=False))
                pbar.update(len(texts))

        return all_embeddings

    def _encode_all_multi_gpu(self):
        """Encode corpus using process-based sharding — one model replica per GPU.

        Each GPU independently encodes a contiguous shard of the corpus.
        This avoids the GPU-0 memory bottleneck and communication overhead of
        DataParallel, giving near-linear scaling.
        """
        import time
        import torch.multiprocessing as mp

        print(f"\n{'='*50}")
        print("Multi-GPU Encoding (process-based sharding)")
        print(f"GPUs: {self.gpu_num}, Batch size per GPU: {self.batch_size}, "
              f"length-sorted batching: {self.length_sorted}")
        print(f"Corpus: {self.corpus_size:,} documents")
        print(f"{'='*50}\n")

        # Use a sub-directory under save_dir (fast storage) for shard files, one per
        # corpus + retriever so concurrent builds into the same save_dir do not collide
        shard_dir = os.path.join(self.save_dir, f'_encoding_shards_{self.corpus_stem}_{self.retriever}')
        os.makedirs(shard_dir, exist_ok=True)
        self._shard_dir = shard_dir
        shard_paths = [os.path.join(shard_dir, f'shard_{i}.memmap') for i in range(self.gpu_num)]

        ctx = mp.get_context('spawn')
        ready = ctx.Value('i', 0)     # workers with model loaded (or empty shard)
        progress = ctx.Value('q', 0)  # documents encoded, summed over all workers
        processes = []
        for rank in range(self.gpu_num):
            p = ctx.Process(
                target=_encode_shard_worker,
                args=(
                    rank, self.gpu_num,
                    self.corpus_files, self.corpus_size, self.corpus_has_title,
                    self.retriever, self.model_path, self.use_fp16, self.pooling_method,
                    self.max_length, self.batch_size, shard_paths[rank],
                    self.length_sorted, ready, progress,
                ),
            )
            p.start()
            processes.append(p)

        # One aggregated bar in the main process. Per-worker bars would interleave
        # their carriage returns in a non-TTY slurm log. Start it only after every
        # worker has finished loading, so the workers' startup lines do not land
        # in the middle of the bar. In a log file, refresh every 30 s: `tail -f`
        # still renders the bar in place, and the file grows by ~3 KB per hour.
        while ready.value < self.gpu_num and any(p.is_alive() for p in processes):
            time.sleep(1)
        is_tty = sys.stderr.isatty()
        with tqdm(total=self.corpus_size, desc='Encoding', unit='doc', unit_scale=True,
                  mininterval=1 if is_tty else 30, ncols=None if is_tty else 100) as pbar:
            while any(p.is_alive() for p in processes):
                time.sleep(1)
                pbar.update(progress.value - pbar.n)
            pbar.update(progress.value - pbar.n)

        for p in processes:
            p.join()

        # Check for worker failures
        for i, p in enumerate(processes):
            if p.exitcode != 0:
                shutil.rmtree(shard_dir, ignore_errors=True)
                raise RuntimeError(f"GPU {i} worker exited with code {p.exitcode}")

        # The shard embeddings in order, read from their memmaps (not copied):
        # the index takes them chunk by chunk.
        shards = []
        for path in shard_paths:
            shape = tuple(int(n) for n in np.load(path + '.shape.npy'))
            if shape[0] == 0:
                continue
            shards.append(np.memmap(path, dtype=np.float32, mode='r', shape=shape))

        print(f"Total embeddings: {sum(len(s) for s in shards):,} rows from {len(shards)} shard(s)")
        return shards

    @torch.no_grad()
    def build_dense_index(self):
        """Encode documents with a dense model and build a FAISS index."""
        import faiss
        if os.path.exists(self.index_save_path):
            print("The index file already exists and will be overwritten.")

        use_multi_gpu = (
            self.gpu_num > 1
            and self.device.type == "cuda"
            and self.device_id is None
        )

        if self.embedding_path is not None:
            # The model's config (not its weights) gives the hidden size.
            hidden_size = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True).hidden_size
            embedding_file_size = os.path.getsize(self.embedding_path)
            corpus_size = embedding_file_size // (hidden_size * 4)
            print(f"Inferred corpus size from embedding file: {corpus_size:,} documents")
            parts = [self._load_embedding(self.embedding_path, corpus_size, hidden_size)]
        else:
            if not use_multi_gpu:
                # Single device: load model here; encode_all uses self.encoder
                self.encoder, self.tokenizer = load_model(
                    retriever=self.retriever,
                    model_path=self.model_path,
                    use_fp16=self.use_fp16,
                    device=self.device,
                )
            # Multi-GPU workers load their own model replicas
            parts = self.encode_all()
            if not use_multi_gpu:
                del self.encoder, self.tokenizer
                gc.collect()
            self.corpus_files = None  # release file handles / metadata

        try:
            if self.embedding_path is None and self.save_embedding:
                self._save_embedding(parts)
            print("Creating index")
            dim = parts[0].shape[-1]
            faiss_index = faiss.index_factory(dim, self.faiss_type, faiss.METRIC_INNER_PRODUCT)

            # GPU faiss is only available with the faiss-gpu package. The project
            # runs faiss-cpu (GPU faiss is built for CUDA 12, incompatible with the
            # CUDA-13 torch vLLM requires), so guard the GPU path and fall back to a
            # CPU build, same pattern as DenseRetriever in searcher_component.
            on_gpu = self.faiss_gpu and hasattr(faiss, 'GpuMultipleClonerOptions')
            if self.faiss_gpu and not on_gpu:
                print("WARNING: faiss_gpu=True but faiss-cpu is installed; "
                      "building the index on CPU instead.")
            if on_gpu:
                co = faiss.GpuMultipleClonerOptions()
                co.useFloat16 = True
                co.shard = True
                faiss_index = faiss.index_cpu_to_all_gpus(faiss_index, co)
            if not faiss_index.is_trained:
                # A trained index type (e.g. IVF) trains on all embeddings at once.
                faiss_index.train(np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32))
            # Added chunk by chunk from the parts (shard memmaps on multi-GPU),
            # so the embeddings are never copied whole.
            for part in parts:
                for i in range(0, len(part), ADD_CHUNK_ROWS):
                    faiss_index.add(np.ascontiguousarray(part[i:i + ADD_CHUNK_ROWS], dtype=np.float32))
            if on_gpu:
                faiss_index = faiss.index_gpu_to_cpu(faiss_index)
        finally:
            del parts
            gc.collect()
            if self._shard_dir is not None:
                shutil.rmtree(self._shard_dir, ignore_errors=True)
                self._shard_dir = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()

        # Written next to the final path, then moved into place: a build that
        # dies while writing leaves the previous index (or none), never a
        # truncated one.
        tmp_path = self.index_save_path + ".tmp"
        faiss.write_index(faiss_index, tmp_path)
        os.replace(tmp_path, self.index_save_path)
        print("Finish!")


def main():
    from indexing_corpus_dataset.indexing.index_config import (
        BUILD_DEFAULTS, BUILD_CONFIG_DEFAULT, resolve_index_config, resolve_split_defaults,
        resolve_max_length,
    )

    parser = argparse.ArgumentParser(description="Creating index...")
    parser.add_argument('--config', type=str, default=BUILD_CONFIG_DEFAULT, help='Path to the YAML config holding the mostly-fixed index-build variables. Any value in it can be overridden by passing the matching --flag.')
    parser.add_argument('--retriever', type=str, default='qwen3_emb_4b', dest='retriever', choices=list(MODEL2POOLING))
    parser.add_argument('--dataset', type=str, default='browsecomp_plus', choices=list(DATASETS), help='Dataset name; corpus and index paths are derived from it.')

    args, extras = parser.parse_known_args()

    # Merge file-backed config (+ any CLI overrides) onto args.
    resolve_index_config(args, BUILD_DEFAULTS, extras)

    # Auto-select dataset_year / subset left null in config.
    resolve_split_defaults(args)

    # Auto-derive corpus_path from dataset/subset (the corpus stem encodes the
    # subset, so the saved index is named per dataset/subset by Index_Builder).
    if args.corpus_path is None:
        args.corpus_path = str(default_corpus_path(
            args.dataset, args.subset, partial=args.trqa_partial))
        print(f"Auto-selected corpus path: {args.corpus_path}")

    # Auto-select max_length left null in config (per dataset for qwen3).
    resolve_max_length(args)

    # Derive save_dir as {dataset_root}/indices/ (sibling of the corpus/ directory)
    if args.save_dir is None:
        args.save_dir = str(default_index_dir(args.dataset))
        print(f"Auto-selected save dir: {args.save_dir}")

    args.model_path = DOC_MODEL2PATH[args.retriever]
    pooling_method = MODEL2POOLING.get(args.retriever)

    # Consolidated hyperparameter banner — printed once, at the top, before any
    # corpus loading / encoding so the run's full config is the first thing in
    # the log.
    print("\n" + "=" * 60)
    print("INDEX BUILD CONFIGURATION")
    print("=" * 60)
    for k, v in [
        ("retriever", args.retriever),
        ("model_path", args.model_path),
        ("pooling_method", pooling_method),
        ("dataset", args.dataset),
        ("subset", args.subset),
        ("dataset_year", args.dataset_year),
        ("corpus_path", args.corpus_path),
        ("save_dir", args.save_dir),
        ("index_path", args.index_path),
        ("embedding_path", args.embedding_path),
        ("max_length", args.max_length),
        ("batch_size", args.batch_size),
        ("length_sorted", args.length_sorted),
        ("faiss_type", args.faiss_type),
        ("faiss_gpu", args.faiss_gpu),
        ("use_fp16", args.use_fp16),
        ("save_embedding", args.save_embedding),
        ("device_id", args.device_id),
    ]:
        print(f"  {k:<16}: {v}")
    print("=" * 60 + "\n")

    index_builder = Index_Builder(
        retriever=args.retriever,
        model_path=args.model_path,
        corpus_path=args.corpus_path,
        save_dir=args.save_dir,
        max_length=args.max_length,
        batch_size=args.batch_size,
        use_fp16=args.use_fp16,
        pooling_method=pooling_method,
        faiss_type=args.faiss_type,
        index_path=args.index_path,
        embedding_path=args.embedding_path,
        save_embedding=args.save_embedding,
        faiss_gpu=args.faiss_gpu,
        device_id=args.device_id,
        length_sorted=args.length_sorted,
    )
    index_builder.build_index()


if __name__ == "__main__":
    main()


# --- Example usage ---
#
# Index and embedding files are saved in {dataset_root}/indices/ (sibling of corpus/).
# Naming: {corpus_stem}_{retriever}_{faiss_type}.index / .memmap
#
# python src/indexing_corpus_dataset/indexing/index_builder.py
# python src/indexing_corpus_dataset/indexing/index_builder.py --dataset browsecomp_plus --retriever bge
# python src/indexing_corpus_dataset/indexing/index_builder.py --dataset infoseek_hard
