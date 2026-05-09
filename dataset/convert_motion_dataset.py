"""Convert HY-Motion parquet dataset to Flow-GRPO train.txt / test.txt format.

Scans parquet shards under INPUT_PATH/data, extracts the chosen caption field's
`raw_text`, and writes one prompt per line.

Speed note: caption fields are structs containing `raw_text` plus large
`text_vec` / `text_ctxt` embeddings. Reading the whole struct takes ~10s/file.
Reading only the `raw_text` subfield takes ~0.2s/file.

Resumable: progress is checkpointed to OUTPUT_PATH/.progress/. Re-running the
script skips already-processed parquet files. Delete the .progress directory
to start over.
"""

import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq
from tqdm import tqdm

# ============== Configuration ==============
INPUT_PATH = [
    "/home/ss-oss-intern/user/yifan/datasets/training_data_v3_wo_rewrite_new_structure",
]
OUTPUT_PATH = "/home/yuqi/flow_grpo/dataset/hy_motion"
PROMPT_MODE = "combined"  # combined / semantic / motion_sequence / combined_rewritten

# Max prompts to keep (after dedup). Set to None or 0 for no limit.
LIMIT = 10000
# Parallel workers. Remote storage usually saturates around 8-16; more is slower.
NUM_WORKERS = 16
# Flush progress every N files completed (resume-on-restart granularity).
SAVE_EVERY = 100
# Files submitted per batch; small batches let us stop early when LIMIT is hit.
BATCH_SIZE = NUM_WORKERS * 4

# ============== Constants ==============
PROMPT_MODE_TO_FIELD = {
    "combined": "caption_combined",
    "semantic": "caption_semantic",
    "motion_sequence": "caption_motion_seq",
    "combined_rewritten": "caption_combined_rewritten",
}
TEST_RATIO = 0.01
RANDOM_SEED = 42


def _read_raw_texts(path_field: tuple[str, str]) -> tuple[str, list[str]]:
    """Read only the `raw_text` subfield of the caption struct (fast)."""
    path, field = path_field
    table = pq.read_table(path, columns=[f"{field}.raw_text"])
    column = table["raw_text"]
    out: list[str] = []
    for i in range(column.length()):
        v = column[i].as_py()
        if not v:
            continue
        text = str(v).strip()
        if text:
            out.append(text)
    return path, out


def iter_parquet_files(roots) -> list[Path]:
    if isinstance(roots, str):
        roots = [roots]
    files: list[Path] = []
    for root in roots:
        data_dir = Path(root) / "data"
        if not data_dir.is_dir():
            raise FileNotFoundError(f"No data/ folder under {root}")
        files.extend(sorted(data_dir.glob("*.parquet")))
    return files


def _flush_progress(processed_path: Path, prompts_path: Path,
                    new_processed: list[str], new_prompts: list[str]) -> None:
    if new_processed:
        with processed_path.open("a", encoding="utf-8") as f:
            f.writelines(p + "\n" for p in new_processed)
    if new_prompts:
        with prompts_path.open("a", encoding="utf-8") as f:
            f.writelines(p + "\n" for p in new_prompts)


def main() -> None:
    if PROMPT_MODE not in PROMPT_MODE_TO_FIELD:
        raise ValueError(f"Invalid PROMPT_MODE: {PROMPT_MODE}, choose from {list(PROMPT_MODE_TO_FIELD)}")
    field = PROMPT_MODE_TO_FIELD[PROMPT_MODE]
    print(f"[config] prompt_mode={PROMPT_MODE} -> field={field}")
    print(f"[config] limit={LIMIT}, num_workers={NUM_WORKERS}, save_every={SAVE_EVERY}")

    out_dir = Path(OUTPUT_PATH)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_dir = out_dir / ".progress"
    progress_dir.mkdir(exist_ok=True)
    processed_path = progress_dir / f"processed_{PROMPT_MODE}.txt"
    prompts_path = progress_dir / f"prompts_{PROMPT_MODE}.txt"

    # Load checkpoint.
    processed_set: set[str] = set()
    if processed_path.exists():
        with processed_path.open("r", encoding="utf-8") as f:
            processed_set = {line.strip() for line in f if line.strip()}
    prompts: list[str] = []
    seen: set[str] = set()
    if prompts_path.exists():
        with prompts_path.open("r", encoding="utf-8") as f:
            for line in f:
                t = line.rstrip("\n")
                if t and t not in seen:
                    seen.add(t)
                    prompts.append(t)
    if processed_set or prompts:
        print(f"[resume] processed_files={len(processed_set)}, cached_prompts={len(prompts)}")

    files = iter_parquet_files(INPUT_PATH)
    pending = [p for p in files if str(p) not in processed_set]
    print(f"[scan] total={len(files)}, pending={len(pending)}")

    limit = LIMIT if LIMIT and LIMIT > 0 else None
    if limit is not None and len(prompts) >= limit:
        print(f"[skip] cached prompts already >= limit ({len(prompts)} >= {limit})")
    else:
        # Process in batches so we can stop early as soon as LIMIT is reached.
        pbar = tqdm(total=len(pending), desc="reading parquet")
        pending_processed: list[str] = []
        pending_prompts: list[str] = []
        stop = False
        try:
            with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
                for batch_start in range(0, len(pending), BATCH_SIZE):
                    if stop:
                        break
                    batch = pending[batch_start:batch_start + BATCH_SIZE]
                    futures = {ex.submit(_read_raw_texts, (str(p), field)): p for p in batch}
                    for fut in as_completed(futures):
                        p = futures[fut]
                        try:
                            _, texts = fut.result()
                        except Exception as exc:
                            print(f"[warn] {p}: {exc}")
                            continue
                        for t in texts:
                            if t in seen:
                                continue
                            seen.add(t)
                            prompts.append(t)
                            pending_prompts.append(t)
                            if limit is not None and len(prompts) >= limit:
                                stop = True
                                break
                        pending_processed.append(str(p))
                        pbar.update(1)
                        pbar.set_postfix(prompts=len(prompts))
                        if len(pending_processed) >= SAVE_EVERY or stop:
                            _flush_progress(processed_path, prompts_path,
                                            pending_processed, pending_prompts)
                            pending_processed.clear()
                            pending_prompts.clear()
                        if stop:
                            break
        finally:
            pbar.close()
            _flush_progress(processed_path, prompts_path,
                            pending_processed, pending_prompts)

    print(f"[extract] unique non-empty prompts: {len(prompts)}")
    if not prompts:
        raise RuntimeError(f"No prompts extracted; field '{field}' may be empty")

    if limit is not None and len(prompts) > limit:
        prompts = prompts[:limit]

    random.Random(RANDOM_SEED).shuffle(prompts)
    n_test = max(1, int(len(prompts) * TEST_RATIO))
    test_prompts = prompts[:n_test]
    train_prompts = prompts[n_test:]

    train_path = out_dir / "train.txt"
    test_path = out_dir / "test.txt"
    train_path.write_text("\n".join(train_prompts) + "\n", encoding="utf-8")
    test_path.write_text("\n".join(test_prompts) + "\n", encoding="utf-8")
    print(f"[done] train={len(train_prompts)} -> {train_path}")
    print(f"[done] test={len(test_prompts)} -> {test_path}")
    print(f"[note] checkpoint at {progress_dir}; delete to start over.")


if __name__ == "__main__":
    main()
