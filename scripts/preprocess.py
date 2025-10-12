#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepare local Amazon-2023-like rawdata (JSONL) into RecBole atomic files.

Inputs:
  - dataset.jsonl         : interactions (reviews)
  - meta_dataset.jsonl    : item metadata

Features:
  - iterative k-core filtering on user/item interaction counts
  - templated fusion of review & item text fields
  - sentence-transformers embeddings -> float_seq column

Change (2025-10-03):
  - Ensure the .item file ONLY contains items that appear in the (post k-core) reviews.
    Implementation: filter `items` and `item_out` by `inter_f["item_id"]`.

References:
  - RecBole Atomic Files format & data settings:
      https://recbole.io/docs/user_guide/data/atomic_files.html
      https://recbole.io/docs/user_guide/config/data_settings.html
  - Running a new dataset in RecBole:
      https://recbole.io/docs/user_guide/usage/running_new_dataset.html
  - Sentence-Transformers quickstart / models:
      https://www.sbert.net/docs/quickstart.html
      https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
"""

import os
import argparse
from typing import List, Dict, Iterable, Optional
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


def read_jsonl(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_json(path, lines=True)


def ensure_item_id(df: pd.DataFrame, item_id_col: str) -> pd.Series:
    """Return a Series 'item_id' with fallbacks if needed."""
    if item_id_col in df.columns:
        return df[item_id_col]
    # common fallbacks
    for alt in ("parent_asin", "asin", "itemID", "item"):
        if alt in df.columns:
            return df[alt]
    raise ValueError(
        f"Cannot find item id column; tried '{item_id_col}', parent_asin, asin, itemID, item"
    )


def to_hashable(obj):
    """Convert JSON-like objects (list/dict) to hashable structures for deduplication.

    Lists become tuples; dicts become sorted (key, value) tuples. NaNs become None.
    """
    if isinstance(obj, list):
        return tuple(to_hashable(x) for x in obj)
    if isinstance(obj, dict):
        return tuple(sorted((k, to_hashable(v)) for k, v in obj.items()))
    # handle pandas NA scalars gracefully
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return obj


def iterative_kcore(
    inter: pd.DataFrame, min_u: int, min_i: int, ucol: str, icol: str
) -> pd.DataFrame:
    """Drop users/items with interactions < thresholds until stable."""
    cur = inter.copy()
    prev_len = -1
    while prev_len != len(cur):
        prev_len = len(cur)
        # users
        u_keep = cur.groupby(ucol)[icol].size()
        cur = cur[cur[ucol].isin(u_keep[u_keep >= min_u].index)]
        # items
        i_keep = cur.groupby(icol)[ucol].size()
        cur = cur[cur[icol].isin(i_keep[i_keep >= min_i].index)]
    return cur.reset_index(drop=True)


def build_fused_text(
    inter_row: Dict,
    item_row: Optional[Dict],
    tpl: str,
    review_cols: List[str],
    item_cols: List[str],
) -> str:
    data = {}
    for c in review_cols:
        data[f"review_{c}"] = "" if pd.isna(inter_row.get(c)) else str(inter_row.get(c))
    for c in item_cols:
        v = None if item_row is None else item_row.get(c)
        if isinstance(v, list):
            v = " ".join(map(str, v))
        data[f"item_{c}"] = "" if (v is None or (isinstance(v, float) and pd.isna(v))) else str(v)
    try:
        return tpl.format(**data).strip()
    except KeyError as e:
        missing = str(e).strip("'")
        raise KeyError(
            f"Template placeholder {{{missing}}} not found. "
            f"Use review_* from {review_cols} and item_* from {item_cols}."
        )


def encode_batches(
    model: SentenceTransformer, texts: Iterable[str], batch_size: int = 128
) -> List[List[float]]:
    vecs = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=False,
    )
    return [list(map(float, v)) for v in vecs]


def vec_to_float_seq(v: List[float]) -> str:
    return " ".join(f"{x:.6f}" for x in v)


def save_inter(prefix: str, df: pd.DataFrame, write_emb: bool, emb_col: str):
    out = f"{prefix}.inter"
    header = ["user_id:token", "item_id:token", "rating:float", "timestamp:float"]
    cols = ["user_id", "item_id", "rating", "timestamp"]
    if write_emb and emb_col in df.columns:
        header.append("text_emb:float_seq")
        cols.append(emb_col)
    df2 = df[cols].copy()
    df2["rating"] = pd.to_numeric(df2["rating"], errors="coerce")
    df2["timestamp"] = pd.to_numeric(df2["timestamp"], errors="coerce")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")
        df2.to_csv(f, sep="\t", index=False, header=False)
    print(f"Wrote {out} rows={len(df2)}")


def save_item(
    prefix: str,
    df: pd.DataFrame,
    write_emb: bool,
    emb_col: str,
    store_raw: bool,
):
    out = f"{prefix}.item"
    header = ["item_id:token"]
    cols = ["item_id"]
    if store_raw and "text_raw" in df.columns:
        header.append("text_raw:token_seq")
        cols.append("text_raw")
    if write_emb and emb_col in df.columns:
        header.append("text_emb:float_seq")
        cols.append(emb_col)
    df2 = df[cols].drop_duplicates("item_id")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")
        df2.to_csv(f, sep="\t", index=False, header=False)
    print(f"Wrote {out} rows={len(df2)}")


def main():
    ap = argparse.ArgumentParser(
        "Convert local JSONL rawdata to RecBole atomic files"
    )
    # input paths
    ap.add_argument("--data", default="All_Beauty", help="dataset name")

    # column mapping for interactions
    ap.add_argument("--user-col", default="user_id")
    ap.add_argument(
        "--item-col", default="parent_asin", help="if missing, will try parent_asin/asin"
    )
    ap.add_argument("--rating-col", default="rating")
    ap.add_argument("--time-col", default="timestamp")

    # review / item text columns & template
    ap.add_argument(
        "--review-text-cols",
        default="title,text",
        help="comma-separated columns from interactions",
    )
    ap.add_argument(
        "--item-text-cols",
        default="title,description",
        help="comma-separated columns from item meta",
    )
    ap.add_argument(
        "--template",
        default=(
            "Review Title: {review_title}\n"
            "Review Text: {review_text}\n"
            "Item Title: {item_title}\n"
            "Item Desc: {item_description}"
        ),
        help="Python str.format template; use {review_<col>} and {item_<col>}",
    )

    # k-core thresholds
    ap.add_argument("--min-user-inter", type=int, default=5)
    ap.add_argument("--min-item-inter", type=int, default=5)

    # embedding options
    ap.add_argument("--st-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--write-inter-emb", default=True)
    ap.add_argument("--write-item-emb", default=True)
    ap.add_argument("--store-raw-item-text", action="store_true")

    # output
    ap.add_argument("--out-dir", default="processed", help="RecBole data_path")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ds_dir = os.path.join(args.out_dir, args.data)
    os.makedirs(ds_dir, exist_ok=True)
    prefix = os.path.join(ds_dir, args.data)

    # Fix: use Path objects correctly
    review_path = Path("raw_data") / args.data / f"{args.data}.jsonl"
    meta_path = Path("raw_data") / args.data / f"meta_{args.data}.jsonl"

    # -------- Load data
    inter_raw = read_jsonl(str(review_path))
    # exact-duplicate removal for reviews with unhashable cells handled (list/dict etc.)
    before_dedup = len(inter_raw)
    inter_raw = inter_raw.drop_duplicates(
        subset=[args.user_col, args.item_col, args.rating_col, args.time_col]
    ).reset_index(drop=True)
    if len(inter_raw) != before_dedup:
        print(f"Dedup interactions: {before_dedup} -> {len(inter_raw)}")
    item_raw = read_jsonl(str(meta_path))

    # standardize IDs
    inter = inter_raw.copy()
    inter["user_id"] = inter[args.user_col]
    inter["item_id"] = ensure_item_id(inter, args.item_col)
    inter["rating"] = (
        inter[args.rating_col] if args.rating_col in inter.columns else None
    )
    inter["timestamp"] = (
        inter[args.time_col] if args.time_col in inter.columns else None
    )

    # choose available text columns
    review_cols = [
        c.strip() for c in args.review_text_cols.split(",") if c.strip() in inter.columns
    ]

    # k-core filtering
    inter_f = iterative_kcore(
        inter, args.min_user_inter, args.min_item_inter, "user_id", "item_id"
    )
    print(f"Iter-kcore filtered interactions: {len(inter)} -> {len(inter_f)}")

    # ------------------------------------------------------------------
    # Item dataframe & selectable text cols
    # IMPORTANT CHANGE: Only keep items that appear in the filtered reviews
    # ------------------------------------------------------------------
    items = item_raw.copy()
    items["item_id"] = ensure_item_id(items, args.item_col)
    item_cols = [
        c.strip() for c in args.item_text_cols.split(",") if c.strip() in items.columns
    ]

    # Keep only items present in inter_f (post k-core)
    reviewed_item_ids = set(inter_f["item_id"].dropna().unique().tolist())
    if len(reviewed_item_ids) == 0:
        print("Warning: no items found in interactions after filtering; .item will be empty.")
    items = items[items["item_id"].isin(reviewed_item_ids)].copy()

    # build lookup for item rows (now guaranteed subset of reviewed items)
    item_lookup_cols = ["item_id"] + item_cols
    item_map = (
        items[item_lookup_cols]
        .drop_duplicates("item_id")
        .set_index("item_id")
        .to_dict(orient="index")
    )

    # load ST model only if needed
    st_model = None
    if args.write_inter_emb or args.write_item_emb:
        st_model = SentenceTransformer(args.st_model)

    # ----- per-interaction fused text + embeddings
    if args.write_inter_emb:
        fused_texts = []
        for _, r in tqdm(inter_f.iterrows(), total=len(inter_f), desc="Fusing inter texts"):
            it = item_map.get(r["item_id"])  # may be None if item meta missing
            fused = build_fused_text(
                inter_row=r,
                item_row=it,
                tpl=args.template,
                review_cols=review_cols,
                item_cols=item_cols,
            )
            fused_texts.append(fused)
        vecs = encode_batches(st_model, fused_texts, batch_size=args.batch_size)
        inter_f["text_emb"] = [vec_to_float_seq(v) for v in vecs]

    # ----- per-item aggregated fused text + embeddings
    # Start from *only* items present in inter_f
    item_out = pd.DataFrame({"item_id": sorted(reviewed_item_ids)})

    if args.write_item_emb or args.store_raw_item_text:
        # aggregate review texts per item (already only from inter_f)
        rev_keep = inter_f[["item_id"] + review_cols].copy()

        def concat_nonempty(series: pd.Series) -> str:
            vals = [str(x) for x in series.dropna() if str(x).strip()]
            return " || ".join(vals[:10])  # limit to 10 snippets

        agg = (
            rev_keep.groupby("item_id").agg({c: concat_nonempty for c in review_cols})
            if review_cols
            else pd.DataFrame()
        )
        meta = items.set_index("item_id")[item_cols] if item_cols else pd.DataFrame()

        fused_item_texts = []
        out_item_ids = []
        for iid in item_out["item_id"].values:
            rv = agg.loc[iid].to_dict() if (len(agg) and iid in agg.index) else {c: "" for c in review_cols}
            iv = meta.loc[iid].to_dict() if (len(meta.index) and iid in meta.index) else {c: "" for c in item_cols}
            pseudo_inter = {c: rv.get(c, "") for c in review_cols}
            fused = build_fused_text(
                inter_row=pseudo_inter,
                item_row=iv,
                tpl=args.template,
                review_cols=review_cols,
                item_cols=item_cols,
            )
            fused_item_texts.append(fused)
            out_item_ids.append(iid)

        item_out = pd.DataFrame({"item_id": out_item_ids, "text_raw": fused_item_texts})

        if args.write_item_emb:
            ivecs = encode_batches(st_model, fused_item_texts, batch_size=args.batch_size)
            item_out["text_emb"] = [vec_to_float_seq(v) for v in ivecs]

    # ----- Save atomic files
    save_inter(prefix, inter_f, write_emb=args.write_inter_emb, emb_col="text_emb")

    if args.write_item_emb or args.store_raw_item_text:
        save_item(
            prefix,
            item_out,
            write_emb=args.write_item_emb,
            emb_col="text_emb",
            store_raw=args.store_raw_item_text,
        )

    print("\nHow to use in RecBole:")
    print(f"  data_path: {args.out_dir}")
    print(f"  dataset:   {args.data}")
    print("YAML tips:")
    print("  USER_ID_FIELD: user_id")
    print("  ITEM_ID_FIELD: item_id")
    print("  RATING_FIELD:  rating")
    print("  TIME_FIELD:    timestamp")
    print(
        "  load_col:\n    inter: [user_id, item_id, rating, timestamp, text_emb]\n    item:  [item_id, text_raw, text_emb]"
    )
    print("  # field_separator: '\t', seq_separator: ' '  (defaults in RecBole)")
    print("Done.")


if __name__ == "__main__":
    main()
