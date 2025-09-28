# app.py
# Product-style Streamlit UI for eConsultation (Admin + Individual)
# - Mock ML included; switch to real ML by setting USE_ML_API=True and ML_API_URL
# - Designed to match the spec: drag/drop upload, Analyze button, Remove file,
#   word cloud with (count), translation, summarization, sentiment buckets, exports (CSV/JSON/PDF),
#   real-time comment passing (polling), admin filtering & drill-down.

import os
import io
import uuid
import time
import json
import tempfile
from datetime import datetime, timedelta
from collections import Counter, defaultdict

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from fpdf import FPDF
from PIL import Image, UnidentifiedImageError

# ---------------- CONFIG ----------------
USE_ML_API = True
ML_API_URL = "http://localhost:8000/analyze"  # if USE_ML_API True, calls will be sent here
API_KEY = "my-secret-key-IOTA-7818"  
# ----------------------------------------

st.set_page_config(page_title="MCA eConsultation — AI Portal", layout="wide", page_icon="🗳️")

# sentiment buckets mapping
BUCKETS = [
    ("very_positive", 0.70, 1.0, "😄", "#006400"),  # dark green
    ("positive", 0.20, 0.69, "🙂", "#7CFC00"),      # light green
    ("neutral", -0.19, 0.19, "😐", "#FFD700"),     # yellow
    ("negative", -0.69, -0.20, "🙁", "#FFA500"),   # orange
    ("very_negative", -1.0, -0.70, "😠", "#FF0000")# red
]

def sentiment_bucket(score):
    for name, lo, hi, emoji, color in BUCKETS:
        if lo <= score <= hi:
            return name, emoji, color
    return "neutral", "😐", "#FFD700"

# ---------- Utilities ----------
def load_logo_safe(path="assets/logo.png", width=180):
    if not os.path.exists(path):
        return None
    try:
        img = Image.open(path)
        img.verify()
        img = Image.open(path).convert("RGBA")
        return img
    except Exception:
        return None

def generate_pdf_bytes(df, title="Analysis Report"):
    # Simple PDF generator, writes header and table rows (safe for demo)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 10, title, ln=True, align="C")
    pdf.ln(5)

    # summary stats
    try:
        total = len(df)
    except:
        total = 0
    pdf.set_font("Arial", size=11)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.cell(0, 8, f"Total items: {total}", ln=True)
    pdf.ln(5)

    # table header
    pdf.set_font("Arial", "B", 10)
    cols = ["id", "original", "translated", "summary", "sentiment_bucket", "confidence", "keywords"]
    col_w = [25, 55, 55, 55, 30, 30, 50]
    # adjust column widths to page width if needed (we use simple formatting)
    for c in cols:
        pdf.cell(30, 8, c[:15], border=1)
    pdf.ln()

    pdf.set_font("Arial", size=9)
    # write rows (limit to reasonable number)
    for i, row in df.iterrows():
        if i >= 200:
            pdf.cell(0, 8, f"... truncated (only first 200 rows included)", ln=True)
            break
        # Use safe extracts
        pdf.multi_cell(0, 6, txt=f"{row.get('id','')}: {str(row.get('original',''))[:200]}", border=1)
    # return bytes
    buf = io.BytesIO()
    pdf.output(buf)
    return buf.getvalue()

# ---------------- Mock ML logic (replace with real ML API calls) ----------------
NEG_WORDS = {"not","no","never","bad","worse","terrible","problem","concern","issue","against","oppose"}
POS_WORDS = {"good","great","support","positive","helpful","benefit","agree","excellent","improve"}

def mock_analyze_text(id_, text):
    # naive language detection: if non-ascii characters -> assume non-english language tag
    language = "en" if all(ord(c) < 128 for c in text) else "hi"  # simple
    # sentiment score: +0.6 for presence of pos words; -0.7 for neg words found
    t_lower = text.lower()
    neg = any(w in t_lower for w in NEG_WORDS)
    pos = any(w in t_lower for w in POS_WORDS)
    if neg and not pos:
        score = -0.8
    elif pos and not neg:
        score = 0.75
    elif pos and neg:
        score = 0.0
    else:
        score = 0.0
    bucket, emoji, color = sentiment_bucket(score)
    # summary: first sentence or truncated
    summary = text.strip().split(".")[0][:250] + ("..." if len(text) > 250 else "")
    # translated: if non-english, just prefix for demo
    translated = text if language == "en" else f"[Translated to English] {text[:300]}"
    # keywords: naive top words by frequency excluding stopwords
    words = [w.strip(".,;:!?'\"()") for w in t_lower.split() if len(w) > 3]
    freq = Counter(words)
    keywords = [w for w, _ in freq.most_common(5)]
    confidence = round(0.6 + abs(score) * 0.35, 2)
    return {
        "id": id_,
        "original": text,
        "translated": translated,
        "summary": summary,
        "sentiment_score": score,
        "sentiment_bucket": bucket,
        "emoji": emoji,
        "color": color,
        "confidence": confidence,
        "keywords": keywords,
        "language": language,
        "timestamp": datetime.now().isoformat()
    }

# mock batch analyze
def mock_analyze_batch(items):
    out = []
    for x in items:
        out.append(mock_analyze_text(x["id"], x["text"]))
    return out

# --------------- storage for demo (in-memory) -----------------
# In product, this is replaced by DB and backend. For UI testing we hold data here.
if "uploads" not in st.session_state:
    st.session_state["uploads"] = {}  # upload_id -> metadata
if "comments" not in st.session_state:
    st.session_state["comments"] = {}  # comment_id -> analysis record
if "drafts" not in st.session_state:
    st.session_state["drafts"] = {}    # draft_id -> title

# ------------------ helpers to integrate ML API (toggle USE_ML_API) ------------------
import requests
def call_ml_single(id_, text):
    if not USE_ML_API:
        return mock_analyze_text(id_, text)
    # call real model endpoint
    headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
    try:
        resp = requests.post(ML_API_URL, json={"id": id_, "text": text, "metadata": {}}, headers=headers, timeout=25)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"ML API error: {e}")
        return mock_analyze_text(id_, text)

def call_ml_batch(list_items):
    if not USE_ML_API:
        return mock_analyze_batch(list_items)
    headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
    try:
        # expecting /analyze_batch endpoint
        batch_url = ML_API_URL.rstrip("/") + "/batch"
        resp = requests.post(batch_url, json=list_items, headers=headers, timeout=120)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"ML batch API error: {e}")
        return mock_analyze_batch(list_items)

# ------------------ File parsing ------------------
import PyPDF2
import zipfile

def parse_uploaded_file(uploaded_file):
    """
    Return list of dicts: [{'id': id, 'text': text, 'metadata': {...}}, ...]
    """
    name = uploaded_file.name.lower()
    records = []
    try:
        if name.endswith(".csv"):
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file)
            text_col = None
            for c in df.columns:
                if c.lower() in ("text","comment","body","message"):
                    text_col = c
                    break
            if text_col is None:
                text_col = df.columns[0]  # fallback
            for i, row in df.iterrows():
                txt = str(row[text_col])
                rec_id = str(uuid.uuid4())
                records.append({"id": rec_id, "text": txt, "metadata": {"row_index": int(i)}})
        elif name.endswith(".xlsx") or name.endswith(".xls"):
            uploaded_file.seek(0)
            df = pd.read_excel(uploaded_file)
            text_col = None
            for c in df.columns:
                if c.lower() in ("text","comment","body","message"):
                    text_col = c
                    break
            if text_col is None:
                text_col = df.columns[0]
            for i, row in df.iterrows():
                txt = str(row[text_col])
                rec_id = str(uuid.uuid4())
                records.append({"id": rec_id, "text": txt, "metadata": {"row_index": int(i)}})
        elif name.endswith(".json"):
            uploaded_file.seek(0)
            data = json.load(uploaded_file)
            # data expected as list or dict
            if isinstance(data, dict):
                # look for top-level list in values
                found = False
                for v in data.values():
                    if isinstance(v, list):
                        for item in v:
                            txt = item.get("text") or item.get("comment") or json.dumps(item)
                            rec_id = str(uuid.uuid4())
                            records.append({"id": rec_id, "text": txt, "metadata": {}})
                            found = True
                        if found: break
                if not found:
                    # treat entire object as one comment
                    records.append({"id": str(uuid.uuid4()), "text": json.dumps(data), "metadata": {}})
            elif isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        txt = item.get("text") or item.get("comment") or json.dumps(item)
                    else:
                        txt = str(item)
                    rec_id = str(uuid.uuid4())
                    records.append({"id": rec_id, "text": txt, "metadata": {}})
        elif name.endswith(".pdf"):
            # extract text per page
            uploaded_file.seek(0)
            reader = PyPDF2.PdfReader(uploaded_file)
            for p, page in enumerate(reader.pages):
                txt = page.extract_text() or ""
                if txt.strip():
                    rec_id = str(uuid.uuid4())
                    records.append({"id": rec_id, "text": txt, "metadata": {"page": p+1}})
        elif name.endswith(".zip"):
            uploaded_file.seek(0)
            z = zipfile.ZipFile(uploaded_file)
            for fn in z.namelist():
                if fn.lower().endswith((".csv",".json",".txt",".pdf",".xlsx")):
                    with z.open(fn) as f:
                        # recursively parse small files
                        sub = io.BytesIO(f.read())
                        sub.name = fn
                        # call parse recursively (simple approach)
                        sub_records = parse_uploaded_file(sub)
                        records.extend(sub_records)
        else:
            # unknown: read raw text
            uploaded_file.seek(0)
            txt = uploaded_file.read().decode(errors="ignore")
            records.append({"id": str(uuid.uuid4()), "text": txt, "metadata": {}})
    except Exception as e:
        st.error(f"Failed parse file: {e}")
    return records

# ------------------ App UI ------------------
logo = load_logo_safe()
with st.sidebar:
    if logo:
        st.image(logo, width=180)
    else:
        st.markdown("## MCA eConsultation\nAI Portal")
    st.markdown("---")
    mode = st.radio("Mode", ("Individual (Stakeholder)","Admin (MCA Officer)"))

# Session initialization
if "admin_logged" not in st.session_state:
    st.session_state["admin_logged"] = False
if "admin_user" not in st.session_state:
    st.session_state["admin_user"] = None
if "current_upload_id" not in st.session_state:
    st.session_state["current_upload_id"] = None
if "last_poll" not in st.session_state:
    st.session_state["last_poll"] = datetime.utcnow() - timedelta(seconds=30)

# -------- Admin Mode ----------
if mode.startswith("Admin"):
    st.header("Admin Portal — MCA Officers")
    if not st.session_state["admin_logged"]:
        cols = st.columns([1,1,1])
        with cols[1]:
            st.subheader("Admin Login")
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            if st.button("Login"):
                # placeholder credentials (replace with SSO in prod)
                if username.strip().lower() in ("admin","mca") and password.strip() == "admin123":
                    st.session_state["admin_logged"] = True
                    st.session_state["admin_user"] = username
                    st.success("Logged in")
                else:
                    st.error("Invalid credentials")
        st.stop()

    st.sidebar.markdown(f"**Logged in as:** {st.session_state['admin_user']}")
    st.markdown("### Upload & Analyze")
    # Upload card
    uploaded_file = st.file_uploader(
        "Drag & drop or select a file (CSV, XLSX, JSON, PDF, ZIP)",
        type=["csv","xlsx","json","pdf","zip"],
        accept_multiple_files=False,
        help="Accepted: csv, xlsx, json, pdf, zip (zip may contain multiple files)."
    )

    # If a new upload, parse and create upload record
    if uploaded_file is not None:
        st.session_state["current_upload_name"] = uploaded_file.name
        st.session_state["current_upload_bytes"] = uploaded_file.getvalue()
        st.success(f"File staged: {uploaded_file.name} ({round(len(st.session_state['current_upload_bytes'])/1024,1)} KB)")
        # Preview small part
        try:
            st.markdown("**Preview / first records**")
            if uploaded_file.name.lower().endswith(".csv"):
                uploaded_file.seek(0)
                df = pd.read_csv(io.BytesIO(st.session_state["current_upload_bytes"]))
                st.dataframe(df.head(5))
            elif uploaded_file.name.lower().endswith((".xlsx",".xls")):
                uploaded_file.seek(0)
                df = pd.read_excel(io.BytesIO(st.session_state["current_upload_bytes"]))
                st.dataframe(df.head(5))
            elif uploaded_file.name.lower().endswith(".json"):
                try:
                    loaded = json.loads(st.session_state["current_upload_bytes"])
                    st.write("JSON preview (top element):")
                    st.json(loaded if isinstance(loaded, dict) else (loaded[:5] if isinstance(loaded, list) else str(loaded)[:1000]))
                except Exception:
                    st.write("Cannot preview JSON.")
            elif uploaded_file.name.lower().endswith(".pdf"):
                st.info("PDF uploaded — preview not shown here. Will be parsed during ANALYZE.")
            elif uploaded_file.name.lower().endswith(".zip"):
                st.info("ZIP uploaded — contents will be parsed during ANALYZE.")
        except Exception as e:
            st.warning(f"Preview failed: {e}")

        # Remove file
        if st.button("Remove File"):
            st.session_state.pop("current_upload_bytes", None)
            st.session_state.pop("current_upload_name", None)
            st.success("File removed")
            st.experimental_rerun()

    # Analyze button (enabled only if file staged)
    analyze_disabled = "current_upload_bytes" not in st.session_state
    if st.button("Analyze (start processing)", disabled=analyze_disabled):
        if analyze_disabled:
            st.warning("Please upload a file first.")
        else:
            # parse file, create upload_id and store records
            b = st.session_state["current_upload_bytes"]
            tmp = io.BytesIO(b)
            tmp.name = st.session_state["current_upload_name"]
            records = parse_uploaded_file(tmp)
            upload_id = str(uuid.uuid4())
            st.session_state["uploads"][upload_id] = {
                "id": upload_id,
                "filename": tmp.name,
                "num_records": len(records),
                "uploaded_at": datetime.utcnow().isoformat(),
                "uploader": st.session_state.get("admin_user","admin")
            }
            st.session_state["current_upload_id"] = upload_id
            # enqueue & process synchronously (for demo) - for product use async workers
            st.info(f"Parsed {len(records)} records, starting analysis (demo sync).")
            batch = [{"id": r["id"], "text": r["text"], "metadata": r.get("metadata",{})} for r in records]
            results = call_ml_batch(batch)
            # store results in session_state comments
            for res in results:
                cid = res["id"]
                st.session_state["comments"][cid] = res
                # add mapping to upload
            st.success(f"Analysis complete. Upload id: {upload_id}. {len(results)} comments processed.")
            st.experimental_rerun()

    st.markdown("---")
    st.header("Analysis Dashboard")
    # If no uploads processed yet, inform user
    if len(st.session_state["comments"]) == 0:
        st.info("No analyzed comments yet. Upload and Analyze to see dashboard.")
        # show a small recent live-simulated feed area (for demo)
        st.markdown("**Real-time test input** (submit on Individual page to see it appear here).")
    else:
        # Build DataFrame from comments
        df = pd.DataFrame(list(st.session_state["comments"].values()))
        # allow filters
        with st.expander("Filters & Segmentation", expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            draft_filter = c1.selectbox("Draft (demo)", options=["All"] + list({st.session_state["uploads"][k]["filename"] for k in st.session_state["uploads"]}))
            lang_filter = c2.selectbox("Language", options=["All"] + sorted(df["language"].unique().tolist()))
            stakeholder_filter = c3.selectbox("Stakeholder type (demo)", options=["All","Citizen","Company","Gov"])
            sent_options = ["All","very_positive","positive","neutral","negative","very_negative"]
            sentiment_filter = c4.selectbox("Sentiment bucket", options=sent_options)
            # confidence slider
            conf_min, conf_max = st.slider("Confidence % range", 0, 100, (0,100))
            conf_min = conf_min / 100.0
            conf_max = conf_max / 100.0

        # apply filters
        filt = df.copy()
        if sentiment_filter != "All":
            filt = filt[filt["sentiment_bucket"] == sentiment_filter]
        if lang_filter != "All":
            filt = filt[filt["language"] == lang_filter]
        # confidence filter
        filt = filt[(filt["confidence"] >= conf_min) & (filt["confidence"] <= conf_max)]

        # KPI cards
        total = len(df)
        total_shown = len(filt)
        pos_count = (df["sentiment_bucket"].isin(["very_positive","positive"])).sum()
        neg_count = (df["sentiment_bucket"].isin(["very_negative","negative"])).sum()
        neutral_count = (df["sentiment_bucket"]=="neutral").sum()
        k1,k2,k3,k4 = st.columns(4)
        k1.metric("Total comments", total)
        k2.metric("Positive", f"{pos_count} ({pos_count/total*100:.1f}%)" if total else "0")
        k3.metric("Negative", f"{neg_count} ({neg_count/total*100:.1f}%)" if total else "0")
        k4.metric("Neutral", f"{neutral_count} ({neutral_count/total*100:.1f}%)" if total else "0")

        st.markdown("### Sentiment Distribution")
        # prepare counts for buckets with ordered labels and colors
        bucket_labels = []
        bucket_vals = []
        bucket_colors = []
        bucket_emojis = []
        for name, lo, hi, emoji, color in BUCKETS:
            cnt = (df["sentiment_bucket"] == name).sum()
            bucket_labels.append(f"{emoji} {name} ({cnt})")
            bucket_vals.append(cnt)
            bucket_colors.append(color)
            bucket_emojis.append(emoji)
        fig = px.pie(names=bucket_labels, values=bucket_vals, color_discrete_sequence=bucket_colors)
        st.plotly_chart(fig, use_container_width=True)

        # Volume chart (mock)
        st.markdown("### Volume over time (mock)")
        # create mock time series by grouping timestamps
        try:
            times = pd.to_datetime(df["timestamp"])
            bydate = pd.DataFrame({"date": times.dt.date, "sent": df["sentiment_bucket"]})
            agg = bydate.groupby(["date","sent"]).size().reset_index(name="count")
            if not agg.empty:
                pivot = agg.pivot(index="date", columns="sent", values="count").fillna(0)
                st.line_chart(pivot)
            else:
                st.info("Not enough timestamp info for time series.")
        except Exception:
            st.info("Time-series preview not available.")

        # Word cloud + word counts
        st.markdown("### Word Cloud & Keywords")
        all_keywords = []
        for k in df["keywords"].dropna():
            if isinstance(k, (list,tuple)):
                all_keywords.extend(k)
            elif isinstance(k, str):
                try:
                    parsed = json.loads(k)
                    if isinstance(parsed, list):
                        all_keywords.extend(parsed)
                    else:
                        # split
                        all_keywords.extend(k.split())
                except:
                    all_keywords.extend(k.split())
        wc_text = " ".join(all_keywords) if all_keywords else "no-data"
        wc = WordCloud(width=800, height=300, background_color="white").generate(wc_text)
        st.image(wc.to_array(), use_column_width=True)
        # word counts list
        wc_counts = Counter(all_keywords)
        if wc_counts:
            st.markdown("**Word counts (click to filter)**")
            cols = st.columns(4)
            i = 0
            for word, count in wc_counts.most_common(40):
                col = cols[i % 4]
                if col.button(f"{word} ({count})"):
                    # filter on word
                    st.session_state["filter_word"] = word
                    st.experimental_rerun()
                i += 1
            if "filter_word" in st.session_state:
                st.info(f"Filtered by word: {st.session_state['filter_word']}")
                filt = filt[filt["keywords"].apply(lambda arr: st.session_state['filter_word'] in (arr if isinstance(arr,list) else str(arr)))]
        else:
            st.info("No keywords extracted yet.")

        st.markdown("### Comments (filtered view)")
        # show table (selectable)
        show_cols = ["id","original","translated","summary","sentiment_bucket","emoji","confidence","keywords"]
        if not filt.empty:
            st.dataframe(filt[show_cols].rename(columns={"sentiment_bucket":"sentiment"}))
            # allow selecting a comment id to view detail
            cid = st.text_input("Enter comment id to view details (or leave blank to pick first shown):")
            if cid.strip() == "" and not filt.empty:
                row = filt.iloc[0]
            elif cid.strip() != "":
                sel = filt[filt["id"]==cid.strip()]
                if sel.empty:
                    st.warning("ID not found in current filter; showing first row.")
                    row = filt.iloc[0]
                else:
                    row = sel.iloc[0]
            else:
                row = None
            if row is not None:
                with st.expander("Comment detail", expanded=True):
                    st.markdown(f"**ID:** {row['id']}")
                    st.markdown("**Original:**")
                    st.write(row["original"])
                    if st.button("Translate (Admin)"):
                        res = call_ml_single(row["id"], row["original"])
                        # update stored comment and UI
                        st.session_state["comments"][row["id"]] = res
                        st.success("Translated and updated.")
                    if st.button("Summarize (Admin)"):
                        res = call_ml_single(row["id"], row["original"])
                        st.session_state["comments"][row["id"]] = res
                        st.success("Summary updated.")
                    st.markdown(f"**Translated:** {row.get('translated','')}")
                    st.markdown(f"**Summary:** {row.get('summary','')}")
                    st.markdown(f"**Sentiment:** {row.get('emoji','')} {row.get('sentiment_bucket','')}  (confidence {row.get('confidence',0):.2f})")
                    st.markdown(f"**Keywords:** {', '.join(row.get('keywords',[])) if isinstance(row.get('keywords',[]), list) else row.get('keywords','')}")
                    # review action
                    if st.button("Mark as Reviewed"):
                        st.session_state["comments"][row["id"]]["reviewed_by"] = st.session_state.get("admin_user","admin")
                        st.session_state["comments"][row["id"]]["reviewed_at"] = datetime.utcnow().isoformat()
                        st.success("Marked reviewed.")

        else:
            st.info("No comments match filter.")

        st.markdown("---")
        st.markdown("### Export / Reports")
        scope = st.selectbox("Export scope", ["All comments", "Filtered comments (current view)"])
        # pick df to export
        export_df = filt if scope.startswith("Filtered") else df
        if st.button("Download CSV"):
            csv_bytes = export_df.to_csv(index=False).encode("utf-8")
            st.download_button("Click to download CSV", data=csv_bytes, file_name="econsultation_export.csv", mime="text/csv")
        if st.button("Download JSON"):
            json_bytes = export_df.to_json(orient="records", force_ascii=False).encode("utf-8")
            st.download_button("Click to download JSON", data=json_bytes, file_name="econsultation_export.json", mime="application/json")
        if st.button("Download PDF (first 200 rows)"):
            pdf_bytes = generate_pdf_bytes(export_df)
            st.download_button("Click to download PDF", data=pdf_bytes, file_name="econsultation_export.pdf", mime="application/pdf")

# ------------------ Individual mode ------------------
else:
    st.header("Stakeholder / Individual Submission")
    st.markdown("Enter your comment below. You will get immediate analysis (translation, summary, sentiment, keywords).")
    with st.form("submit_form"):
        lang_hint = st.text_input("Language (optional) — leave blank for auto-detect", value="")
        comment_text = st.text_area("Your comment", height=200, help="Write in any language; system will translate to English for analysis.")
        submit = st.form_submit_button("Submit comment")
    if submit:
        if not comment_text.strip():
            st.error("Please enter a comment.")
        else:
            # create comment id and analyze (call ML)
            cid = str(uuid.uuid4())
            st.info("Processing your comment...")
            res = call_ml_single(cid, comment_text)
            # store in session comments (simulate real-time)
            st.session_state["comments"][cid] = res
            st.success("Processed — here is the analysis (you can download receipt).")
            # show analysis
            st.markdown("**Original:**")
            st.write(res["original"])
            st.markdown("**Translated (English):**")
            st.write(res["translated"])
            st.markdown("**Summary:**")
            st.write(res["summary"])
            st.markdown("**Sentiment:**")
            st.write(f"{res['emoji']} {res['sentiment_bucket']} (confidence {res['confidence']*100:.0f}%)")
            st.markdown("**Keywords:**")
            st.write(", ".join(res["keywords"]))
            # download receipt as JSON
            receipt = json.dumps(res, ensure_ascii=False, indent=2).encode("utf-8")
            st.download_button("Download receipt (JSON)", data=receipt, file_name=f"receipt_{cid}.json", mime="application/json")
            # quick note: admin will see this comment via real-time feed

# ------------------ Footer / notes ------------------
st.sidebar.markdown("---")
st.sidebar.markdown("Built for SIH — mock ML included. To integrate real ML server:")
st.sidebar.markdown("- Set `USE_ML_API = True` and configure `ML_API_URL` and `API_KEY` in top of app.py")
st.sidebar.markdown("- Ensure your ML exposes `/analyze` (single) and `/analyze/batch` or modify `call_ml_batch` accordingly")
