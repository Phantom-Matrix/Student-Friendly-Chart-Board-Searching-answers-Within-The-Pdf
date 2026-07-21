from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os, time, threading, webbrowser, re
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

pdf_dbs = {}
ALLOWED = {'.pdf'}

def allowed_file(name):
    return os.path.splitext(name)[1].lower() in ALLOWED

def sent_split(text):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]

def build_db(path, embed):
    try:
        pages = PyPDFLoader(path).load()
        splitter = CharacterTextSplitter(chunk_size=900, chunk_overlap=120)
        docs = splitter.split_documents(pages)
        docs = [d for d in docs if d.page_content.strip()]
        if not docs: return None
        return FAISS.from_documents(docs, embed)
    except:
        return None

def rank_sentences(query, docs, top=12):
    qset = set(re.findall(r"\w+", query.lower()))
    ranked = []
    for text in docs:
        for s in sent_split(text):
            words = set(re.findall(r"\w+", s.lower()))
            if not words: continue
            overlap = len(qset & words) / (len(qset) + 1e-8)
            score = overlap
            if score > 0.15:
                ranked.append((score, s))
    ranked.sort(key=lambda x: x[0], reverse=True)
    out = []
    for _, s in ranked:
        if s not in out:
            out.append(s)
        if len(out) >= top: break
    return out

def ensure_min_lines(lines, docs, minl=5):
    if len(lines) >= minl: return lines[:minl]
    extra = []
    for d in docs:
        for s in sent_split(d):
            if s not in lines:
                extra.append(s)
    return (lines + extra)[:minl]

def load_existing():
    embed = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    for f in os.listdir(app.config['UPLOAD_FOLDER']):
        if allowed_file(f):
            path = os.path.join(app.config['UPLOAD_FOLDER'], f)
            db = build_db(path, embed)
            if db:
                pdf_dbs[f] = db
                print("Loaded:", f)
            else:
                print("Skipped:", f)

def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000")

@app.route("/")
def home():
    files = sorted([f for f in os.listdir("uploads") if allowed_file(f)])
    return render_template("index.html", files=files)

@app.route("/upload", methods=["POST"])
def upload():
    if "pdfs" not in request.files:
        return jsonify({"ok": False})
    embed = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    saved, skipped = [], []
    for f in request.files.getlist("pdfs"):
        if not allowed_file(f.filename):
            skipped.append(f.filename)
            continue
        name = secure_filename(f.filename)
        path = os.path.join("uploads", name)
        f.save(path)
        db = build_db(path, embed)
        if db:
            pdf_dbs[name] = db
            saved.append(name)
        else:
            skipped.append(name)
    all_files = sorted([f for f in os.listdir("uploads") if allowed_file(f)])
    return jsonify({"ok": True, "saved": saved, "skipped": skipped, "files": all_files})

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    q = (data.get("question") or "").strip()
    selected = data.get("selected_pdfs") or []
    if not q: return jsonify({"ok": False, "msg": "No question"})
    if not selected: return jsonify({"ok": False, "msg": "Pick PDFs"})

    start = time.time()
    answers = []

    for fname in selected:
        db = pdf_dbs.get(fname)
        if not db: continue
        retr = db.as_retriever(search_kwargs={"k": 8})
        docs = retr.get_relevant_documents(q)
        if not docs: continue
        texts = [d.page_content for d in docs]
        ranked = rank_sentences(q, texts)
        final = ensure_min_lines(ranked, texts)
        answers.append({"pdf": fname, "answer": " ".join(final)})

    return jsonify({"ok": True, "answers": answers, "time": round(time.time()-start, 2)})

if __name__ == "__main__":
    load_existing()
    threading.Timer(1.2, open_browser).start()
    print("✅ Server starting… Opening browser…")
    app.run(debug=True)
