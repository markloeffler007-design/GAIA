import io
import shutil
import subprocess
from pathlib import Path


def ready_modules(*names):
    import importlib
    try:
        for name in names:
            importlib.import_module(name)
        return True
    except (ImportError, OSError, RuntimeError):
        return False


def inspect_capabilities(config):
    unavailable = {}
    tess = shutil.which("tesseract")
    langs = []
    if tess:
        try:
            result = subprocess.run([tess, "--list-langs"], capture_output=True, timeout=4, text=True)
            langs = result.stdout.splitlines()[1:] if result.returncode == 0 else []
        except (OSError, subprocess.TimeoutExpired):
            pass
    for capability, module, package in (("table_xlsx", "openpyxl", "openpyxl"),
                                         ("pdf", "pymupdf", "PyMuPDF"), ("image", "PIL.Image", "Pillow")):
        if not ready_modules(module):
            unavailable[capability] = f"{package} fehlt oder ist nicht importierbar (pip install '.[documents]')"
    missing_langs = [lang for lang in config.ocr_language.split("+") if lang not in langs]
    ocr_missing = []
    if "image" in unavailable:
        ocr_missing.append("Pillow fehlt oder ist nicht importierbar")
    if not tess:
        ocr_missing.append("Programm tesseract fehlt")
    elif missing_langs:
        ocr_missing.append("Tesseract-Sprachpakete nicht verfügbar: " + ", ".join(missing_langs))
    if ocr_missing:
        unavailable["ocr"] = ", ".join(ocr_missing)
    for capability, setting, filename, modules in (
            ("vision", "vision_dir", "config.json", ("transformers", "torch", "PIL.Image")),
            ("audio", "whisper_dir", "model.bin", ("faster_whisper",))):
        directory = getattr(config, setting)
        missing = []
        if not directory or not Path(directory, filename).is_file():
            missing.append(f"{setting} auf lokale Modellgewichte mit {filename} setzen")
        # Import large ML packages only when weights are configured.
        if not missing and not ready_modules(*modules):
            missing.append(f"{', '.join(modules)} prüfen (pip install '.[{capability}]')")
        if missing:
            unavailable[capability] = ", ".join(missing)
    web_reason = config.search_unavailable_reason()
    if web_reason:
        unavailable.update(web_search=web_reason, web_open=web_reason)
    names = ("text", "table_csv", "table_xlsx", "python", "pdf", "image", "ocr", "vision",
             "audio", "web_search", "web_open")
    return {**{name: name not in unavailable for name in names},
            "model_configured": config.model_ready(), "unavailable": unavailable}


def pdf_text(data, page):
    import pymupdf
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if type(page) is not int or not 1 <= page <= len(doc):
            raise ValueError(f"PDF-Seite außerhalb 1..{len(doc)}")
        text = doc[page-1].get_text().strip()
        if not text:
            raise ValueError("PDF-Seite ohne Textschicht; OCR erforderlich")
        return {"page": page, "pages": len(doc), "text": text}


def load_image(data, suffix, page=1):
    from PIL import Image
    if suffix == ".pdf":
        import pymupdf
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if type(page) is not int or not 1 <= page <= len(doc):
                raise ValueError(f"Ungültige Seite (1..{len(doc)})")
            p = doc[page-1]
            scale = min(2.5, 3600 / max(p.rect.width, p.rect.height))
            pix = p.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    img = Image.open(io.BytesIO(data))
    if img.width * img.height > 25_000_000:
        raise ValueError("Bild überschreitet das Pixellimit")
    from PIL import ImageOps
    return ImageOps.exif_transpose(img).convert("RGB")


def ocr(data, suffix, page, config, timeout):
    image = load_image(data, suffix, page)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    run = subprocess.run(["tesseract", "stdin", "stdout", "-l", config.ocr_language],
                         input=buf.getvalue(), capture_output=True, timeout=timeout)
    if run.returncode:
        raise ValueError("Tesseract: " + run.stderr.decode(errors="replace")[-300:])
    text = run.stdout.decode().strip()
    if not text:
        raise ValueError("OCR hat keinen Text erkannt")
    return {"page": page, "method": "tesseract", "text": text[:8000]}


def image_info(data, suffix, page, xy=None):
    img = load_image(data, suffix, page)
    result = {"page": page, "width": img.width, "height": img.height}
    if xy is not None:
        x, y = xy
        if not (0 <= x < img.width and 0 <= y < img.height):
            raise ValueError("Pixel liegt außerhalb des Bildes")
        result["rgb"] = img.getpixel((x, y))
    else:
        reduced = img.copy()
        reduced.thumbnail((160,160))
        result["frequent_rgb"] = sorted(reduced.getcolors(25600), reverse=True)[:5]
    return result


def visual_question(data, suffix, page, question, config):
    from transformers import BlipForQuestionAnswering, BlipProcessor
    img = load_image(data, suffix, page)
    processor = BlipProcessor.from_pretrained(config.vision_dir, local_files_only=True)
    model = BlipForQuestionAnswering.from_pretrained(config.vision_dir, local_files_only=True)
    inputs = processor(img, question, return_tensors="pt")
    tokens = model.generate(**inputs, max_new_tokens=64)
    answer = processor.decode(tokens[0], skip_special_tokens=True).strip()
    if not answer:
        raise ValueError("Bildmodell lieferte keinen Befund")
    return {"page": page, "observation": answer, "method": "local BLIP VQA"}


def transcribe(data, config, start=0):
    from faster_whisper import WhisperModel
    if not isinstance(start, (int, float)) or not 0 <= start <= 86400:
        raise ValueError("Ungültige Startzeit in Sekunden")
    model = WhisperModel(config.whisper_dir, device="cpu", compute_type="int8",
                         local_files_only=True, cpu_threads=2)
    segments, info = model.transcribe(io.BytesIO(data), beam_size=1, clip_timestamps=[float(start), float(start+90)])
    parts = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
    if not parts:
        raise ValueError("Keine Sprache im Ausschnitt erkannt")
    return {"language": info.language, "duration": info.duration, "segments": parts}
