"""Upload validation, text extraction, indexing, and analysis for /process_document_ocr."""

import os
import tempfile

from flask import abort, jsonify, request, session

from document_security import DocumentRejected
from web_security import require_text

ALLOWED_EXTENSIONS_OCR = {"png", "jpg", "jpeg", "txt", "pdf", "docx"}


def allowed_file(filename, allowed_extensions=ALLOWED_EXTENSIONS_OCR):
    """Return True if `filename` has an extension in `allowed_extensions`."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions


def process_document_upload(
    *,
    llm_ocr,
    get_chat_model,
    tracing_status,
    ingest_text_to_vector_store,
    validate_upload,
    reserve_ai_request,
    quota_exceeded_response,
    prompt_template,
    upload_folder,
    logger,
):
    """Handle POST /process_document_ocr for both `index_only` and LLM report modes."""
    if llm_ocr is None:
        return jsonify({"error": "OCR processing requires optional OCR dependencies such as pytesseract."}), 503
    analysis_mode = request.form.get("analysis_mode", "report")
    index_only = analysis_mode == "index_only"
    llm = None if index_only else get_chat_model()
    if not index_only and llm is None:
        return jsonify({"error": "Document analysis requires an LLM provider to be configured."}), 503

    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files["file"]
    add_to_knowledge_base = index_only or request.form.get("add_to_knowledge_base", "").lower() in {"1", "true", "yes", "on"}

    require_text(file.filename, limit=200)
    user_instructions = require_text(request.form.get("user_instructions", ""), limit=2000, allow_empty=True)
    question = require_text(request.form.get("question", ""), limit=2000, allow_empty=True)
    if not index_only and analysis_mode not in llm_ocr.DOCUMENT_ANALYSIS_MODES:
        abort(400, description="invalid_input")
    if tracing_status()["enabled"]:
        return jsonify({"error": "document_tracing_disabled"}), 403

    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400
    if not allowed_file(file.filename, ALLOWED_EXTENSIONS_OCR):
        return jsonify({"error": "File type not allowed for OCR"}), 400

    # The name is only a label and the temp file gets a random one, so it needs no sanitising
    # beyond dropping any path. secure_filename would drop Hangul and leave "txt".
    filename = os.path.basename(file.filename.replace("\\", "/"))
    extension = filename.rsplit(".", 1)[1].lower()
    try:
        validate_upload(file, extension)
    except DocumentRejected:
        return jsonify({"error": "document_rejected"}), 422

    temp_file_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, dir=upload_folder, suffix="." + extension) as temp_file:
            temp_file_path = temp_file.name
            file.save(temp_file)

        if index_only:
            extraction, status_code = llm_ocr.extract_text_from_document(temp_file_path, extension, logger)
            if status_code != 200:
                return jsonify(extraction), status_code
            extracted_text = extraction.get("text", "")
            if not extracted_text.strip():
                return jsonify({"error": "Could not extract text from the document, or the document is empty/non-textual."}), 400
            kb_result = ingest_text_to_vector_store(
                text=extracted_text,
                source_name=filename,
                metadata={"analysis_mode": "index_only", "uploaded_via": "document_workspace"},
                user_id=session["user_id"],
            )
            return jsonify({
                "analysis_mode": "index_only",
                "extracted_text_length": len(extracted_text),
                "knowledge_base": kb_result,
            }), 200

        result_dict, status_code = llm_ocr.analyze_document(
            file_path=temp_file_path,
            file_extension=extension,
            user_instructions=user_instructions,
            llm=llm,
            prompt_template=prompt_template,
            logger=logger,
            analysis_mode=analysis_mode,
            question=question,
            include_extracted_text=add_to_knowledge_base,
            quota_reserver=reserve_ai_request,
        )
        if status_code == 429 and result_dict.get("error") == "daily_ai_quota_exceeded":
            return quota_exceeded_response(result_dict["quota_result"])
        if status_code == 200 and add_to_knowledge_base:
            result_dict["knowledge_base"] = ingest_text_to_vector_store(
                text=result_dict.pop("extracted_text", ""),
                source_name=filename,
                metadata={"analysis_mode": analysis_mode, "uploaded_via": "document_workspace"},
                user_id=session["user_id"],
            )
        return jsonify(result_dict), status_code
    except Exception as exc:
        logger.error("Document processing failed (%s)", type(exc).__name__)
        return jsonify({"error": "document_processing_failed"}), 500
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception as exc_clean:
                logger.error("Error cleaning up temp file %s: %s", temp_file_path, exc_clean)
