# 10 — Vision and multimodal RAG

## Learning outcomes

- Identify visual content that cannot be represented safely by extracting surrounding text alone.
- Preserve relationships among assets, captions, pages, and source versions.
- Evaluate multimodal retrieval as a separate capability.

## Ingestion choices

Documents may contain diagrams, plots, scanned pages, screenshots, or photographs. Depending on the question, useful representations include OCR text, captions, detected layout regions, table structure, image embeddings, or a combination. Store the original asset through a controlled reference and keep derived descriptions linked to the asset ID and processing version.

Do not treat an automatically generated caption as verified fact. Record the extraction method and confidence where available, and distinguish observed text from inferred interpretation. For charts, retain labels, units, and series relationships; a caption that only describes visual appearance may not preserve the values needed to answer questions.

## Retrieval and answer grounding

The query may be text, an image, or both. Retrieve using the modality-appropriate representation, then return evidence with page or asset location. If the model cannot inspect a retrieved image, do not imply that it did. If OCR is uncertain or a diagram is ambiguous, state the limitation and request a clearer source or human verification.

## Privacy and safety

Apply the same access controls to image assets, thumbnails, OCR output, and generated captions. Images can contain faces, badges, location details, or confidential screens even when filenames appear harmless. Use synthetic or cleared assets in development and evaluation.

## Exercise

Design an asset manifest for a fictional maintenance diagram. Include asset ID, source document/version, page, MIME type, derived OCR/caption references, and access scope. Write two questions that require different visual evidence.
