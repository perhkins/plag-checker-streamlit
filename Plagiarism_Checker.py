import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import requests
import streamlit as st

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args, **_kwargs):
        return False


try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


from plag_algo import (
    analyze_text_against_references,
    compare_texts,
    fetch_reference_from_url,
    fetch_reference_texts,
    fetch_web_reference_texts,
    process_file,
)


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY", "").strip()

CLIENT = OpenAI(api_key=OPENAI_API_KEY) if OpenAI and OPENAI_API_KEY else None
AI_PROVIDER_AVAILABLE = bool(
    CLIENT or OPENROUTER_API_KEY or GROQ_API_KEY or TOGETHER_API_KEY
)

SUPPORTED_FILE_TYPES = {".txt", ".docx", ".pdf"}
REFERENCE_FETCH_LIMIT = 24
DETAILS_COLLAPSED_PREVIEW = 170

EDUREPLICA_LONG_DOC_THRESHOLD = 5500
EDUREPLICA_CHUNK_WORDS = 260
EDUREPLICA_CHUNK_STRIDE = 190
EDUREPLICA_MAX_CHUNKS = 180
EDUREPLICA_CHUNK_SELECTION_LIMIT = 14
EDUREPLICA_MAX_WORDS_PER_SIDE = 5200

EDUREPLICA_STOPWORDS = {
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at",
    "be", "been", "but", "by", "can", "do", "for", "from", "had", "has", "have",
    "if", "in", "into", "is", "it", "its", "more", "most", "no", "not", "of", "on",
    "or", "our", "out", "over", "so", "such", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "to", "too", "under", "up", "was", "we",
    "were", "what", "when", "which", "while", "with", "you", "your",
}


def init_session_state() -> None:
    defaults = {
        "api_references": [],
        "reference_cache_mode": "none",
        "reference_cache_query": "",
        "reference_cache_source_key": "",
        "klarity_status_message": "",
        "klarity_status_level": "info",
        "klarity_input_text": "",
        "klarity_query": "",
        "klarity_upload_signature": "",
        "show_reference_preview": False,
        "analysis_result": None,
        "analysis_note": "",
        "full_text": "",
        "suggestion_cache": {},
        "report_tone": "Professional",
        "rewrite_tone": "Professional",
        "rewrite_input_text": "",
        "rewrite_output": "",
        "edureplica_result": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def set_klarity_status(message: str, level: str = "info") -> None:
    st.session_state.klarity_status_message = (message or "").strip()
    st.session_state.klarity_status_level = level


def show_klarity_status() -> None:
    message = st.session_state.klarity_status_message
    if not message:
        return

    level = st.session_state.klarity_status_level
    if level == "success":
        st.success(message)
    elif level == "warning":
        st.warning(message)
    elif level == "error":
        st.error(message)
    else:
        st.info(message)


def clear_reference_cache_state() -> None:
    st.session_state.api_references = []
    st.session_state.reference_cache_mode = "none"
    st.session_state.reference_cache_query = ""
    st.session_state.reference_cache_source_key = ""


def update_reference_cache_state(mode: str, query: str, source_text: str, references: Sequence[Dict[str, str]]) -> None:
    st.session_state.api_references = list(references)
    st.session_state.reference_cache_mode = mode
    st.session_state.reference_cache_query = query.strip().lower() if mode in {"topic", "url"} else ""
    st.session_state.reference_cache_source_key = build_source_cache_key(source_text) if mode == "web" else ""


def progress_callback_factory(placeholder) -> Callable[[str], None]:
    def _update(message: str) -> None:
        if not message:
            return
        placeholder.caption(f"Progress: {message}")

    return _update


def process_uploaded_file(uploaded_file) -> Tuple[str, str]:
    if uploaded_file is None:
        return "", "No file uploaded."

    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in SUPPORTED_FILE_TYPES:
        return "", f"Unsupported file type: {suffix or 'unknown'}"

    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            temp_path = tmp.name

        content = process_file(temp_path)
        if not content:
            return "", "The uploaded file is empty or could not be read."

        return content, ""
    except Exception as exc:
        return "", f"Unable to process uploaded file: {exc}"
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


def maybe_load_uploaded_text(uploaded_file, text_state_key: str, signature_state_key: str) -> None:
    if uploaded_file is None:
        return

    signature = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get(signature_state_key) == signature:
        return

    extracted_text, error = process_uploaded_file(uploaded_file)
    st.session_state[signature_state_key] = signature
    if error:
        st.warning(error)
        return

    st.session_state[text_state_key] = extracted_text


def build_source_cache_key(source_text: str) -> str:
    normalized = " ".join((source_text or "").lower().split())
    return normalized[:1200]


def resolve_reference_mode(raw_query: str, source_text: str) -> Tuple[str, str, str]:
    cleaned_query = (raw_query or "").strip()
    if cleaned_query:
        if cleaned_query.lower().startswith(("http://", "https://")):
            return "url", cleaned_query, ""
        return "topic", cleaned_query, ""

    if source_text:
        return (
            "web",
            "",
            (
                "No topic/DOI entered. Running paragraph web search "
                "(DuckDuckGo -> Grokipedia -> Wikipedia -> SerpApi fallback)."
            ),
        )

    return "web", "", "Enter a topic, DOI, URL, or upload text before fetching references."


def fetch_references_for_mode(
    mode: str,
    query: str,
    source_text: str,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[List[Dict[str, str]], str]:
    if mode == "url":
        if progress_callback:
            progress_callback("Collecting sources: URL import")
        reference, status = fetch_reference_from_url(query, timeout=8)
        return ([reference] if reference else []), status

    if mode == "topic":
        if progress_callback:
            progress_callback("Collecting sources: reference docs + web")
        return fetch_reference_texts(
            query,
            max_results=REFERENCE_FETCH_LIMIT,
            timeout=8,
            source_text=source_text,
            progress_callback=progress_callback,
        )

    if progress_callback:
        progress_callback("Collecting sources: web + SerpApi")
    return fetch_web_reference_texts(
        source_text=source_text,
        query=query,
        max_results=3,
        timeout=8,
        progress_callback=progress_callback,
    )


def quick_suggestion(match_type: str) -> str:
    if match_type == "Exact Match":
        return "Quote and cite this source directly, or rewrite this passage from scratch in your own voice."
    if match_type == "Near Match":
        return "Restructure sentence flow and add citation where the idea originates from the source."
    if match_type == "Paraphrased Overlap":
        return "Keep the idea but vary argument structure and vocabulary, then cite the original source."
    return "Review this sentence and add citation or deeper rewrite to reduce similarity risk."


def _extract_chat_response_text(payload: Dict[str, object]) -> str:
    choices = payload.get("choices") if isinstance(payload, dict) else []
    if not choices:
        return ""

    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message", {}) if isinstance(first, dict) else {}
    content = message.get("content", "") if isinstance(message, dict) else ""

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text_part = (item.get("text") or "").strip()
                if text_part:
                    parts.append(text_part)
            elif isinstance(item, str):
                stripped = item.strip()
                if stripped:
                    parts.append(stripped)
        content = "\n".join(parts)

    return str(content or "").strip()


def _rewrite_with_provider_http(
    provider_name: str,
    endpoint: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    extra_headers: Optional[Dict[str, str]] = None,
    temperature: float = 0.35,
    timeout: int = 35,
) -> Tuple[str, str]:
    if not api_key:
        return "", f"{provider_name}: missing key"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    try:
        response = requests.post(endpoint, json=payload, headers=headers, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        return "", f"{provider_name}: {exc.__class__.__name__}"

    rewritten = _extract_chat_response_text(data)
    if rewritten:
        return rewritten, ""

    return "", f"{provider_name}: empty response"


def _provider_fallback_chain() -> List[Tuple[str, str, str, str, Optional[Dict[str, str]]]]:
    return [
        (
            "OpenRouter",
            "https://openrouter.ai/api/v1/chat/completions",
            OPENROUTER_API_KEY,
            os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free").strip() or "meta-llama/llama-3.1-8b-instruct:free",
            {
                "HTTP-Referer": "https://papercritic.local",
                "X-Title": "PaperCritic",
            },
        ),
        (
            "Groq",
            "https://api.groq.com/openai/v1/chat/completions",
            GROQ_API_KEY,
            os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip() or "llama-3.1-8b-instant",
            None,
        ),
        (
            "Together",
            "https://api.together.xyz/v1/chat/completions",
            TOGETHER_API_KEY,
            os.getenv("TOGETHER_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo").strip() or "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            None,
        ),
    ]


def _generate_text_with_fallback(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.35,
) -> Tuple[str, List[str]]:
    provider_errors: List[str] = []

    if CLIENT:
        try:
            response = CLIENT.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            rewritten = (response.choices[0].message.content or "").strip()
            if rewritten:
                return rewritten, provider_errors
        except Exception as exc:
            provider_errors.append(f"OpenAI: {exc.__class__.__name__}")

    for name, endpoint, api_key, model, headers in _provider_fallback_chain():
        if not api_key:
            continue

        rewritten, error_message = _rewrite_with_provider_http(
            provider_name=name,
            endpoint=endpoint,
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            extra_headers=headers,
            temperature=temperature,
        )
        if rewritten:
            return rewritten, provider_errors
        if error_message:
            provider_errors.append(error_message)

    return "", provider_errors


def _local_tone_rewrite(text: str, tone: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return ""

    phrase_swaps = [
        (r"\bin order to\b", "to"),
        (r"\bdue to the fact that\b", "because"),
        (r"\bin the event that\b", "if"),
        (r"\ba large number of\b", "many"),
        (r"\bhas the ability to\b", "can"),
        (r"\bit is important to note that\b", "notably,"),
        (r"\butilize\b", "use"),
        (r"\bdemonstrate\b", "show"),
        (r"\bfurthermore\b", "in addition"),
        (r"\btherefore\b", "as a result"),
    ]

    sentences = [
        segment.strip()
        for segment in re.split(r"(?<=[.!?])\s+", cleaned)
        if segment.strip()
    ]
    if not sentences:
        sentences = [cleaned]

    rewritten_sentences = []
    for sentence in sentences:
        updated = sentence
        for pattern, replacement in phrase_swaps:
            updated = re.sub(pattern, replacement, updated, flags=re.IGNORECASE)
        rewritten_sentences.append(updated)

    tone_prefixes = {
        "professional": "From a professional standpoint",
        "creative": "Seen through a more imaginative lens",
        "formal": "From a formal perspective",
        "casual": "Put simply",
        "innovative": "Through an innovative framing",
    }
    prefix = tone_prefixes.get((tone or "").strip().lower(), "In clearer terms")

    first_sentence = rewritten_sentences[0].strip()
    if first_sentence:
        lowered = first_sentence[0].lower() + first_sentence[1:] if len(first_sentence) > 1 else first_sentence.lower()
        rewritten_sentences[0] = f"{prefix}, {lowered}"

    return " ".join(rewritten_sentences).strip()


def rewrite_with_tone(text: str, tone: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return "Kindly enter text to rewrite."

    selected_tone = (tone or "professional").strip()
    system_prompt = (
        "You are a professional rewriter. Keep factual meaning, improve originality, "
        "and rewrite clearly in the requested tone."
    )
    user_prompt = f"Rewrite this text in a {selected_tone} tone:\n\n{cleaned}"

    rewritten, provider_errors = _generate_text_with_fallback(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.35,
    )
    if rewritten:
        return rewritten

    local_rewrite = _local_tone_rewrite(cleaned, selected_tone)
    if local_rewrite:
        return local_rewrite

    if provider_errors:
        return "Rewrite failed across configured providers. " + "; ".join(provider_errors[:3])

    return cleaned


def suggest_improvement(text: str) -> str:
    fallback = (
        "Add citation for the original idea, then rewrite the point using your own reasoning "
        "instead of preserving the same sentence pattern."
    )
    cleaned = (text or "").strip()
    if not cleaned:
        return fallback

    system_prompt = (
        "You are a plagiarism expert. Suggest one concise improvement to reduce "
        "plagiarism risk in the provided text. Do not rewrite the text."
    )
    user_prompt = f"Suggest one way to improve this paragraph:\n\n{cleaned}"
    suggestion, _provider_errors = _generate_text_with_fallback(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.2,
    )
    return suggestion or fallback


def get_suggestion_for_match(paragraph: str, match_type: str, index: int) -> str:
    if not paragraph:
        return quick_suggestion(match_type)

    if not AI_PROVIDER_AVAILABLE or index > 2:
        return quick_suggestion(match_type)

    key = re.sub(r"\s+", " ", paragraph.strip().lower())[:800]
    if not key:
        return quick_suggestion(match_type)

    cache = st.session_state.suggestion_cache
    if key in cache:
        return cache[key]

    cache[key] = suggest_improvement(paragraph)
    st.session_state.suggestion_cache = cache
    return cache[key]


def _build_analysis_text(full_text: str, max_words: int = 2400) -> Tuple[str, bool]:
    words = (full_text or "").split()
    if len(words) <= max_words:
        return full_text, False

    segment_words = max(500, max_words // 3)
    starts = [
        0,
        max(0, (len(words) // 2) - (segment_words // 2)),
        max(0, len(words) - segment_words),
    ]

    sampled_parts = []
    seen = set()
    for start in starts:
        segment = words[start: start + segment_words]
        if not segment:
            continue

        segment_text = " ".join(segment)
        key = re.sub(r"\s+", " ", segment_text).strip().lower()
        if key and key not in seen:
            seen.add(key)
            sampled_parts.append(segment_text)

    sampled_text = "\n\n".join(sampled_parts).strip()
    if sampled_text:
        return sampled_text, True

    return " ".join(words[:max_words]), True


def _chunk_token_set(text: str) -> set:
    tokens = re.findall(r"[A-Za-z0-9']+", (text or "").lower())
    return {
        token
        for token in tokens
        if len(token) >= 4 and not token.isdigit() and token not in EDUREPLICA_STOPWORDS
    }


def _build_word_chunks(
    text: str,
    chunk_words: int = EDUREPLICA_CHUNK_WORDS,
    stride_words: int = EDUREPLICA_CHUNK_STRIDE,
    max_chunks: int = EDUREPLICA_MAX_CHUNKS,
) -> Tuple[List[Dict[str, object]], int]:
    words = (text or "").split()
    if not words:
        return [], 0

    if len(words) <= chunk_words:
        merged = " ".join(words)
        return [
            {
                "index": 0,
                "start": 0,
                "end": len(words),
                "text": merged,
                "token_set": _chunk_token_set(merged),
            }
        ], len(words)

    chunks = []
    chunk_index = 0
    for start in range(0, len(words), max(1, stride_words)):
        end = min(len(words), start + chunk_words)
        if end <= start:
            continue

        segment_text = " ".join(words[start:end]).strip()
        if not segment_text:
            continue

        chunks.append(
            {
                "index": chunk_index,
                "start": start,
                "end": end,
                "text": segment_text,
                "token_set": _chunk_token_set(segment_text),
            }
        )
        chunk_index += 1

        if end >= len(words) or len(chunks) >= max_chunks:
            break

    return chunks, len(words)


def _anchor_chunk_indexes(total_chunks: int) -> set:
    if total_chunks <= 0:
        return set()

    anchors = {0, total_chunks // 2, total_chunks - 1}
    if total_chunks > 4:
        anchors.add(total_chunks // 4)
        anchors.add((total_chunks * 3) // 4)

    return {index for index in anchors if 0 <= index < total_chunks}


def _join_selected_chunks(
    chunks: Sequence[Dict[str, object]],
    selected_indexes: set,
    max_words: int,
) -> Tuple[str, int]:
    if not chunks or not selected_indexes or max_words <= 0:
        return "", 0

    assembled = []
    used_words = 0
    for index in sorted(selected_indexes):
        if not (0 <= index < len(chunks)):
            continue

        remaining = max_words - used_words
        if remaining <= 0:
            break

        words = str(chunks[index]["text"]).split()
        if not words:
            continue

        section = " ".join(words[:remaining]).strip()
        if not section:
            continue

        assembled.append(section)
        used_words += len(section.split())

    return "\n\n".join(assembled).strip(), used_words


def _prepare_edureplica_comparison_texts(reference_text: str, research_text: str) -> Tuple[str, str, Dict[str, object]]:
    ref_chunks, ref_word_count = _build_word_chunks(reference_text)
    research_chunks, research_word_count = _build_word_chunks(research_text)
    max_word_count = max(ref_word_count, research_word_count)

    base_meta = {
        "used_chunking": False,
        "reference_word_count": ref_word_count,
        "research_word_count": research_word_count,
        "reference_chunk_count": len(ref_chunks),
        "research_chunk_count": len(research_chunks),
        "reference_chunks_used": len(ref_chunks),
        "research_chunks_used": len(research_chunks),
    }

    if max_word_count < EDUREPLICA_LONG_DOC_THRESHOLD:
        return reference_text, research_text, base_meta

    if not ref_chunks or not research_chunks:
        return reference_text, research_text, base_meta

    reference_token_index = defaultdict(set)
    for ref_index, chunk in enumerate(ref_chunks):
        for token in chunk["token_set"]:
            reference_token_index[token].add(ref_index)

    ranked_pairs = []
    for research_index, research_chunk in enumerate(research_chunks):
        token_set = research_chunk["token_set"]
        if not token_set:
            continue

        candidate_hits = Counter()
        for token in token_set:
            for ref_index in reference_token_index.get(token, set()):
                candidate_hits[ref_index] += 1

        if not candidate_hits:
            continue

        best_ref_index, overlap_hits = candidate_hits.most_common(1)[0]
        ref_token_count = max(1, len(ref_chunks[best_ref_index]["token_set"]))
        overlap_score = overlap_hits / max(1.0, (len(token_set) * ref_token_count) ** 0.5)
        if overlap_score < 0.12:
            continue

        ranked_pairs.append((overlap_score, research_index, best_ref_index))

    ranked_pairs.sort(key=lambda item: item[0], reverse=True)

    selected_reference_indexes = set(_anchor_chunk_indexes(len(ref_chunks)))
    selected_research_indexes = set(_anchor_chunk_indexes(len(research_chunks)))

    for _score, research_index, ref_index in ranked_pairs:
        if len(selected_research_indexes) < EDUREPLICA_CHUNK_SELECTION_LIMIT:
            selected_research_indexes.add(research_index)
        if len(selected_reference_indexes) < EDUREPLICA_CHUNK_SELECTION_LIMIT:
            selected_reference_indexes.add(ref_index)

        if (
            len(selected_research_indexes) >= EDUREPLICA_CHUNK_SELECTION_LIMIT
            and len(selected_reference_indexes) >= EDUREPLICA_CHUNK_SELECTION_LIMIT
        ):
            break

    reduced_reference_text, used_ref_words = _join_selected_chunks(
        ref_chunks,
        selected_reference_indexes,
        max_words=EDUREPLICA_MAX_WORDS_PER_SIDE,
    )
    reduced_research_text, used_research_words = _join_selected_chunks(
        research_chunks,
        selected_research_indexes,
        max_words=EDUREPLICA_MAX_WORDS_PER_SIDE,
    )

    if not reduced_reference_text or not reduced_research_text:
        return reference_text, research_text, base_meta

    meta = {
        "used_chunking": True,
        "reference_word_count": ref_word_count,
        "research_word_count": research_word_count,
        "reference_chunk_count": len(ref_chunks),
        "research_chunk_count": len(research_chunks),
        "reference_chunks_used": len(selected_reference_indexes),
        "research_chunks_used": len(selected_research_indexes),
        "reference_words_used": used_ref_words,
        "research_words_used": used_research_words,
    }
    return reduced_reference_text, reduced_research_text, meta


def get_plagiarism_assessment(plag_percent: float) -> Tuple[str, str]:
    if plag_percent == 0:
        return "Great work. No overlap detected in the current reference set.", "success"
    if plag_percent <= 30:
        return "Low overlap. A few edits and citations should make this safer.", "success"
    if plag_percent <= 50:
        return "Moderate overlap. Rewrite key passages and add proper citations.", "warning"
    return "High overlap detected. Heavy rewrite and attribution are required.", "error"


def render_home() -> None:
    st.markdown("### Welcome to PaperCritic")
    st.markdown(
        "Use the three workspaces below to check plagiarism, rewrite flagged passages, "
        "and compare local files."
    )
    st.markdown(
        "- **KlarityCheck**: source-aware checks using topic/DOI/URL or paragraph web search"
    )
    st.markdown(
        "- **AuthentiText**: rewrite text in your selected tone with API fallback"
    )
    st.markdown(
        "- **EduReplica**: local file-vs-file similarity with long-document optimization"
    )


def render_reference_preview() -> None:
    references = st.session_state.api_references
    if not references:
        st.info("No references loaded yet.")
        return

    with st.expander(f"Loaded References ({len(references)})", expanded=True):
        for index, reference in enumerate(references[:18], start=1):
            title = (reference.get("title") or "Untitled Source").strip()
            source_name = (reference.get("source") or "API").strip()
            url = (reference.get("url") or "").strip()
            if url:
                st.markdown(f"{index}. [{title}]({url}) ({source_name})")
            else:
                st.markdown(f"{index}. {title} ({source_name})")

        if len(references) > 18:
            st.caption(f"...and {len(references) - 18} more references.")


def render_analysis_report() -> None:
    result = st.session_state.analysis_result
    if not result:
        return

    data = result.get("data", [0.0, 100.0])
    plag_percent = max(0.0, min(100.0, float(data[0] if data else 0.0)))
    original_percent = max(0.0, 100.0 - plag_percent)

    st.markdown("### Analysis Overview")
    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("Plagiarized", f"{plag_percent:.1f}%")
    metric_col2.metric("Original", f"{original_percent:.1f}%")

    st.progress(plag_percent / 100.0, text=f"Plagiarized: {plag_percent:.1f}%")
    st.progress(original_percent / 100.0, text=f"Original: {original_percent:.1f}%")

    assessment, level = get_plagiarism_assessment(plag_percent)
    if level == "success":
        st.success(assessment)
    elif level == "warning":
        st.warning(assessment)
    else:
        st.error(assessment)

    note = (result.get("note") or "").strip()
    if note:
        st.caption(note)

    matches = result.get("plagiarized_contents", {})
    st.markdown("### Plagiarized Content Review")

    if not matches:
        st.info(
            "No strong overlaps detected from loaded sources. Use topic/DOI/URL input, "
            "or leave query blank for web search mode."
        )
        return

    for index, key in enumerate(matches, start=1):
        item = matches[key]
        paragraph = item.get("plagiarized_paragraph", "")
        match_type = item.get("match_type", "Potential Match")
        source_title, source_url = item.get("source", ("Unknown Source", ""))
        score = float(item.get("score", 0.0))

        snippet = paragraph
        if len(snippet) > DETAILS_COLLAPSED_PREVIEW:
            snippet = snippet[: DETAILS_COLLAPSED_PREVIEW - 3].rstrip() + "..."

        with st.expander(f"{index}. {snippet}", expanded=index <= 2):
            st.markdown(f"**{match_type}** | Score: **{score:.1f}%**")
            if source_url:
                st.markdown(f"Source: [{source_title}]({source_url})")
            else:
                st.markdown(f"Source: {source_title}")

            st.write(f"Passage: {paragraph}")
            suggestion = get_suggestion_for_match(paragraph, match_type, index)
            st.success(f"Suggestion: {suggestion}")

    st.markdown("### Send To AuthentiText")
    tone_options = ["Professional", "Creative", "Formal", "Casual", "Innovative"]
    st.selectbox("Writing Tone", options=tone_options, key="report_tone")

    if st.button("Move Flagged Text To AuthentiText", use_container_width=True):
        selected_passages = []
        for key in matches:
            content = matches.get(key, {})
            passage = content.get("plagiarized_paragraph", "").strip()
            if passage:
                selected_passages.append(passage)

        if selected_passages:
            st.session_state.rewrite_input_text = "\n\n".join(selected_passages)
        else:
            st.session_state.rewrite_input_text = st.session_state.full_text

        st.session_state.rewrite_tone = st.session_state.report_tone
        st.success("Flagged content moved to AuthentiText tab.")


def render_klaritycheck() -> None:
    st.markdown("### KlarityCheck")
    st.caption(
        "Topic/DOI fetches reference docs + web. URL checks one page/PDF. "
        "Blank query runs paragraph web search with SerpApi fallback."
    )

    st.text_input("Reference Query (Topic / DOI / URL, optional)", key="klarity_query")

    uploaded_file = st.file_uploader(
        "Upload source text (.txt, .docx, .pdf)",
        type=["txt", "docx", "pdf"],
        key="klarity_upload",
    )
    maybe_load_uploaded_text(uploaded_file, "klarity_input_text", "klarity_upload_signature")

    st.text_area(
        "Text To Check",
        key="klarity_input_text",
        height=260,
        placeholder="Paste text here, or upload a file above.",
    )

    st.caption(f"Loaded references: {len(st.session_state.api_references)}")

    btn_fetch, btn_preview, btn_clear, btn_check = st.columns(4)

    if btn_fetch.button("Fetch References", use_container_width=True):
        source_text = st.session_state.klarity_input_text.strip()
        mode, query, mode_note = resolve_reference_mode(st.session_state.klarity_query, source_text)

        if mode == "web" and not source_text:
            set_klarity_status(mode_note, "warning")
        else:
            progress_placeholder = st.empty()
            with st.spinner("Collecting sources..."):
                references, status = fetch_references_for_mode(
                    mode,
                    query,
                    source_text,
                    progress_callback=progress_callback_factory(progress_placeholder),
                )
            progress_placeholder.empty()

            if mode_note and mode_note not in status:
                status = f"{mode_note} {status}".strip()

            if references:
                update_reference_cache_state(mode, query, source_text, references)
                set_klarity_status(status, "success")
            else:
                clear_reference_cache_state()
                set_klarity_status(status or "No references found.", "warning")

    if btn_preview.button("Preview References", use_container_width=True):
        st.session_state.show_reference_preview = True

    if btn_clear.button("Clear Cache", use_container_width=True):
        clear_reference_cache_state()
        st.session_state.show_reference_preview = False
        set_klarity_status(
            "Reference cache cleared. Fetch again, or run check with blank query for web mode.",
            "warning",
        )

    if btn_check.button("Check Plagiarism", type="primary", use_container_width=True):
        full_text = st.session_state.klarity_input_text.strip()
        if not full_text:
            set_klarity_status("Kindly enter text to check for plagiarism.", "warning")
        else:
            selected_text, sampled_long_text = _build_analysis_text(full_text, max_words=2400)
            if sampled_long_text:
                st.info(
                    "Large document detected. Analyzing distributed segments across the file for better accuracy."
                )

            mode, query, mode_note = resolve_reference_mode(st.session_state.klarity_query, full_text)
            references = list(st.session_state.api_references)
            status_message = ""

            current_query_key = query.strip().lower()
            current_source_key = build_source_cache_key(full_text)
            must_refresh = (
                mode == "url"
                or mode != st.session_state.reference_cache_mode
                or (mode in {"topic", "url"} and current_query_key != st.session_state.reference_cache_query)
                or (mode == "web" and current_source_key != st.session_state.reference_cache_source_key)
            )

            if must_refresh:
                references = []
                clear_reference_cache_state()

            progress_placeholder = st.empty()
            with st.spinner("Analyzing text..."):
                if not references:
                    if mode == "web" and not full_text:
                        status_message = mode_note
                    else:
                        references, status_message = fetch_references_for_mode(
                            mode,
                            query,
                            full_text,
                            progress_callback=progress_callback_factory(progress_placeholder),
                        )
                        if references:
                            update_reference_cache_state(mode, query, full_text, references)

                    if mode_note and mode_note not in status_message:
                        status_message = f"{mode_note} {status_message}".strip()

                result = analyze_text_against_references(
                    selected_text,
                    references,
                    progress_callback=progress_callback_factory(progress_placeholder),
                )
            progress_placeholder.empty()

            st.session_state.analysis_result = result
            st.session_state.full_text = full_text
            st.session_state.suggestion_cache = {}

            if references:
                message = status_message or result.get("note", "External comparison completed.")
                set_klarity_status(message, "success")
            else:
                note = result.get("note", "")
                if status_message and status_message not in note:
                    note = f"{status_message} {note}".strip()
                if not note:
                    note = status_message
                if not note:
                    note = "No external references loaded."
                set_klarity_status(
                    (
                        f"{note} Use topic/DOI/URL input, or leave query blank for web search mode. "
                        "You can also compare two local files in EduReplica."
                    ),
                    "warning",
                )

    show_klarity_status()

    if st.session_state.show_reference_preview:
        render_reference_preview()

    render_analysis_report()


def render_authentitext() -> None:
    st.markdown("### AuthentiText")
    st.caption("Rewrite flagged or custom passages while preserving meaning.")

    tone_options = ["Professional", "Creative", "Formal", "Casual", "Innovative"]
    st.selectbox("Writing Tone", options=tone_options, key="rewrite_tone")

    st.text_area(
        "Text To Rewrite",
        key="rewrite_input_text",
        height=230,
        placeholder="Paste text here or send flagged passages from KlarityCheck.",
    )

    if st.button("Rewrite", type="primary", use_container_width=True):
        input_text = st.session_state.rewrite_input_text.strip()
        if not input_text:
            st.warning("Kindly enter text to rewrite.")
        else:
            with st.spinner("Rewriting text..."):
                st.session_state.rewrite_output = rewrite_with_tone(
                    input_text,
                    st.session_state.rewrite_tone,
                )

    if st.session_state.rewrite_output:
        st.markdown("#### Rewritten Text")
        st.text_area(
            "",
            value=st.session_state.rewrite_output,
            height=230,
            disabled=True,
            label_visibility="collapsed",
        )


def render_edureplica() -> None:
    st.markdown("### EduReplica")
    st.caption("Compare two local files directly with the same similarity core.")

    col_ref, col_research = st.columns(2)
    with col_ref:
        ref_file = st.file_uploader(
            "Reference File (.txt, .docx, .pdf)",
            type=["txt", "docx", "pdf"],
            key="edureplica_ref_upload",
        )
    with col_research:
        research_file = st.file_uploader(
            "Research File (.txt, .docx, .pdf)",
            type=["txt", "docx", "pdf"],
            key="edureplica_text_upload",
        )

    if st.button("Compare Files", type="primary", use_container_width=True):
        if not ref_file or not research_file:
            st.warning("Please add both reference and research files.")
        else:
            reference_text, ref_error = process_uploaded_file(ref_file)
            research_text, research_error = process_uploaded_file(research_file)

            if ref_error or research_error:
                st.warning(ref_error or research_error)
            elif not reference_text or not research_text:
                st.warning(
                    "One or both selected files are empty or unsupported. Use .txt, .docx, or .pdf files."
                )
            else:
                progress_placeholder = st.empty()
                with st.spinner("Comparing files..."):
                    compare_reference_text, compare_research_text, compare_meta = _prepare_edureplica_comparison_texts(
                        reference_text,
                        research_text,
                    )

                    similarity = float(
                        compare_texts(
                            compare_reference_text,
                            compare_research_text,
                            progress_callback=progress_callback_factory(progress_placeholder),
                        )
                    )
                progress_placeholder.empty()

                percent_plagiarized = max(0.0, min(100.0, similarity))
                percent_original = 100.0 - percent_plagiarized

                st.session_state.edureplica_result = {
                    "plagiarized": percent_plagiarized,
                    "original": percent_original,
                    "meta": compare_meta,
                }

    result = st.session_state.edureplica_result
    if not result:
        return

    plagiarized = float(result.get("plagiarized", 0.0))
    original = float(result.get("original", 100.0))
    meta = result.get("meta", {})

    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("Similarity", f"{plagiarized:.1f}%")
    metric_col2.metric("Originality Estimate", f"{original:.1f}%")

    st.progress(plagiarized / 100.0, text=f"Similarity: {plagiarized:.1f}%")
    st.caption(
        "Based on sentence-level overlap against the selected reference file."
    )

    if meta.get("used_chunking"):
        st.info(
            "Long document mode was used for speed: "
            f"reference chunks {meta.get('reference_chunks_used', 0)}/{meta.get('reference_chunk_count', 0)}, "
            f"research chunks {meta.get('research_chunks_used', 0)}/{meta.get('research_chunk_count', 0)} "
            f"(words compared: {meta.get('reference_words_used', 0)} + {meta.get('research_words_used', 0)})."
        )


def main() -> None:
    st.set_page_config(page_title="PaperCritic", layout="wide")

    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #f8fafc 0%, #e2e8f0 100%);
        }
        div[data-testid="stMetric"] {
            background: white;
            border: 1px solid #cbd5e1;
            border-radius: 12px;
            padding: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    init_session_state()

    st.title("PaperCritic")
    st.caption("Streamlit rebuild with original plagiarism logic preserved.")

    tab_home, tab_klarity, tab_rewrite, tab_replica = st.tabs(
        ["Home", "KlarityCheck", "AuthentiText", "EduReplica"]
    )

    with tab_home:
        render_home()

    with tab_klarity:
        render_klaritycheck()

    with tab_rewrite:
        render_authentitext()

    with tab_replica:
        render_edureplica()


if __name__ == "__main__":
    main()
