import json
import pandas as pd
from pathlib import Path
from src.config import LAW_DATASETS, DEFAULT_DATASET, KEYWORD_DATASET_NAME

cache_data = lambda func: func


def _get_dataset_paths(dataset_name: str):
    if dataset_name not in LAW_DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    paths = LAW_DATASETS[dataset_name]
    if not paths:
        raise ValueError(f"No files configured for dataset: {dataset_name}")
    return paths


def _normalize_dataset(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Normalize different dataset schemas into a shared column set."""
    df = df.copy()

    if 'section' in df.columns and 'section_number' not in df.columns:
        df['section_number'] = df['section'].astype(str).str.replace(r'^\s*Section\s*', '', regex=True).str.strip()
    if 'section_number' in df.columns:
        df['section_number'] = df['section_number'].astype(str).str.strip()

    if 'title' in df.columns and 'crime_name' not in df.columns:
        df['crime_name'] = df['title']
    if 'keyword' in df.columns and 'crime_name' not in df.columns:
        df['crime_name'] = df['keyword']
    if 'reference' in df.columns and 'crime_name' not in df.columns:
        df['crime_name'] = df['reference']

    if 'description' not in df.columns and 'offense' in df.columns:
        df['description'] = df['offense']
    if 'offense' in df.columns and 'description' in df.columns:
        df['description'] = df['description'].astype(str).fillna('')

    if 'punishment' not in df.columns and 'solution' in df.columns:
        df['punishment'] = df['solution']
    if 'punishment' not in df.columns and 'brief_answer' in df.columns:
        df['punishment'] = df['brief_answer']

    if 'category' not in df.columns and 'act' in df.columns:
        df['category'] = df['act']
    if 'category' not in df.columns and 'law_category' in df.columns:
        df['category'] = df['law_category']

    if 'key_elements' not in df.columns and 'keywords' in df.columns:
        df['key_elements'] = df['keywords']
    if 'key_elements' not in df.columns and 'synonyms' in df.columns:
        df['key_elements'] = df['synonyms']

    return df.fillna("")


@cache_data
def load_law_database(dataset_name: str = DEFAULT_DATASET):
    """Load one or more CSV datasets for the law assistant"""
    dataset_paths = _get_dataset_paths(dataset_name)
    dfs = []
    for path in dataset_paths:
        if not Path(path).exists():
            raise FileNotFoundError(f"Dataset file not found at {path}")
        df = pd.read_csv(path, dtype=str)
        dfs.append(df.fillna(""))

    normalized = pd.concat(dfs, ignore_index=True)
    return _normalize_dataset(normalized, dataset_name)


def _clean_search_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def search_by_section_number(section_num: str, dataset_name: str = DEFAULT_DATASET) -> dict:
    """Search a dataset by section number, keyword, or identifier."""
    df = load_law_database(dataset_name)
    query = str(section_num).strip()
    if not query:
        return {}

    numeric_query = ''.join(filter(str.isdigit, query))
    if numeric_query and 'section_number' in df.columns:
        matches = df[df['section_number'].astype(str).str.strip() == numeric_query]
        if not matches.empty:
            row = matches.iloc[0]
            return {
                'section_number': str(row.get('section_number', numeric_query)),
                'crime_name': row.get('crime_name', ''),
                'punishment': row.get('punishment', ''),
                'description': row.get('description', ''),
                'category': row.get('category', ''),
                'key_elements': row.get('key_elements', '')
            }

    lower_query = query.lower()
    text_columns = [col for col in df.columns if df[col].dtype == object]
    keyword_mask = False
    for column in text_columns:
        keyword_mask = keyword_mask | df[column].astype(str).str.lower().str.contains(lower_query, na=False)

    if keyword_mask.any():
        row = df[keyword_mask].iloc[0]
        return {
            'section_number': str(row.get('section_number', row.get('keyword', query))),
            'crime_name': row.get('crime_name', row.get('keyword', '')), 
            'punishment': row.get('punishment', row.get('brief_answer', '')),
            'description': row.get('description', row.get('offense', '')),
            'category': row.get('category', row.get('law_category', '')),
            'key_elements': row.get('key_elements', row.get('keywords', row.get('synonyms', '')))
        }

    return {}


def search_by_crime_name(search_term: str, dataset_name: str = DEFAULT_DATASET) -> list:
    """Search a dataset by crime name, category, description, or keyword."""
    df = load_law_database(dataset_name)
    search_text = search_term.lower().strip()
    if not search_text:
        return []

    candidate_columns = []
    for column in df.columns:
        if df[column].dtype == object:
            candidate_columns.append(column)

    mask = False
    for column in candidate_columns:
        mask = mask | df[column].astype(str).str.lower().str.contains(search_text, na=False)

    results = df[mask].drop_duplicates()
    output = []
    for _, row in results.iterrows():
        output.append({
            'section_number': str(row.get('section_number', row.get('keyword', ''))),
            'crime_name': row.get('crime_name', row.get('keyword', '')),  # fallback to keyword
            'punishment': row.get('punishment', row.get('brief_answer', '')),
            'category': row.get('category', row.get('law_category', row.get('reference', '')))
        })
    return output


def get_section_context(section_num: str, dataset_name: str = DEFAULT_DATASET) -> str:
    """Get formatted context string for a dataset section for LLM input."""
    section_data = search_by_section_number(section_num, dataset_name)
    if not section_data:
        return f"No information found for section {section_num}"

    context = f"""
Section {section_data['section_number']}: {section_data['crime_name']}

Description: {section_data['description']}

Punishment: {section_data['punishment']}

Key Elements:
{section_data['key_elements']}

Category: {section_data['category']}
"""
    return context


def get_all_sections(dataset_name: str = DEFAULT_DATASET) -> list:
    """Get list of all available sections or keyword entries for reference."""
    df = load_law_database(dataset_name)
    output = []
    for _, row in df.iterrows():
        output.append({
            'section_number': str(row.get('section_number', row.get('keyword', ''))),
            'crime_name': row.get('crime_name', row.get('keyword', '')),
            'category': row.get('category', row.get('reference', ''))
        })
    return output


def _build_training_prompt(row: pd.Series) -> str:
    lines = ["Read the following Pakistani law entry and answer questions based on it:"]
    mapping = [
        ('section_number', 'Section'),
        ('crime_name', 'Crime'),
        ('keyword', 'Keyword'),
        ('reference', 'Reference'),
        ('category', 'Category'),
        ('description', 'Description'),
        ('punishment', 'Punishment'),
        ('key_elements', 'Key Elements'),
        ('notes', 'Notes'),
    ]
    for key, label in mapping:
        if key in row and str(row[key]).strip():
            lines.append(f"{label}: {row[key]}")
    lines.append("\nQuestion: What does this law entry describe and what are its main details?\nAnswer:")
    return "\n".join(lines)


def _build_training_completion(row: pd.Series) -> str:
    parts = []
    if 'crime_name' in row and str(row['crime_name']).strip():
        parts.append(f"This entry is about {row['crime_name']}.")
    elif 'keyword' in row and str(row['keyword']).strip():
        parts.append(f"This entry is about the keyword {row['keyword']}.")
    if 'section_number' in row and str(row['section_number']).strip():
        parts.append(f"Section number: {row['section_number']}.")
    if 'description' in row and str(row['description']).strip():
        parts.append(str(row['description']))
    if 'punishment' in row and str(row['punishment']).strip():
        parts.append(f"Punishment: {row['punishment']}.")
    if 'category' in row and str(row['category']).strip():
        parts.append(f"Category: {row['category']}.")
    if 'key_elements' in row and str(row['key_elements']).strip():
        parts.append(f"Key elements: {row['key_elements']}.")
    return " ".join(parts).strip()


def save_training_corpus(dataset_name: str = DEFAULT_DATASET) -> list[str]:
    """Save a plain-text and JSONL training corpus for the selected dataset."""
    df = load_law_database(dataset_name)
    corpus_lines = []
    training_items = []

    for _, row in df.iterrows():
        if 'keyword' in row and str(row['keyword']).strip():
            corpus_lines.append(f"Keyword: {row['keyword']}")
        if 'reference' in row and str(row['reference']).strip():
            corpus_lines.append(f"Reference: {row['reference']}")
        if 'section_number' in row and str(row['section_number']).strip():
            corpus_lines.append(f"Section: {row['section_number']}")
        if 'crime_name' in row and str(row['crime_name']).strip():
            corpus_lines.append(f"Crime: {row['crime_name']}")
        if 'description' in row and str(row['description']).strip():
            corpus_lines.append(f"Description: {row['description']}")
        if 'punishment' in row and str(row['punishment']).strip():
            corpus_lines.append(f"Punishment: {row['punishment']}")
        if 'category' in row and str(row['category']).strip():
            corpus_lines.append(f"Category: {row['category']}")
        if 'key_elements' in row and str(row['key_elements']).strip():
            corpus_lines.append(f"Key Elements: {row['key_elements']}")
        if 'notes' in row and str(row['notes']).strip():
            corpus_lines.append(f"Notes: {row['notes']}")
        corpus_lines.append("\n")

        prompt = _build_training_prompt(row)
        completion = _build_training_completion(row)
        if prompt and completion:
            training_items.append({"prompt": prompt, "completion": f" {completion}"})

    safe_name = dataset_name.lower().replace(' ', '_')
    output_dir = Path(__file__).parent.parent / 'data'
    text_path = output_dir / f'training_corpus_{safe_name}.txt'
    jsonl_path = output_dir / f'training_data_{safe_name}.jsonl'

    text_path.write_text("\n".join(corpus_lines), encoding='utf-8')
    with jsonl_path.open('w', encoding='utf-8') as jsonl_file:
        for item in training_items:
            jsonl_file.write(json.dumps(item, ensure_ascii=False) + "\n")

    return [str(text_path), str(jsonl_path)]

    return [str(text_path), str(jsonl_path)]
