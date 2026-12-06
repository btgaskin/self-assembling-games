"""Stable bibliographic identities, protocol locators and implementation scope."""
import json
from importlib.resources import files


def bibliography():
    return json.loads(
        files(__package__).joinpath('data/sources.json').read_text(encoding='utf-8')
    )


def _normalize_identifier(item):
    value = item.split('#', 1)[0].strip()
    if value.lower().startswith('doi:'):
        value = value[4:].strip()
    return value


def _entry_keys(entry):
    keys = {entry['id']}
    doi = entry.get('doi', '')
    if doi:
        keys.add(doi)
        keys.add('https://doi.org/' + doi)
    url = entry.get('url', '')
    if url:
        keys.add(url)
    return {key for key in keys if key}


def references(identifiers):
    requested = {
        normalized
        for item in identifiers
        if (normalized := _normalize_identifier(item))
    }
    if not requested:
        return []
    return [entry for entry in bibliography() if requested.intersection(_entry_keys(entry))]
