from self_assembling_games import model
from self_assembling_games.sources import bibliography, references


def test_register_has_unique_stable_ids_and_resolves_doi():
    entries = bibliography()
    assert len({entry['id'] for entry in entries}) == len(entries)
    for entry in entries:
        assert entry['title'] and entry['authors'] and entry['protocol']
        assert entry in references([entry['doi']])


def test_references_normalize_doi_prefix_and_ignore_empty():
    matched = references(['doi:10.1016/j.cognition.2009.08.009'])
    assert [entry['id'] for entry in matched] == ['scott_phillips2009']
    assert matched[0]['scope'] == 'constructed_variant'
    assert [entry['id'] for entry in references(['DOI:10.1016/j.cognition.2009.08.009#sec1'])] == [
        'scott_phillips2009'
    ]
    assert references(['']) == []


def test_implemented_source_families_carry_references():
    for preset, identifier in [
        ('sig.demo', 'B2'),
        ('sk-sig.evolution.demo', 'skyrms2009'),
        ('ml-coord.wf.demo', 'barton_otto2005'),
        ('oconnor.generalization.binary', 'oconnor2017'),
        ('lacroix.logic.stipulated', 'lacroix2022'),
        ('ecg.demo', 'scott_phillips2009'),
        ('ecg.scripted', 'scott_phillips2009'),
    ]:
        source = model(preset).to_dict()['source']
        assert identifier in {entry['id'] for entry in source['references']}


def test_every_registered_preset_resolves_bibliographic_references():
    from self_assembling_games.finite_profiles import adaptive_profiles
    from self_assembling_games.registry import profiles

    for entry in profiles() + adaptive_profiles():
        source = model(entry['id']).to_dict()['source']
        assert source.get('references'), f"{entry['id']} lacks resolved bibliographic references"


def test_chapter_manifest_matches_package_data():
    import json
    from importlib.resources import files
    from pathlib import Path

    repo_chapters = json.loads(
        (Path(__file__).resolve().parents[1] / 'sources/chapters.json').read_text(encoding='utf-8')
    )
    package_chapters = json.loads(
        files('self_assembling_games').joinpath('data/chapters.json').read_text(encoding='utf-8')
    )
    assert repo_chapters == package_chapters
