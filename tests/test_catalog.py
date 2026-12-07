from tool_router.catalog import estimate_tokens, load_catalog, load_turns, tools_prompt_tokens


def test_catalog_size_and_unique_names():
    catalog = load_catalog()
    assert len(catalog) >= 100
    assert len(catalog.by_name()) == len(catalog)


def test_turns_gold_tools_exist():
    catalog = load_catalog()
    names = set(catalog.by_name())
    turns = load_turns()
    assert len(turns) >= 20
    for turn in turns:
        assert turn.gold
        for g in turn.gold:
            assert g in names


def test_token_estimate_deterministic():
    catalog = load_catalog()
    tool = catalog.tools[0]
    text = tool.prompt_text()
    assert estimate_tokens(text) == (len(text) + 3) // 4
    assert tools_prompt_tokens([tool]) == estimate_tokens(text)
    assert tools_prompt_tokens([]) == 0
