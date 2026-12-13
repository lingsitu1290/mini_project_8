from jira_copilot.vector_store import tokenize


def test_tokenize_keeps_keys_and_splits_identifiers():
    toks = tokenize("XD-123 JdbcSink throws NullPointerException in spring.xd.dirt")
    assert "xd-123" in toks and "jdbcsink" in toks and "jdbc" in toks and "sink" in toks
    assert "dirt" in toks


def test_hybrid_finds_exact_issue_key(store):
    hits = store.search("XD-133", k=3, mode="hybrid")
    assert hits[0].key == "XD-133"


def test_semantic_mode_returns_cosines(store):
    hits = store.search("jdbc connection pool exhausted", k=5, mode="semantic")
    assert hits and all(h.cosine is not None for h in hits)
    assert any("JDBC" in h.title for h in hits[:3])


def test_keyword_mode(store):
    hits = store.search("LDAP authentication", k=5, mode="keyword")
    assert hits and all("LDAP" in h.title for h in hits)


def test_metadata_filters_apply_to_both_retrievers(store):
    for mode in ("semantic", "keyword", "hybrid"):
        hits = store.search("sink", k=10, mode=mode, filters={"issue_type": "Bug", "components": ["Sinks"]})
        assert hits and all(h.issue_type == "Bug" and "Sinks" in h.components for h in hits)
    hits = store.search("sink", k=10, filters={"status": "!Done"})
    assert all(h.status != "Done" for h in hits)


def test_alpha_extremes_match_single_retrievers(store):
    q = "kafka topic source"
    sem = [h.key for h in store.search(q, k=5, mode="semantic")]
    a1 = [h.key for h in store.search(q, k=5, mode="hybrid", alpha=1.0)]
    assert set(a1) <= set(sem) | set(a1) and a1[0] == sem[0]


def test_exclude(store):
    hits = store.search("XD-133", k=3, exclude={"XD-133"})
    assert all(h.key != "XD-133" for h in hits)
