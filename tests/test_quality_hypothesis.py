import pytest
hypothesis=pytest.importorskip('hypothesis')
from hypothesis import given, strategies as st
from quality.batch1 import claim_groundedness
from quality.batch2 import estimate_tokens, similarity
from quality.common import tokens
@given(st.text(max_size=200))
def test_tokens_are_lowercase(text):
    assert all(token==token.casefold() for token in tokens(text))
@given(st.text(max_size=200),st.text(max_size=200))
def test_similarity_is_bounded(left,right):
    assert 0 <= similarity(left,right) <= 1
@given(st.text(min_size=1,max_size=500))
def test_token_estimate_is_positive(text):
    assert estimate_tokens(text) >= 1
@given(st.text(max_size=100))
def test_groundedness_score_is_bounded(answer):
    assert 0 <= claim_groundedness(answer,['source text'])['score'] <= 1
