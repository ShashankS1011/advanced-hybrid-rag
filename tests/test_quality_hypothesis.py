import pytest

from quality.batch2 import similarity
from quality.common import tokens

hypothesis = pytest.importorskip("hypothesis")
given = hypothesis.given
st = hypothesis.strategies


@given(st.text(max_size=200))
def test_tokens_are_lowercase(text):
    assert all(token == token.casefold() for token in tokens(text))


@given(st.text(max_size=200), st.text(max_size=200))
def test_similarity_is_bounded(left, right):
    assert 0 <= similarity(left, right) <= 1
