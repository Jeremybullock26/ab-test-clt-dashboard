"""Smoke-test the Streamlit app across metrics, caps and extreme sample sizes."""
import pytest
from streamlit.testing.v1 import AppTest

CASES = [
    ("Repeat purchaser (0/1)", None, 2),
    ("Repeat purchaser (0/1)", None, 100_000),
    ("Orders per customer", "Cap at 95th percentile", 2),
    ("Net revenue per customer (GBP)", "Cap at 99th percentile", 5_000),
    ("Net revenue per customer (GBP)", "No cap", 100_000),
]


@pytest.mark.parametrize("metric,cap,n", CASES)
def test_app_runs(metric, cap, n):
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.sidebar.radio[0].set_value(next(k for k, v in {
        "is_repeat": "Repeat purchaser (0/1)", "n_orders": "Orders per customer",
        "revenue": "Net revenue per customer (GBP)"}.items() if v == metric)).run()
    if cap:
        at.sidebar.selectbox[0].set_value(cap).run()
    at.sidebar.select_slider[0].set_value(n).run()
    assert not at.exception, at.exception
    assert any('class="kpis"' in md.value for md in at.markdown)
