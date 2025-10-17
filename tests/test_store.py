import pytest

from fleetdoc.store import DocumentStore, NotFoundError


@pytest.fixture
def store() -> DocumentStore:
    return DocumentStore.load_default()


def test_toll_spend_sums_in_decimal(store):
    # 18.40 + 36.75 + 36.75 + 9.10; float addition gives 100.99999999999999.
    out = store.toll_spend("TRK-102", "2025-08-01", "2025-08-31")
    assert out == {**out, "transactions": 4, "total_usd": "101.00"}


def test_toll_spend_range_is_inclusive(store):
    out = store.toll_spend("TRK-102", "2025-08-04", "2025-08-04")
    assert out["transactions"] == 1
    assert out["total_usd"] == "18.40"


def test_toll_spend_rejects_reversed_range(store):
    with pytest.raises(ValueError):
        store.toll_spend("TRK-102", "2025-09-01", "2025-08-01")


def test_closed_violations_are_not_open(store):
    out = store.open_violations("TRK-101")
    assert out["open_violations"] == []
    assert out["out_of_service"] is False


def test_open_out_of_service_violation(store):
    out = store.open_violations("TRK-104")
    assert {v["code"] for v in out["open_violations"]} == {"396.3(a)(1)", "393.75(c)"}
    assert out["out_of_service"] is True


def test_unknown_truck_is_an_error_not_an_empty_list(store):
    # An empty list would read as "no violations", which is the wrong answer.
    with pytest.raises(NotFoundError):
        store.open_violations("TRK-999")


def test_search_is_newest_first_and_filtered(store):
    hits = store.search(truck_id="TRK-101", doc_type="inspection")
    assert [h["id"] for h in hits] == ["INS-2025-0718", "INS-2025-0412"]
    with pytest.raises(ValueError):
        store.search(doc_type="invoice")
