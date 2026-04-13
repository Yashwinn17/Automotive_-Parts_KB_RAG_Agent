"""
tests/test_query_parser.py
──────────────────────────
Unit tests for the QueryParser — no Pinecone connection needed.
Run: pytest tests/ -v
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.search.query_parser import QueryParser


@pytest.fixture
def parser():
    return QueryParser()


# ── Price extraction ──────────────────────────────────────────────────────

class TestPriceExtraction:
    def test_under_price(self, parser):
        pq = parser.parse("brake pads under $40")
        assert pq.price_max == 40.0
        assert pq.filters.get("price") == {"$lte": 40.0}

    def test_less_than(self, parser):
        pq = parser.parse("oil filter less than $20")
        assert pq.price_max == 20.0

    def test_below(self, parser):
        pq = parser.parse("air filter below $15")
        assert pq.price_max == 15.0

    def test_over_price(self, parser):
        pq = parser.parse("alternator over $100")
        assert pq.price_min == 100.0
        assert pq.filters.get("price") == {"$gte": 100.0}

    def test_price_range(self, parser):
        pq = parser.parse("BMW oil filter $10 to $25")
        assert pq.price_min == 10.0
        assert pq.price_max == 25.0
        assert pq.filters["price"] == {"$gte": 10.0, "$lte": 25.0}

    def test_no_price(self, parser):
        pq = parser.parse("Toyota Camry brake pads")
        assert pq.price_max is None
        assert pq.price_min is None
        assert "price" not in pq.filters


# ── Year extraction ───────────────────────────────────────────────────────

class TestYearExtraction:
    def test_year_found(self, parser):
        pq = parser.parse("shock absorber for 2019 Ford F-150")
        assert pq.year == 2019
        assert pq.filters["year"] == {"$eq": 2019}

    def test_year_not_found(self, parser):
        pq = parser.parse("Subaru Outback brake pads")
        assert pq.year is None
        assert "year" not in pq.filters

    def test_year_2010(self, parser):
        pq = parser.parse("Civic 2010 oil filter")
        assert pq.year == 2010


# ── Make extraction ───────────────────────────────────────────────────────

class TestMakeExtraction:
    def test_honda(self, parser):
        pq = parser.parse("brake pad for 2020 Honda Civic under $40")
        assert pq.make == "Honda"

    def test_chevy_alias(self, parser):
        pq = parser.parse("Chevy Silverado oil filter")
        assert pq.make == "Chevrolet"

    def test_vw_alias(self, parser):
        pq = parser.parse("VW Golf spark plugs")
        assert pq.make == "Volkswagen"

    def test_mercedes_alias(self, parser):
        pq = parser.parse("Mercedes C-Class air filter")
        assert pq.make == "Mercedes-Benz"

    def test_no_make(self, parser):
        pq = parser.parse("ceramic brake pads under $50")
        assert pq.make is None


# ── Condition extraction ──────────────────────────────────────────────────

class TestConditionExtraction:
    def test_remanufactured(self, parser):
        pq = parser.parse("remanufactured alternator Toyota Camry")
        assert pq.condition == "Remanufactured"

    def test_reman_short(self, parser):
        pq = parser.parse("reman alternator 2018 Camry")
        assert pq.condition == "Remanufactured"

    def test_new_implicit(self, parser):
        pq = parser.parse("new brake pads Honda Civic")
        assert pq.condition == "New"

    def test_no_condition(self, parser):
        pq = parser.parse("brake pads Honda Civic 2020 under $40")
        assert pq.condition is None


# ── In-stock detection ────────────────────────────────────────────────────

class TestInStockDetection:
    def test_in_stock(self, parser):
        pq = parser.parse("shock absorbers Ford F-150 in stock")
        assert pq.in_stock_only is True
        assert pq.filters.get("in_stock") == {"$eq": True}

    def test_available(self, parser):
        pq = parser.parse("oil filter Toyota Camry available")
        assert pq.in_stock_only is True

    def test_not_in_stock_query(self, parser):
        pq = parser.parse("brake pads Honda Civic 2020")
        assert pq.in_stock_only is False
        assert "in_stock" not in pq.filters


# ── Full integration query ────────────────────────────────────────────────

class TestFullQuery:
    def test_day22_demo_query(self, parser):
        """The flagship demo from the blueprint."""
        pq = parser.parse("brake pad for 2020 Honda Civic under $40")
        assert pq.year == 2020
        assert pq.make == "Honda"
        assert pq.price_max == 40.0
        assert pq.filters["year"]  == {"$eq": 2020}
        assert pq.filters["make"]  == {"$eq": "Honda"}
        assert pq.filters["price"] == {"$lte": 40.0}

    def test_combined_filters(self, parser):
        pq = parser.parse("in stock remanufactured alternator 2018 Toyota Camry over $80")
        assert pq.year == 2018
        assert pq.make == "Toyota"
        assert pq.condition == "Remanufactured"
        assert pq.price_min == 80.0
        assert pq.in_stock_only is True

    def test_explicit_override(self, parser):
        """Explicit kwargs should override text extraction."""
        pq = parser.parse(
            "brake pads under $40",
            make="Ford",
            year=2022,
        )
        assert pq.make == "Ford"
        assert pq.year == 2022
        assert pq.price_max == 40.0
