from decimal import Decimal

from tests.helpers.reported_numbers import reported_numbers


def test_counts_do_not_match_parts_of_signed_or_fractional_numbers():
    assert reported_numbers("Schools: -9,986. Enrollment: 6,199,569.5.") == {Decimal("-9986"), Decimal("6199569.5")}
    assert reported_numbers("Schools: **9,986**; enrollment: 6,199,569.00.") == {9986, 6199569}
