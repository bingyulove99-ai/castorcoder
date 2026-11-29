from calc import add, discount


def test_discount_half_price():
    assert discount(200, 25) == 150


def test_discount_small_price():
    assert discount(50, 10) == 45


def test_add_still_works():
    assert add(20, 22) == 42
