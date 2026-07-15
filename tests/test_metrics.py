from app.metrics.product_metrics import two_proportion_z_test


def test_significant_difference_detected():
    # 80/100 vs 50/100 resolution rate - should be significant
    result = two_proportion_z_test(80, 100, 50, 100)
    assert result["significant"] is True


def test_no_difference_not_significant():
    result = two_proportion_z_test(50, 100, 51, 100)
    assert result["significant"] is False


def test_handles_zero_denominator():
    result = two_proportion_z_test(0, 0, 5, 10)
    assert result["z"] == 0.0
