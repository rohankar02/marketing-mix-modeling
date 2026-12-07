from mmm.optimizer import ChannelResponseCurve, optimize_budget_slsqp


def test_slsqp_respects_budget_and_channel_bounds():
    curves = [
        ChannelResponseCurve(name="tv", beta=30000.0, lam=1.8, scale=60000.0, current_spend=45000.0),
        ChannelResponseCurve(name="search", beta=26000.0, lam=2.4, scale=35000.0, current_spend=28000.0),
        ChannelResponseCurve(name="social", beta=18000.0, lam=2.1, scale=28000.0, current_spend=22000.0),
        ChannelResponseCurve(name="display", beta=9000.0, lam=1.5, scale=20000.0, current_spend=15000.0),
    ]
    res = optimize_budget_slsqp(
        curves,
        total_budget_multiplier=1.0,
        min_channel_ratio=0.5,
        max_channel_ratio=1.75,
    )
    assert res.success
    tbl = res.summary_table
    assert abs(tbl["optimal_spend"].sum() - res.total_budget) < 1.0
    for c in curves:
        opt_val = float(tbl.loc[tbl["channel"] == c.name, "optimal_spend"].iloc[0])
        assert c.current_spend * 0.5 - 1e-3 <= opt_val <= c.current_spend * 1.75 + 1e-3
    assert res.optimal_total_contrib >= res.current_total_contrib
