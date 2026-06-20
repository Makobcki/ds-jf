import inspect

from models.flow.flow_matching import ContinuousFlowMatching


def test_cfm_no_gamma():
    sig = inspect.signature(ContinuousFlowMatching.__init__)
    assert "gamma" not in sig.parameters, "gamma parameter must be removed"
