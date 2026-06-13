"""Script to execute unit tests using standard library unittest or direct invocation."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from training.logger import setup_logger

logger = setup_logger("test_runner")

if __name__ == "__main__":
    import torch

    if torch.cuda.is_available():
        torch.set_default_device("cuda")
    logger.info("Discovering and running tests...")
    loader = unittest.TestLoader()
    # Since our tests are functions and not unittest.TestCase classes,
    # we can run them directly by importing and executing.
    try:
        from tests.test_distillation import test_contrastive_loss_forward_backward
        from tests.test_flow import test_flow_matching_loss, test_ode_solvers
        from tests.test_kernels import test_fused_adaln_zero, test_fused_dequant_gemm
        from tests.test_modules import (
            test_jamba_2d_backbone_forward_backward,
            test_jamba_2d_block_forward_backward,
            test_learned_scan_router,
            test_mamba_2d_mixer_forward_backward,
            test_sparse_global_attention,
        )

        logger.info("Running test_mamba_2d_mixer_forward_backward...")
        test_mamba_2d_mixer_forward_backward()
        logger.info("Running test_sparse_global_attention...")
        test_sparse_global_attention()
        logger.info("Running test_learned_scan_router...")
        test_learned_scan_router()
        logger.info("Running test_jamba_2d_block_forward_backward...")
        test_jamba_2d_block_forward_backward()
        logger.info("Running test_jamba_2d_backbone_forward_backward...")
        test_jamba_2d_backbone_forward_backward()

        logger.info("Running test_flow_matching_loss...")
        test_flow_matching_loss()
        logger.info("Running test_ode_solvers...")
        test_ode_solvers()

        logger.info("Running test_fused_adaln_zero...")
        test_fused_adaln_zero()
        logger.info("Running test_fused_dequant_gemm...")
        test_fused_dequant_gemm()

        logger.info("Running test_contrastive_loss_forward_backward...")
        test_contrastive_loss_forward_backward()

        logger.info("All tests executed successfully!")
        sys.exit(0)
    except Exception as e:
        logger.error("Test Execution Failed: %s", e)
        import traceback

        traceback.print_exc()
        sys.exit(1)
