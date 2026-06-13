import pytest
import torch

@pytest.fixture(autouse=True)
def setup_cuda_and_memory():
    """Ensure CUDA is available, set default device to CUDA, and clean up memory."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for this test suite.")
    
    torch.set_default_device('cuda')
    
    yield
    
    torch.set_default_device('cpu')
    torch.cuda.empty_cache()
