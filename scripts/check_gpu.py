"""Utility script to verify CUDA, GPU availability, and PyTorch environment for RetinaAI."""

import sys
import time
import torch
import torchvision

def print_separator(title=""):
    width = 70
    if title:
        print(f"\n{'=' * 5} {title} {'=' * (width - len(title) - 7)}")
    else:
        print("=" * width)

def main():
    print_separator("RetinaAI GPU & Environment Verification")
    print(f"Python Version    : {sys.version.splitlines()[0]}")
    print(f"Python Executable : {sys.executable}")
    print(f"PyTorch Version   : {torch.__version__}")
    print(f"Torchvision Ver.  : {torchvision.__version__}")
    print(f"PyTorch CUDA Ver. : {torch.version.cuda}")
    print(f"cuDNN Version     : {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'N/A'}")
    print(f"cuDNN Enabled     : {torch.backends.cudnn.enabled}")

    print_separator("CUDA Hardware Availability")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available    : {cuda_available}")

    if not cuda_available:
        print("\n[WARNING] CUDA is NOT available to PyTorch.")
        print("Ensure NVIDIA GPU drivers and a CUDA-enabled PyTorch build are installed.")
        sys.exit(1)

    device_count = torch.cuda.device_count()
    print(f"Device Count      : {device_count}")

    for idx in range(device_count):
        props = torch.cuda.get_device_properties(idx)
        print(f"\n--- Device {idx}: {props.name} ---")
        print(f"  Compute Capability : {props.major}.{props.minor}")
        print(f"  Total Memory       : {props.total_memory / (1024 ** 3):.2f} GB ({props.total_memory / (1024 ** 2):.0f} MiB)")
        print(f"  Multi-Processors   : {props.multi_processor_count}")

    # Functional computation test on primary CUDA device
    print_separator("Functional GPU Computation Test")
    device = torch.device("cuda:0")
    print(f"Allocating test tensors on {torch.cuda.get_device_name(0)}...")

    start_time = time.time()
    # 2000 x 2000 matrix multiplication
    size = 2000
    a = torch.randn(size, size, device=device, dtype=torch.float32)
    b = torch.randn(size, size, device=device, dtype=torch.float32)
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    elapsed_ms = (time.time() - start_time) * 1000

    allocated_mem = torch.cuda.memory_allocated(0) / (1024 ** 2)
    reserved_mem = torch.cuda.memory_reserved(0) / (1024 ** 2)

    print(f"Matrix multiplication ({size}x{size}) completed in: {elapsed_ms:.2f} ms")
    print(f"Result shape       : {c.shape}")
    print(f"Result device      : {c.device}")
    print(f"Allocated VRAM     : {allocated_mem:.2f} MiB")
    print(f"Reserved VRAM      : {reserved_mem:.2f} MiB")

    # Clean up
    del a, b, c
    torch.cuda.empty_cache()

    print_separator("Verification Passed")
    print("SUCCESS: PyTorch is fully configured with CUDA acceleration for RetinaAI!\n")

if __name__ == "__main__":
    main()
