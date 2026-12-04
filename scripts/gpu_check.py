import torch
import sys

def check_gpu():
    print("--- ROCm GPU Validation ---")
    
    cuda_available = torch.cuda.is_available()
    print(f"torch.cuda.is_available(): {cuda_available}")
    
    if not cuda_available:
        print("ERROR: ROCm GPU not detected. Check /dev/kfd and /dev/dri mapping.")
        sys.exit(1)
        
    device_count = torch.cuda.device_count()
    print(f"GPU Device Count: {device_count}")
    
    for i in range(device_count):
        props = torch.cuda.get_device_properties(i)
        print(f"Device {i}: {props.name}")
        print(f"  VRAM: {props.total_memory / 1e9:.2f} GB")
        print(f"  Capability: {props.major}.{props.minor}")

    # Perform a simple tensor operation on GPU
    print("\nTesting tensor operation on device 'cuda'...")
    try:
        x = torch.randn(1000, 1000, device="cuda")
        y = torch.matmul(x, x)
        print("Tensor operation successful.")
    except Exception as e:
        print(f"ERROR during tensor operation: {e}")
        sys.exit(1)

    print("\n✅ GPU validation passed.")

if __name__ == "__main__":
    check_gpu()
