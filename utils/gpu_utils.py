"""GPU device selection and memory configuration.

Provides automatic primary GPU detection based on total memory and
per-device VRAM capping to prevent allocation overflows on multi-GPU
nodes.

Usage:
    from utils.gpu_utils import configure_gpu_settings

    primary_device_id, max_memory = configure_gpu_settings()
"""

import torch
from utils.logging_utils import get_logger

logger = get_logger(__name__)

def configure_gpu_settings():
    """Determine the GPU with the maximum total memory, set it as default,
    and return the max memory allocation config limiting devices 0 and 1 to 75 GB.
    """
    primary_device_id = 0
    max_memory = {}
    
    if torch.cuda.is_available():
        num_devices = torch.cuda.device_count()
        max_mem = -1
        for i in range(num_devices):
            try:
                device_mem = torch.cuda.get_device_properties(i).total_memory
                if device_mem > max_mem:
                    max_mem = device_mem
                    primary_device_id = i
            except Exception as e:
                logger.warning(f"Error querying GPU {i} properties: {e}")
        
        # Set the default CUDA device to the one with the maximum memory
        try:
            torch.cuda.set_device(primary_device_id)
            logger.info(f"Selected primary GPU: device {primary_device_id} (Total Memory: {max_mem / 1024**3:.2f} GB)")
        except Exception as e:
            logger.warning(f"Failed to set default CUDA device to {primary_device_id}: {e}")
            
        # Limit max GPU usage to 75 GB for device 0 and 1
        for i in range(min(num_devices, 2)):
            max_memory[i] = "75GiB"
            
        # Add CPU fallback limit
        max_memory["cpu"] = "250GiB"
    else:
        logger.info("CUDA not available. Running on CPU.")
        
    return primary_device_id, max_memory
