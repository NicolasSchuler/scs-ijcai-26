"""
Centralized device management for RBMs pipeline.

Provides consistent device selection, validation, and logging across the codebase.
"""

import logging
import os

import torch

# Use standard Python logging instead of custom logging_setup
logger = logging.getLogger(__name__)


def _format_cuda_device_name(device: torch.device) -> str:
    """
    Format CUDA device string with explicit index for logging purposes.

    Args:
        device: torch.device expected to be of type 'cuda'

    Returns:
        Human-readable string with device index and name, e.g., "cuda:0 (NVIDIA A100)".
    """
    index = device.index if device.index is not None else 0
    try:
        name = torch.cuda.get_device_name(index)
    except Exception:  # pragma: no cover - defensive fallback
        name = "CUDA device"
    return f"cuda:{index} ({name})"


class DeviceManager:
    """Centralized device handling with caching, validation, and logging."""

    # Cache device detection results for performance
    _cached_device: torch.device | None = None
    _cached_device_key: tuple[bool, bool] | None = None  # (prefer_cuda, force_cpu)
    _cached_device_info: dict | None = None
    _cuda_optimizations_applied: bool = False

    @classmethod
    def get_optimal_device(
        cls,
        prefer_cuda: bool = True,
        verbose: bool = False,
        force_cpu: bool = False,
        auto_configure_cuda: bool = True,
    ) -> torch.device:
        """
        Automatically detect and return the best available device for PyTorch operations.

        Args:
            prefer_cuda: Whether to prefer CUDA over MPS when both are available
            verbose: Whether to log device selection information
            force_cpu: Force CPU device regardless of available hardware
            auto_configure_cuda: Automatically configure CUDA optimizations (TF32, etc.)
                when a CUDA device is selected. Default: True.

        Returns:
            torch.device: The selected device (cuda, mps, or cpu)

        Examples:
            >>> device = DeviceManager.get_optimal_device()
            >>> device = DeviceManager.get_optimal_device(verbose=True)
            >>> device = DeviceManager.get_optimal_device(prefer_cuda=False)

        """
        if force_cpu:
            device = torch.device("cpu")
            if verbose or logger.isEnabledFor(logging.DEBUG):
                logger.info("Forcing CPU device usage")
            cls._cached_device = device
            cls._cached_device_key = (prefer_cuda, True)
            return device

        cache_key = (prefer_cuda, False)

        # Return cached result if available
        if cls._cached_device is not None and cls._cached_device_key == cache_key:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Using cached device: %s", cls._cached_device)
            return cls._cached_device

        # Detect available devices
        cuda_available = torch.cuda.is_available()
        mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

        if prefer_cuda:
            if cuda_available:
                device = torch.device("cuda")
                if verbose or logger.isEnabledFor(logging.DEBUG):
                    logger.info("Using CUDA device: %s", _format_cuda_device_name(device))
            elif mps_available:
                device = torch.device("mps")
                if verbose or logger.isEnabledFor(logging.DEBUG):
                    logger.info("Using MPS (Apple Silicon) device")
            else:
                device = torch.device("cpu")
                if verbose or logger.isEnabledFor(logging.DEBUG):
                    logger.info("Using CPU device (no GPU acceleration available)")
        else:
            if mps_available:
                device = torch.device("mps")
                if verbose or logger.isEnabledFor(logging.DEBUG):
                    logger.info("Using MPS (Apple Silicon) device")
            elif cuda_available:
                device = torch.device("cuda")
                if verbose or logger.isEnabledFor(logging.DEBUG):
                    logger.info("Using CUDA device: %s", _format_cuda_device_name(device))
            else:
                device = torch.device("cpu")
                if verbose or logger.isEnabledFor(logging.DEBUG):
                    logger.info("Using CPU device (no GPU acceleration available)")

        # Cache the result
        cls._cached_device = device
        cls._cached_device_key = cache_key

        # Auto-configure CUDA optimizations when CUDA device is selected
        if auto_configure_cuda and device.type == "cuda" and not cls._cuda_optimizations_applied:
            cls.configure_cuda_optimizations()

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Selected device: %s (cuda_available=%s, mps_available=%s, prefer_cuda=%s)",
                device,
                cuda_available,
                mps_available,
                prefer_cuda,
            )

        return device

    @classmethod
    def get_default_device(cls) -> torch.device:
        """
        Get the standard default device for the codebase.

        Returns the optimal device with CPU fallback. This is the recommended
        method for most use cases unless specific hardware preferences are needed.

        Returns:
            torch.device: The default device (MPS/CUDA if available, otherwise CPU)

        """
        return cls.get_optimal_device(verbose=False)

    @classmethod
    def validate_device(
        cls,
        device: str | torch.device | None,
        fallback_to_optimal: bool = True,
        verbose: bool = False,
    ) -> torch.device:
        """
        Validate and normalize a device specification.

        Args:
            device: Device specification to validate
            fallback_to_optimal: If True, use optimal device when invalid device provided
            verbose: Whether to log validation information

        Returns:
            torch.device: Validated torch.device object

        Raises:
            ValueError: If device is invalid and fallback_to_optimal is False

        Examples:
            >>> validated = DeviceManager.validate_device("mps:0")
            >>> validated = DeviceManager.validate_device(None)  # Returns optimal device
            >>> validated = DeviceManager.validate_device("invalid_device")

        """
        # Handle None case
        if device is None:
            return cls._handle_none_device(verbose)

        # Convert to torch.device
        validated_device = cls._convert_to_torch_device(device, fallback_to_optimal, verbose)
        if validated_device is None:
            return cls.get_optimal_device(verbose=verbose)

        # Validate availability
        validated_device = cls._validate_device_availability(validated_device, fallback_to_optimal, verbose)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Validated device: %s", validated_device)

        return validated_device

    @classmethod
    def _handle_none_device(cls, verbose: bool) -> torch.device:
        """Handle None device by returning optimal device."""
        optimal_device = cls.get_optimal_device(verbose=verbose)
        if verbose or logger.isEnabledFor(logging.DEBUG):
            logger.info("No device specified, using optimal device: %s", optimal_device)
        return optimal_device

    @classmethod
    def _convert_to_torch_device(
        cls, device: str | torch.device, fallback_to_optimal: bool, verbose: bool
    ) -> torch.device | None:
        """
        Convert device specification to torch.device object.

        Returns:
            torch.device if successful, None if fallback needed
        """
        try:
            return torch.device(device)
        except (RuntimeError, TypeError) as e:
            if fallback_to_optimal:
                optimal_device = cls.get_optimal_device(verbose=verbose)
                logger.warning(
                    "Invalid device '%s': %s. Falling back to optimal device: %s",
                    device,
                    e,
                    optimal_device,
                )
                return None
            msg = f"Invalid device specification: {device}"
            raise ValueError(msg) from e

    @classmethod
    def _validate_device_availability(
        cls, validated_device: torch.device, fallback_to_optimal: bool, verbose: bool
    ) -> torch.device:
        """
        Validate that the device is actually available.

        Returns:
            Validated device or fallback device
        """
        if validated_device.type == "cuda":
            return cls._validate_cuda_availability(validated_device, fallback_to_optimal, verbose)
        if validated_device.type == "mps":
            return cls._validate_mps_availability(validated_device, fallback_to_optimal, verbose)
        return validated_device

    @classmethod
    def _validate_cuda_availability(
        cls, requested_device: torch.device, fallback_to_optimal: bool, verbose: bool
    ) -> torch.device:
        """Validate CUDA device availability while preserving requested index."""
        if not torch.cuda.is_available():
            if fallback_to_optimal:
                optimal_device = cls.get_optimal_device(verbose=verbose)
                logger.warning("CUDA device requested but not available. Falling back to: %s", optimal_device)
                return optimal_device
            msg = "CUDA device requested but not available"
            raise ValueError(msg)

        # Validate index bounds if specified
        if requested_device.index is not None:
            device_count = torch.cuda.device_count()
            if requested_device.index < 0 or requested_device.index >= device_count:
                if fallback_to_optimal:
                    optimal_device = cls.get_optimal_device(verbose=verbose)
                    logger.warning(
                        "CUDA device index %s out of range (device_count=%s). Falling back to: %s",
                        requested_device.index,
                        device_count,
                        optimal_device,
                    )
                    return optimal_device
                msg = f"CUDA device index {requested_device.index} out of range (device_count={device_count})"
                raise ValueError(msg)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("CUDA device validated: %s", requested_device)

        return requested_device

    @classmethod
    def _validate_mps_availability(
        cls, requested_device: torch.device, fallback_to_optimal: bool, verbose: bool
    ) -> torch.device:
        """Validate MPS device availability while preserving requested index."""
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            if fallback_to_optimal:
                optimal_device = cls.get_optimal_device(verbose=verbose)
                logger.warning("MPS device requested but not available. Falling back to: %s", optimal_device)
                return optimal_device
            msg = "MPS device requested but not available"
            raise ValueError(msg)

        # Single device only (index must be 0 or None)
        if requested_device.index not in (None, 0):
            if fallback_to_optimal:
                optimal_device = cls.get_optimal_device(verbose=verbose)
                logger.warning(
                    "MPS device index %s invalid (only index 0 supported). Falling back to: %s",
                    requested_device.index,
                    optimal_device,
                )
                return optimal_device
            msg = f"MPS device index {requested_device.index} invalid (only index 0 supported)"
            raise ValueError(msg)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("MPS device validated: %s", requested_device)

        return requested_device

    @classmethod
    def get_device_info(cls, refresh_cache: bool = False) -> dict:
        """
        Get detailed information about available devices.

        Args:
            refresh_cache: Whether to refresh cached device information

        Returns:
            dict: Dictionary containing device availability and properties

        """
        if cls._cached_device_info is not None and not refresh_cache:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Using cached device info")
            return cls._cached_device_info

        info = {
            "cuda_available": torch.cuda.is_available(),
            "mps_available": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
            "cpu_count": torch.get_num_threads(),
            "pytorch_version": torch.__version__,
        }

        if info["cuda_available"]:
            device_count = torch.cuda.device_count()
            default_index = 0
            info["cuda_device_count"] = device_count
            info["cuda_device_name"] = torch.cuda.get_device_name(default_index)
            info["cuda_memory_total"] = torch.cuda.get_device_properties(default_index).total_memory
            info["cuda_current_device"] = torch.cuda.current_device()

            # Add per-device info if multiple GPUs available
            if info["cuda_device_count"] > 1:
                info["cuda_devices"] = []
                for i in range(info["cuda_device_count"]):
                    props = torch.cuda.get_device_properties(i)
                    device_info = {
                        "id": i,
                        "name": props.name,
                        "total_memory": props.total_memory,
                        "major": props.major,
                        "minor": props.minor,
                    }
                    info["cuda_devices"].append(device_info)

        # Add MPS info if available
        if info["mps_available"]:
            info["mps_recommended"] = True
            # Note: MPS doesn't expose detailed device properties like CUDA

        cls._cached_device_info = info

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Device info collected: cuda=%s, mps=%s, cpu_threads=%d",
                info["cuda_available"],
                info["mps_available"],
                info["cpu_count"],
            )

        return info

    @classmethod
    def clear_cache(cls) -> None:
        """
        Clear cached device information and detection results.

        Useful for testing or when hardware availability changes.
        """
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Clearing device cache")

        cls._cached_device = None
        cls._cached_device_key = None
        cls._cached_device_info = None

    @classmethod
    def configure_cuda_optimizations(
        cls,
        matmul_precision: str = "high",
        enable_tf32: bool = True,
        enable_cudnn_benchmark: bool = True,
        enable_bf16_reduction: bool = True,
        enable_deterministic: bool = False,
        force: bool = False,
    ) -> dict[str, bool]:
        """
        Configure CUDA-specific optimizations for maximum performance.

        These optimizations are CUDA-only and safely no-op on MPS/CPU devices.
        Call this once at program startup after device selection.

        Args:
            matmul_precision: Float32 matmul precision level.
                - 'highest': IEEE FP32 (most precise, slowest)
                - 'high': TF32 on Ampere+ (good balance)
                - 'medium': BF16 internal accumulation (fastest, least precise)
            enable_tf32: Enable TensorFloat32 for matmul and cuDNN (Ampere+ GPUs).
                Provides ~7x speedup on FP32 operations with minimal precision loss.
            enable_cudnn_benchmark: Enable cuDNN autotuner for convolutions.
                Best with fixed input sizes; may cause slowdown with variable sizes.
                NOTE: Automatically disabled when enable_deterministic=True.
            enable_bf16_reduction: Allow BF16 reduced precision in matmul reductions.
                Slight precision trade-off for better performance.
            enable_deterministic: Enable full CUDA determinism for reproducibility.
                When True:
                - Sets torch.backends.cudnn.deterministic = True
                - Calls torch.use_deterministic_algorithms(True)
                - Disables cudnn.benchmark (overrides enable_cudnn_benchmark)
                NOTE: Requires CUBLAS_WORKSPACE_CONFIG=:16:8 environment variable.
                Expect ~10-15% performance reduction.
            force: Re-apply optimizations even if already configured.

        Returns:
            dict: Status of each optimization applied.

        Example:
            >>> DeviceManager.configure_cuda_optimizations()
            {'tf32_matmul': True, 'tf32_cudnn': True, 'matmul_precision': 'high', ...}

            >>> # For full reproducibility:
            >>> DeviceManager.configure_cuda_optimizations(enable_deterministic=True)
            {'cudnn_deterministic': True, 'use_deterministic_algorithms': True, ...}

        Note:
            - TF32 requires Ampere architecture or newer (RTX 30xx, A100, etc.)
            - These settings are global and persist for the process lifetime
            - Safe to call on MPS/CPU - will simply return False for CUDA options
            - For full determinism, also set CUBLAS_WORKSPACE_CONFIG=:16:8

        """
        if cls._cuda_optimizations_applied and not force:
            logger.debug("CUDA optimizations already configured, skipping (use force=True to reapply)")
            return {"already_configured": True}

        results: dict[str, bool] = {}
        cuda_available = torch.cuda.is_available()

        # === Deterministic Mode (for reproducibility) ===
        # Must be configured BEFORE other settings as it overrides some of them
        if enable_deterministic and cuda_available:
            # cuDNN deterministic mode
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                results["cudnn_deterministic"] = True
                logger.debug("Enabled cuDNN deterministic mode")

            # PyTorch deterministic algorithms (strictest mode)
            try:
                torch.use_deterministic_algorithms(True)
                results["use_deterministic_algorithms"] = True
                logger.debug("Enabled PyTorch deterministic algorithms")
            except Exception as e:
                logger.warning("Failed to enable deterministic algorithms: %s", e)
                results["use_deterministic_algorithms"] = False

            # Override cudnn.benchmark - it's incompatible with determinism
            enable_cudnn_benchmark = False
            logger.debug("Disabled cuDNN benchmark (incompatible with deterministic mode)")

            # Check for required environment variable
            if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":16:8", ":4096:8"):
                logger.warning(
                    "CUBLAS_WORKSPACE_CONFIG not set. For full CUDA determinism, set "
                    "CUBLAS_WORKSPACE_CONFIG=:16:8 before running Python."
                )
        else:
            results["cudnn_deterministic"] = False
            results["use_deterministic_algorithms"] = False

        # === TF32 Precision (Ampere+ GPUs) ===
        # TF32 uses 19-bit precision (10-bit mantissa) instead of FP32's 23-bit
        # Provides ~7x speedup on matrix operations with <0.1% accuracy impact
        if enable_tf32 and cuda_available:
            # TF32 for matrix multiplication
            if hasattr(torch.backends.cuda, "matmul") and hasattr(
                torch.backends.cuda.matmul, "allow_tf32"
            ):
                torch.backends.cuda.matmul.allow_tf32 = True
                results["tf32_matmul"] = True
                logger.debug("Enabled TF32 for CUDA matmul operations")
            else:
                results["tf32_matmul"] = False

            # TF32 for cuDNN operations (convolutions, etc.)
            if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = True
                results["tf32_cudnn"] = True
                logger.debug("Enabled TF32 for cuDNN operations")
            else:
                results["tf32_cudnn"] = False
        else:
            results["tf32_matmul"] = False
            results["tf32_cudnn"] = False

        # === Float32 Matmul Precision ===
        # Controls internal precision for FP32 matrix multiplications
        # 'high' = TF32, 'medium' = BF16 accumulation, 'highest' = IEEE FP32
        if cuda_available:
            try:
                torch.set_float32_matmul_precision(matmul_precision)
                results["matmul_precision"] = matmul_precision
                logger.debug("Set float32_matmul_precision to '%s'", matmul_precision)
            except Exception as e:
                logger.warning("Failed to set float32_matmul_precision: %s", e)
                results["matmul_precision"] = None
        else:
            # Also set on CPU (affects torch.compile behavior)
            try:
                torch.set_float32_matmul_precision(matmul_precision)
                results["matmul_precision"] = matmul_precision
            except Exception:
                results["matmul_precision"] = None

        # === cuDNN Benchmark Mode ===
        # Enables autotuning for convolution algorithms
        # Best for fixed input sizes; overhead for variable sizes
        if enable_cudnn_benchmark and cuda_available:
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.benchmark = True
                results["cudnn_benchmark"] = True
                logger.debug("Enabled cuDNN benchmark mode (autotuning)")
            else:
                results["cudnn_benchmark"] = False
        else:
            results["cudnn_benchmark"] = False

        # === BF16 Reduced Precision Reduction ===
        # Allows faster accumulation in BF16 matmul operations
        if enable_bf16_reduction and cuda_available:
            if hasattr(torch.backends.cuda, "matmul") and hasattr(
                torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"
            ):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
                results["bf16_reduction"] = True
                logger.debug("Enabled BF16 reduced precision reduction")
            else:
                results["bf16_reduction"] = False
        else:
            results["bf16_reduction"] = False

        # Mark as configured
        cls._cuda_optimizations_applied = True

        # Log summary
        if cuda_available:
            enabled_opts = [k for k, v in results.items() if v and v is not None]
            if enabled_opts:
                mode = "deterministic" if results.get("cudnn_deterministic") else "performance"
                logger.info(
                    "CUDA optimizations enabled (%s mode): %s (matmul_precision='%s')",
                    mode,
                    ", ".join(k for k in enabled_opts if k != "matmul_precision"),
                    results.get("matmul_precision", "default"),
                )
        else:
            logger.debug("CUDA not available, skipped CUDA-specific optimizations")

        return results

    @classmethod
    def get_cuda_optimization_status(cls) -> dict[str, any]:
        """
        Get current status of CUDA optimization settings.

        Returns:
            dict: Current values of all CUDA optimization flags.
        """
        status = {
            "cuda_available": torch.cuda.is_available(),
            "optimizations_applied": cls._cuda_optimizations_applied,
        }

        if torch.cuda.is_available():
            # TF32 settings
            if hasattr(torch.backends.cuda, "matmul"):
                status["tf32_matmul"] = getattr(torch.backends.cuda.matmul, "allow_tf32", None)
            if hasattr(torch.backends, "cudnn"):
                status["tf32_cudnn"] = getattr(torch.backends.cudnn, "allow_tf32", None)
                status["cudnn_benchmark"] = getattr(torch.backends.cudnn, "benchmark", None)
                status["cudnn_deterministic"] = getattr(torch.backends.cudnn, "deterministic", None)

            # BF16 reduction
            if hasattr(torch.backends.cuda, "matmul"):
                status["bf16_reduction"] = getattr(
                    torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", None
                )

            # Matmul precision
            status["matmul_precision"] = torch.get_float32_matmul_precision()

            # GPU info
            try:
                status["gpu_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                status["compute_capability"] = f"{props.major}.{props.minor}"
                # Ampere is SM 8.0+
                status["supports_tf32"] = props.major >= 8
            except Exception:
                pass

        return status

    @classmethod
    def log_device_setup(cls, device: str | torch.device, component: str = "Unknown") -> None:
        """
        Log device setup information for debugging and monitoring.

        Args:
            device: The device being used
            component: Name of the component using this device

        """
        device_str = str(device)
        device_info = cls.get_device_info()

        logger.info(f"Component '{component}' using device: {device_str}")

        # Add context-specific information
        if device_str.startswith("cuda"):
            if device_info["cuda_device_count"] > 1:
                logger.info(f"  GPU {device_str.split(':')[-1]} of {device_info['cuda_device_count']} available")
            logger.debug(f"  GPU: {device_info['cuda_device_name']}")

        elif device_str.startswith("mps"):
            logger.debug("  Apple Silicon GPU acceleration enabled")

        else:
            logger.debug(f"  Using {device_info['cpu_count']} CPU threads")


# Convenience functions for backward compatibility and common use cases
def get_optimal_device(
    prefer_cuda: bool = True,
    verbose: bool = False,
    force_cpu: bool = False,
    auto_configure_cuda: bool = True,
) -> torch.device:
    """
    Convenience wrapper around DeviceManager.get_optimal_device.

    When a CUDA device is selected and auto_configure_cuda=True (default),
    automatically enables CUDA optimizations: TF32 precision, cuDNN benchmark,
    and BF16 reduced precision reduction for ~7x FP32 matmul speedup on Ampere+ GPUs.
    """
    return DeviceManager.get_optimal_device(
        prefer_cuda=prefer_cuda,
        verbose=verbose,
        force_cpu=force_cpu,
        auto_configure_cuda=auto_configure_cuda,
    )


def get_default_device() -> torch.device:
    """Convenience wrapper around DeviceManager.get_default_device."""
    return DeviceManager.get_default_device()


def validate_device(
    device: str | torch.device | None,
    fallback_to_optimal: bool = True,
    verbose: bool = False,
) -> torch.device:
    """Convenience wrapper around DeviceManager.validate_device."""
    return DeviceManager.validate_device(device=device, fallback_to_optimal=fallback_to_optimal, verbose=verbose)


def configure_cuda_optimizations(
    matmul_precision: str = "high",
    enable_tf32: bool = True,
    enable_cudnn_benchmark: bool = True,
    enable_bf16_reduction: bool = True,
    enable_deterministic: bool = False,
    force: bool = False,
) -> dict[str, bool]:
    """
    Convenience wrapper for DeviceManager.configure_cuda_optimizations.

    Configure CUDA-specific optimizations for maximum performance.
    Safe to call on MPS/CPU - will simply skip CUDA-specific settings.

    Args:
        matmul_precision: 'highest' (IEEE FP32), 'high' (TF32), or 'medium' (fastest)
        enable_tf32: Enable TF32 for matmul/cuDNN (~7x speedup on Ampere+)
        enable_cudnn_benchmark: Enable cuDNN autotuning
        enable_bf16_reduction: Allow BF16 reduced precision in reductions
        enable_deterministic: Enable full CUDA determinism for reproducibility.
            When True, enables cudnn.deterministic, use_deterministic_algorithms(),
            and disables cudnn.benchmark. Requires CUBLAS_WORKSPACE_CONFIG=:16:8.
        force: Re-apply even if already configured

    Returns:
        dict: Status of each optimization applied.

    Example:
        >>> from shared.device_manager import get_default_device, configure_cuda_optimizations
        >>> device = get_default_device()
        >>> configure_cuda_optimizations()  # Performance mode (default)
        {'tf32_matmul': True, 'tf32_cudnn': True, ...}

        >>> # For reproducible experiments:
        >>> configure_cuda_optimizations(enable_deterministic=True)
        {'cudnn_deterministic': True, 'use_deterministic_algorithms': True, ...}

    """
    return DeviceManager.configure_cuda_optimizations(
        matmul_precision=matmul_precision,
        enable_tf32=enable_tf32,
        enable_cudnn_benchmark=enable_cudnn_benchmark,
        enable_bf16_reduction=enable_bf16_reduction,
        enable_deterministic=enable_deterministic,
        force=force,
    )


def get_cuda_optimization_status() -> dict[str, any]:
    """Convenience wrapper for DeviceManager.get_cuda_optimization_status."""
    return DeviceManager.get_cuda_optimization_status()


def safe_to_device(
    tensor: torch.Tensor,
    device: torch.device | str,
    fallback_to_cpu: bool = True,
    component_name: str = "Unknown",
) -> torch.Tensor:
    """
    Safely transfer tensor to device with error handling for OOM and CUDA errors.

    MAJOR-9: Adds error handling for device synchronization failures that would otherwise
    crash the program. Common failure modes include CUDA OOM, device not available, and
    MPS backend errors.

    Args:
        tensor: Tensor to transfer
        device: Target device
        fallback_to_cpu: If True, fallback to CPU on errors (default: True)
        component_name: Component name for error logging

    Returns:
        Tensor on target device, or CPU if error occurred and fallback enabled

    Raises:
        RuntimeError: If device transfer fails and fallback_to_cpu is False

    Examples:
        >>> x = torch.randn(100, 100)
        >>> x_gpu = safe_to_device(x, "cuda")  # Handles OOM gracefully
        >>> x_mps = safe_to_device(x, "mps", component_name="RBM")

    """
    target_device = torch.device(device) if isinstance(device, str) else device

    try:
        return tensor.to(target_device)
    except RuntimeError as e:
        error_msg = str(e).lower()

        # Detect common failure modes
        is_oom = "out of memory" in error_msg or "oom" in error_msg
        is_cuda_error = "cuda" in error_msg and target_device.type == "cuda"
        is_mps_error = "mps" in error_msg and target_device.type == "mps"

        if is_oom:
            logger.error(
                "%s OOM error in %s: Failed to allocate tensor of shape %s on %s. "
                "Consider reducing batch size or model capacity.",
                target_device.type.upper(),
                component_name,
                tensor.shape,
                target_device,
            )
            if target_device.type != "cpu" and fallback_to_cpu:
                torch.cuda.empty_cache() if target_device.type == "cuda" else None
        elif is_cuda_error:
            logger.error(
                "CUDA error in %s: %s. Device: %s, Tensor shape: %s",
                component_name,
                str(e)[:200],
                target_device,
                tensor.shape,
            )
        elif is_mps_error:
            logger.error(
                "MPS backend error in %s: %s. Device: %s, Tensor shape: %s",
                component_name,
                str(e)[:200],
                target_device,
                tensor.shape,
            )
        else:
            logger.error(
                "Device transfer error in %s: %s. Target device: %s, Tensor shape: %s",
                component_name,
                str(e)[:200],
                target_device,
                tensor.shape,
            )

        if fallback_to_cpu:
            logger.warning(
                "%s: Falling back to CPU due to device error. Performance will be degraded.",
                component_name,
            )
            try:
                # Avoid calling original .to() which may be patched to raise
                return tensor.detach().clone().cpu()
            except Exception:  # pragma: no cover
                return torch.empty_like(tensor).cpu()

        raise RuntimeError(
            f"Failed to transfer tensor to {target_device} in {component_name}. " f"Original error: {e}"
        ) from e
