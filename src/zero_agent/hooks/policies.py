from enum import Enum


class HookErrorPolicy(Enum):
    """Controls how a hook's unhandled exception affects execution.

    * ``FAIL_OPEN`` — the exception is **swallowed** and the pipeline
      continues (default for backward compatibility).
    * ``FAIL_CLOSE`` — the exception **propagates** and aborts the
      current pipeline execution.
    """

    FAIL_OPEN = "fail_open"
    FAIL_CLOSE = "fail_close"
